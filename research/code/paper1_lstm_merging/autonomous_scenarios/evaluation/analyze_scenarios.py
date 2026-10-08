"""Post-generation controlled diagnostics; no counterfactual ADE/FDE or fitting."""
import csv,json,itertools,collections
from pathlib import Path
import numpy as np
from autonomous_scenarios.training.artifacts import atomic_json,utc
from autonomous_scenarios.generation.plan import tasks,block_path
from autonomous_scenarios.evaluation.scenario_metrics import prefix_response,duplicate_summary,nearest_training_distances,context_metrics,neutral_representatives,responsiveness_summary
from autonomous_scenarios.evaluation.factual_metrics import physical_flat,stats
from autonomous_scenarios.evaluation.factual_metrics import correlation,ranks
from autonomous_scenarios.evaluation.control_metrics import fingerprint,local_reference_ids,distribution_comparison,descriptor

def jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')

def csv_table(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})

def markdown_table(rows):
    if not rows:return 'No defined values.'
    keys=list(rows[0]);return '\n'.join(['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']+['| '+' | '.join(str(r[k]) for k in keys)+' |' for r in rows])

def between_prefix_data(records,outputs,prefixes):
    # Every cross-prefix pair, no favorable sampling. Vectorized prespecified position metrics.
    pairs=[(i,j) for i in range(len(records)) for j in range(i+1,len(records)) if records[i]['event_id']!=records[j]['event_id']]
    result=[];a=np.asarray(outputs);h=np.asarray(prefixes)
    for start in range(0,len(pairs),1000):
        chunk=pairs[start:start+1000];i,j=np.array(chunk).T;d=a[i]-a[j];shape=d-d.mean(axis=1,keepdims=True)
        anchored=(a[i]-h[i,29,None,:2])-(a[j]-h[j,29,None,:2])
        for k,(u,v) in enumerate(chunk):result.append({'record_a':records[u]['record_id'],'record_b':records[v]['record_id'],
            'mean_2D_m':float(np.linalg.norm(d[k],axis=1).mean()),'RMS_2D_m':float(np.sqrt(np.mean(np.sum(d[k]**2,axis=1)))),
            'anchored_mean_2D_m':float(np.linalg.norm(anchored[k],axis=1).mean()),'shape_RMS_m':float(np.sqrt(np.mean(np.sum(shape[k]**2,axis=1)))),
            'interpretation':'between-prefix input-driven diversity; not learned/stochastic variation'})
    return result

def analyze(cat,receipt,binding,plan,groups,contexts,root,out):
    out=Path(out);outputs={};prefixes={};records=[]
    for task in tasks():
        folder=block_path(root,task);rows=[json.loads(x) for x in (folder/'records.jsonl').read_text().splitlines()]
        with np.load(folder/'outputs.npz',allow_pickle=False) as arrays:
            for i,r in enumerate(rows):
                key=(r['method'],r['seed'],r['record_id']);outputs[key]=arrays['future'][i].copy();prefixes[key]=arrays['prefix'][i].copy();records.append(r)
    planned={r['record_id']:r for r in plan};train={f:cat.training(f,'TRAIN',False) for f in (1,2,3)}
    # Own observed futures are contextual references only; never control choices/model inputs.
    observed={f:cat.outer(f,False,receipt) for f in (1,2,3)}
    refs={f:{eid:i for i,eid in enumerate(train[f].event_ids)} for f in train};own={f:{eid:i for i,eid in enumerate(observed[f].event_ids)} for f in observed}
    evaluated=[];local_comparisons=collections.defaultdict(lambda:collections.defaultdict(lambda:[[],[]]))
    reference_descriptors={f:[physical_flat(h,q,cat.baseline_support(f))[0] for h,q in zip(train[f].raw_prefix,train[f].absolute_future)] for f in train}
    for index,r in enumerate(records):
        key=(r['method'],r['seed'],r['record_id']);future=outputs[key];h=prefixes[key];row=dict(r)
        if r['status']=='OK':
            fold=r['fold'];m=planned[r['record_id']]['prepared'];neighbors=m['training_neighbor_ids'];near_goals=m['training_neighbor_goal_distribution_m_s']
            support=cat.baseline_support(fold);physical,details=physical_flat(h,future,support)
            row.update(physical=physical,physical_details=details,context=context_metrics(future,contexts[r['event_id']]),
                       local_goal_center_m_s=float(np.median(near_goals)),distance_from_local_goal_center_m_s=abs(r['requested_goal_m_s']-float(np.median(near_goals))),
                       nearest_training=nearest_training_distances(h,future,train[fold].raw_prefix,train[fold].absolute_future,list(train[fold].event_ids)),
                       exact_copy_of_own_observed_future=fingerprint(future)==fingerprint(observed[fold].absolute_future[own[fold][r['event_id']]]),
                       counterfactual_ground_truth_available=False)
            cp=details['crossing_proxy'];row['merge_structure']='already_crossed' if cp['status']=='already_crossed_at_start' else 'never_crossed' if cp['status']=='never_crossed' else 'recrossing' if cp['recrossings'] or len(cp['forward_times_s'])>1 else 'crossed_once'
            matched=local_reference_ids(neighbors,near_goals,r['requested_goal_m_s']);row['local_reference_event_ids']=[x[0] for x in matched]
            row['local_reference_goal_mismatch_m_s']=[abs(x[1]-r['requested_goal_m_s']) for x in matched]
            for metric,value in physical.items():
                if isinstance(value,(int,float)):
                    local_comparisons[(r['method'],r['seed'])][metric][0].append(value)
                    local_comparisons[(r['method'],r['seed'])][metric][1].extend(reference_descriptors[fold][refs[fold][eid]][metric] for eid,_ in matched if reference_descriptors[fold][refs[fold][eid]][metric] is not None)
        evaluated.append(row)
        if (index+1)%100==0:print(f'Analysis physical/context/reference {index+1}/{len(records)}',flush=True)
    jsonl(out/'metrics/scenario_metrics.jsonl',evaluated)
    summaries={};response_rows=[];prefix_table=[];pair_rows=[];responsiveness_table=[];seed_table=[];physical_tables=[];context_tables=[];stage_rows=[];figure_trajectories=[]
    for method in ('conditioned','unconditioned','ridge','constant_velocity','goal_aware_kinematic'):
        for seed in ((42,43,44) if method in ('conditioned','unconditioned') else (None,)):
            subset=[r for r in evaluated if (r['method'],r['seed'])==(method,seed)];responses=[]
            for eid,goalrows in groups.items():
                ordered=[next(r for r in subset if r['record_id']==g['record_id']) for g in goalrows]
                if any(r['status']!='OK' for r in ordered):continue
                futures=[outputs[(method,seed,r['record_id'])] for r in ordered];h=prefixes[(method,seed,ordered[0]['record_id'])]
                response=prefix_response(h,[r['requested_goal_m_s'] for r in ordered],futures)
                center=np.median(goalrows[0]['prepared']['training_neighbor_goal_distribution_m_s']);distance=np.abs(np.asarray(response['requested_goal_m_s'])-center)
                response['physical_trends_by_local_goal_center_distance']={metric:{'distance_m_s':distance.tolist(),'Spearman':correlation(ranks(distance),ranks(v['values']))} for metric,v in response['physical_trends'].items()}
                response.update(method=method,seed=seed,event_id=eid,fold=ordered[0]['fold']);responses.append(response);response_rows.append(response)
                for pair in response['all_pairs']:
                    pair_rows.append({'method':method,'seed':seed,'event_id':eid,'ranks':pair['ranks'],'achieved_difference_m_s':pair['achieved_difference_m_s'],**pair['metrics']})
                    for stage,distance in pair['metrics']['stage_control_distances'].items():stage_rows.append({'method':method,'seed':seed,'event_id':eid,'ranks':pair['ranks'],'stage':stage,**distance})
            summary=responsiveness_summary(subset,responses);summary['duplicates']=duplicate_summary(subset)
            valid=[r for r in subset if r['status']=='OK'];summary['physical']={metric:stats([r['physical'][metric] for r in valid if r['physical'][metric] is not None]) for metric,v in (valid[0]['physical'].items() if valid else []) if isinstance(v,(int,float))}
            summary['crossing_counts']={label:sum(r['physical']['crossing_status']==label for r in valid) for label in ('crossed','never_crossed','already_crossed_at_start')}
            summary['recrossing_records']=sum(r['physical']['recrossings']>0 for r in valid);summary['backward_records']=sum(r['physical']['backward_intervals']>0 for r in valid)
            summary['exact_own_reference_future_copies']=sum(r['exact_copy_of_own_observed_future'] for r in valid)
            summary['context']={side:{'available_records':sum(r['context']['neighbors'][side]['available_frames']>0 for r in valid),'full_replay_records':sum(r['context']['neighbors'][side]['available_frames']==50 for r in valid),
                'no_replay_records':sum(r['context']['neighbors'][side]['available_frames']==0 for r in valid),'negative_signed_clearance_records':sum(r['context']['neighbors'][side]['negative_signed_clearance_frames']>0 for r in valid),
                'minimum_clearance_m':stats([r['context']['neighbors'][side]['longitudinal_clearance_m']['min'] for r in valid if r['context']['neighbors'][side]['longitudinal_clearance_m']['min'] is not None])} for side in ('leader','follower')}
            summary['by_fold']={str(f):responsiveness_summary([r for r in subset if r['fold']==f],[r for r in responses if r['fold']==f]) for f in (1,2,3)}
            key=f'{method}_seed{seed}';summaries[key]=summary
            if responses:
                table={'method':method,'seed':seed,'scenarios':len(subset),'complete_prefixes':len(responses),'adjacent_success':summary['adjacent_success'],'adjacent_ties':summary['adjacent_ties'],'adjacent_inversions':summary['adjacent_inversions'],
                       'adjacent_undefined':summary['undefined_adjacent_pairs'],'all_pair_success':summary['all_pair_success'],'all_pair_ties':summary['all_pair_ties'],'all_pair_inversions':summary['all_pair_inversions'],'all_pair_undefined':summary['undefined_all_pairs'],
                       'goal_MAE_m_s':summary['goal']['MAE_m_s'],'goal_RMSE_m_s':summary['goal']['RMSE_m_s'],'median_achieved_span_m_s':summary['response_distributions']['achieved_span_m_s']['median'],'median_response_slope':summary['response_distributions']['response_slope']['median']}
                responsiveness_table.append(table)
                if method=='conditioned':
                    seed_table.append(dict(table,failed_records=len(subset)-len(valid),unique_outputs=summary['duplicates']['unique_outputs'],duplicate_records=summary['duplicates']['duplicate_records_beyond_first'],context=summary['context'],
                        median_jerk_RMS_m_s3=summary['physical']['jerk_magnitude_m_s3__RMS']['median'],median_longitudinal_acceleration_RMS_m_s2=summary['physical']['longitudinal_acceleration_m_s2__RMS']['median'],**summary['crossing_counts'],recrossing_records=summary['recrossing_records']))
                    between=between_prefix_data(valid,[outputs[(method,seed,r['record_id'])] for r in valid],[prefixes[(method,seed,r['record_id'])] for r in valid]);csv_table(out/f'metrics/diversity/between_prefix_seed{seed}.csv',between)
                    summary['between_prefix_distances']={k:stats([r[k] for r in between]) for k in ('mean_2D_m','RMS_2D_m','anchored_mean_2D_m','shape_RMS_m')}
                    if seed==42:
                        byevent={r['event_id']:r for r in responses};prefix_table=[]
                        for eid,planned_rows in groups.items():
                            v=byevent.get(eid)
                            prefix_table.append({'prefix_id':eid,'fold':planned_rows[0]['fold'],'analysis_status':'OK' if v else 'INCOMPLETE_UNDEFINED',
                                'requested_span_m_s':planned_rows[-1]['goal_m_s']-planned_rows[0]['goal_m_s'],'achieved_span_m_s':None if v is None else v['achieved_span_m_s'],
                                'span_ratio':None if v is None else v['span_ratio'],'rank_correlation':None if v is None else v['rank_correlation'],'inversions':None if v is None else v['adjacent_inversions'],
                                'unique_outputs':None if v is None else v['unique_futures'],'median_pairwise_trajectory_distance_m':None if v is None else v['pairwise_trajectory_distance_median_m']})
                        representatives=neutral_representatives(responses);atomic_json(out/'figure_data/representative_selection.json',representatives,exclusive=True)
                        for chosen in representatives:
                            for item in valid:
                                if item['event_id']==chosen['event_id']:
                                    h=prefixes[(method,seed,item['record_id'])];q=outputs[(method,seed,item['record_id'])]
                                    for frame,point in enumerate(np.concatenate((h[:,:2],q))):figure_trajectories.append({'representative_role':chosen['role'],'event_id':item['event_id'],'rank':item['control_rank'],'goal_m_s':item['requested_goal_m_s'],'frame':frame,'time_s':frame*.1,'X_m':point[0],'Y_m':point[1]})
            for rank in range(1,5):
                vr=[r for r in valid if r['control_rank']==rank]
                physical_tables.append({'method':method,'seed':seed,'rank':rank,'records':len(vr),'backward_records':sum(r['physical']['backward_intervals']>0 for r in vr),
                    **{label:sum(r['merge_structure']==label for r in vr) for label in ('crossed_once','never_crossed','already_crossed','recrossing')},
                    **{metric+'__median':float(np.median([r['physical'][metric] for r in vr])) if vr else None for metric in ('seam_acceleration_norm_m_s2','longitudinal_acceleration_m_s2__RMS','acceleration_magnitude_m_s2__RMS','jerk_magnitude_m_s3__RMS','jerk_magnitude_m_s3__max_absolute','longitudinal_progress_m','lateral_total_variation_m')},
                    **{metric+'__distribution':stats([r['physical'][metric] for r in vr]) for metric in ('seam_acceleration_norm_m_s2','longitudinal_acceleration_m_s2__RMS','jerk_magnitude_m_s3__RMS')}})
                for side in ('leader','follower'):
                    neighbors=[r['context']['neighbors'][side] for r in vr];clearance=[n['longitudinal_clearance_m']['min'] for n in neighbors if n['longitudinal_clearance_m']['min'] is not None]
                    context_tables.append({'method':method,'seed':seed,'rank':rank,'side':side,'attempts':len(vr),'usable_context_records':len(clearance),'full_replay_records':sum(n['available_frames']==50 for n in neighbors),
                        'negative_signed_clearance_records':sum(n['negative_signed_clearance_frames']>0 for n in neighbors),'minimum_clearance_m_distribution':stats(clearance),
                        'minimum_front_center_distance_m_distribution':stats([n['front_center_planar_distance_m']['min'] for n in neighbors if n['front_center_planar_distance_m']['min'] is not None]),
                        'interpretation':'fixed-background longitudinal extent compatibility; not collision/safety'})
    # Negative control must be exact: same H with four fictitious labels.
    for method in ('conditioned','unconditioned','ridge','constant_velocity','goal_aware_kinematic'):
        for seed in ((42,43,44) if method in ('conditioned','unconditioned') else (None,)):
            if not any(r['method']==method and r['seed']==seed for r in responsiveness_table):
                sub=[r for r in evaluated if (r['method'],r['seed'])==(method,seed)];ss=summaries[f'{method}_seed{seed}']
                responsiveness_table.append({'method':method,'seed':seed,'scenarios':len(sub),'complete_prefixes':0,'adjacent_success':0,'adjacent_ties':0,'adjacent_inversions':0,'adjacent_undefined':3*len(groups),
                    'all_pair_success':0,'all_pair_ties':0,'all_pair_inversions':0,'all_pair_undefined':6*len(groups),'goal_MAE_m_s':ss.get('goal',{}).get('MAE_m_s'),'goal_RMSE_m_s':ss.get('goal',{}).get('RMSE_m_s'),
                    'median_achieved_span_m_s':None,'median_response_slope':None})
                if method=='conditioned' and seed==42:
                    prefix_table=[{'prefix_id':eid,'fold':g[0]['fold'],'analysis_status':'INCOMPLETE_UNDEFINED','requested_span_m_s':g[-1]['goal_m_s']-g[0]['goal_m_s'],'achieved_span_m_s':None,'inversions':None,'unique_outputs':None} for eid,g in groups.items()]
                if method=='conditioned':seed_table.append(dict(responsiveness_table[-1],failed_records=len(sub)-ss['valid_records'],unique_outputs=ss['duplicates']['unique_outputs'],context=ss['context']))
    for response in response_rows:
        if response['method'] in ('unconditioned','constant_velocity') and response['unique_futures']!=1:raise ValueError('Unconditioned/constant-velocity fictitious-label negative control changed')
    jsonl(out/'metrics/responsiveness/prefix_responses.jsonl',response_rows);jsonl(out/'metrics/diversity/within_prefix_pairs.jsonl',pair_rows)
    csv_table(out/'tables/control_responsiveness.csv',responsiveness_table);csv_table(out/'tables/prefix_controllability_primary.csv',prefix_table);csv_table(out/'tables/physical_by_goal_rank.csv',physical_tables)
    csv_table(out/'tables/seed_sensitivity.csv',seed_table);csv_table(out/'tables/context_diagnostics.csv',context_tables);csv_table(out/'metrics/stages/within_prefix_control_distances.csv',stage_rows)
    figure_rows=[{'method':r['method'],'seed':r['seed'],'record_id':r['record_id'],'event_id':r['event_id'],'rank':r['control_rank'],'requested_goal_m_s':r['requested_goal_m_s'],'achieved_goal_m_s':r['achieved_goal_m_s'],
                  'goal_center_distance_m_s':r['distance_from_local_goal_center_m_s'],**r['physical']} for r in evaluated if r['status']=='OK']
    csv_table(out/'figure_data/scenario_descriptors.csv',figure_rows);csv_table(out/'figure_data/representative_trajectories.csv',figure_trajectories)
    context_curves=[]
    for row in evaluated:
        if row['status']!='OK':continue
        for side,neighbor in row['context']['neighbors'].items():
            for i,(gap,clearance,relative) in enumerate(zip(neighbor['front_center_gap_by_frame_m'],neighbor['clearance_by_frame_m'],neighbor['relative_gap_velocity_by_frame_m_s'])):
                context_curves.append({'method':row['method'],'seed':row['seed'],'record_id':row['record_id'],'event_id':row['event_id'],'rank':row['control_rank'],'side':side,'future_time_s':(i+1)*.1,'front_center_gap_m':gap,'signed_clearance_m':clearance,'relative_gap_velocity_m_s':relative})
    csv_table(out/'figure_data/fixed_background_context_curves.csv',context_curves)
    csv_table(out/'figure_data/response_span_and_ordering.csv',[{k:r[k] for k in ('method','seed','event_id','fold','achieved_span_m_s','requested_span_m_s','span_ratio','response_slope','rank_correlation','adjacent_inversions','adjacent_ties')} for r in response_rows])
    distributions={f'{method}_seed{seed}':{metric:distribution_comparison(values[0],values[1]) for metric,values in metrics.items() if values[0] and values[1]} for (method,seed),metrics in local_comparisons.items()}
    atomic_json(out/'metrics/local_reference_distributions.json',distributions,exclusive=True)
    summaries['interpretation']={'primary_seed':42,'sensitivity_seeds':[43,44],'conditioned_records':600,'source_prefixes':50,'independent_scenarios':False,'counterfactual_ground_truth':False,'counterfactual_accuracy_metrics':False,
        'physical_acceptance_percentage':None,'interpretation':'limited controlled transformation; physical realism remains limited'}
    atomic_json(out/'tables/summary.json',summaries,exclusive=True)
