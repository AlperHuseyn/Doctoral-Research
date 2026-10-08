"""Controlled comparisons, never counterfactual prediction accuracy."""
import itertools,collections
import numpy as np
from autonomous_scenarios.evaluation.trajectory_metrics import achieved_goal,STAGES,physical_metrics,derivatives,positions
from autonomous_scenarios.evaluation.control_metrics import response_metrics,pair_distances,fingerprint,distribution_comparison
from autonomous_scenarios.evaluation.factual_metrics import stats,goal_statistics,physical_flat,correlation,ranks
from autonomous_scenarios.evaluation.context_metrics import evaluate_context

def pair_metrics(prefix,a,b):
    result=pair_distances(prefix,a,prefix,b);delta=np.asarray(a)-np.asarray(b)
    result.update(RMS_pointwise_2D_m=float(np.sqrt(np.mean(np.sum(delta*delta,axis=1)))),final_position_distance_m=float(np.linalg.norm(delta[-1])),
                  stage_control_distances={name:{'mean_2D_m':float(np.linalg.norm(delta[lo-30:hi-30],axis=1).mean()),'lateral_MAE_m':float(np.abs(delta[lo-30:hi-30,0]).mean()),'longitudinal_MAE_m':float(np.abs(delta[lo-30:hi-30,1]).mean())} for name,(lo,hi) in STAGES.items()})
    return result

def prefix_response(prefix,goals,futures):
    response=response_metrics(prefix,goals,futures)
    response['strict_monotonic']=bool(np.all(np.diff(response['achieved_goal_m_s'])>0))
    response['adjacent_successes']=3-response['adjacent_ties']-response['adjacent_inversions']
    comparisons=response['pairwise_comparisons'];response['all_pair_successes']=sum(not r['tie'] and not r['inversion'] for r in comparisons)
    response['all_pair_ties']=sum(r['tie'] for r in comparisons);response['all_pair_inversions']=sum(r['inversion'] for r in comparisons)
    response['all_pairs']=[{'ranks':[i+1,j+1],'achieved_difference_m_s':float(response['achieved_goal_m_s'][j]-response['achieved_goal_m_s'][i]),'metrics':pair_metrics(prefix,futures[i],futures[j])} for i,j in itertools.combinations(range(4),2)]
    response['unique_futures']=len({fingerprint(f) for f in futures})
    response['pairwise_trajectory_distance_median_m']=float(np.median([x['metrics']['mean_pointwise_2D_m'] for x in response['all_pairs']]))
    response['physical_trends']={}
    physical=[physical_flat(prefix,f,None)[0] for f in futures]
    for key in ('seam_displacement_norm_m','seam_velocity_change_norm_m_s','seam_acceleration_norm_m_s2','longitudinal_acceleration_m_s2__RMS','jerk_magnitude_m_s3__RMS','lateral_total_variation_m','longitudinal_progress_m'):
        values=np.array([p[key] for p in physical]);centered=np.array(goals)-np.mean(goals)
        response['physical_trends'][key]={'values':values.tolist(),'slope_per_requested_m_s':float(centered@(values-values.mean())/(centered@centered)),
                                         'Spearman':correlation(ranks(goals),ranks(values)),'adjacent_increases':int(np.sum(np.diff(values)>0)),'adjacent_decreases':int(np.sum(np.diff(values)<0)),'ties':int(np.sum(np.diff(values)==0))}
    return response

def context_metrics(future,context):
    result=evaluate_context(future,context)
    for side,n in result['neighbors'].items():
        original=context['neighbors'][side];clearances=[x for x in n['clearance_by_frame_m'] if x is not None]
        gaps=[None if obs is None else float(obs['position_m'][1]-future[i,1])*(1 if side=='leader' else -1) for i,obs in enumerate(original['replay'])]
        initial=original.get('front_center_gap_m');previous=[initial]+gaps[:-1]
        relative=[None if a is None or b is None else (b-a)/.1 for a,b in zip(previous,gaps)]
        n.update(initial_gap_m=original.get('front_center_gap_m'),initial_clearance_m=original.get('bumper_clearance_m'),
                 observed_prefix_relative_velocity_m_s=original.get('relative_longitudinal_velocity_m_s'),
                 front_center_gap_by_frame_m=gaps,relative_gap_velocity_by_frame_m_s=relative,
                 relative_gap_velocity_m_s=stats([v for v in relative if v is not None]),
                 negative_signed_clearance_frames=sum(x<0 for x in clearances),
                 negative_signed_clearance_interpretation='longitudinal extent/order diagnostic only; not collision or a safety threshold')
    return result

def duplicate_summary(records):
    valid=[r for r in records if r['status']=='OK'];groups=collections.defaultdict(list)
    for r in valid:groups[r['future_fingerprint']].append(r)
    within=collections.Counter();cross=[]
    byprefix=collections.defaultdict(list)
    for r in valid:byprefix[r['event_id']].append(r)
    allprefix=collections.Counter(r['event_id'] for r in records);incomplete=[]
    for eid,count in allprefix.items():
        rows=byprefix.get(eid,[])
        if count==4 and len(rows)==4:within[len({r['future_fingerprint'] for r in rows})]+=1
        else:incomplete.append(eid)
    for g in groups.values():
        if len({r['event_id'] for r in g})>1:cross.append([r['record_id'] for r in g])
    full=len({r.get('full_fingerprint',r['future_fingerprint']) for r in valid})
    return {'attempts':len(records),'finite_outputs':len(valid),'unique_outputs':len(groups),'unique_full_trajectories':full,'duplicate_full_records_beyond_first':len(valid)-full,'duplicate_records_beyond_first':len(valid)-len(groups),
            'prefix_unique_output_counts_complete_prefixes_only':dict(within),'incomplete_prefix_ids':incomplete,'cross_prefix_duplicate_groups':cross,
            'all_duplicate_groups':[[r['record_id'] for r in g] for g in groups.values() if len(g)>1],
            'near_duplicate_binary_cutoff':None,'stochastic_diversity':False}

def nearest_training_distances(prefix,future,reference_prefixes,reference_futures,ids):
    """Vectorized prespecified five-distance search; sorted event-ID tie breaking."""
    a=np.asarray(future,dtype=np.float64);b=np.asarray(reference_futures,dtype=np.float64);h=np.asarray(reference_prefixes,dtype=np.float64)
    if len(b)!=len(ids) or len(set(ids))!=len(ids) or b.shape[1:]!=(50,2):raise ValueError('Explicit training-only reference population required')
    delta=a-b;anchored=(a-prefix[29,:2])-(b-h[:,29,None,:2]);shape=delta-delta.mean(axis=1,keepdims=True)
    sequence=np.concatenate((h[:,:,:2],b),axis=1);pv=np.diff(positions(prefix,a),axis=0)/.1;bv=np.diff(sequence,axis=1)/.1
    pa=np.diff(pv,axis=0)/.1;ba=np.diff(bv,axis=1)/.1
    metrics={'mean_pointwise_2D_m':np.linalg.norm(delta,axis=2).mean(axis=1),'anchored_mean_pointwise_2D_m':np.linalg.norm(anchored,axis=2).mean(axis=1),
             'translation_insensitive_shape_RMS_m':np.sqrt(np.sum(shape*shape,axis=2).mean(axis=1)),
             'longitudinal_speed_profile_RMSE_m_s':np.sqrt(((pv[29:,1]-bv[:,29:,1])**2).mean(axis=1)),
             'longitudinal_acceleration_profile_RMSE_m_s2':np.sqrt(((pa[28:,1]-ba[:,28:,1])**2).mean(axis=1))}
    return {k:{'reference_id':ids[min(range(len(ids)),key=lambda i:(float(values[i]),ids[i]))],
               'distance':float(min(values)),'interpretation':'distance to training reference, not counterfactual ground-truth error'} for k,values in metrics.items()}

def neutral_representatives(prefix_rows):
    """Quantile ranks of span ratio, event-ID ties; plus lowest ratio difficult case."""
    valid=sorted(prefix_rows,key=lambda r:(r['span_ratio'],r['event_id']))
    if not valid:return []
    choices=[('q25',int(np.floor((len(valid)-1)*.25))),('median',int(np.floor((len(valid)-1)*.5))),('q75',int(np.floor((len(valid)-1)*.75))),('difficult_lowest_span_ratio',0)]
    return [{'role':label,'event_id':valid[index]['event_id'],'selection_rule':'rank of achieved/requested span ratio, event-ID ties; lowest ratio difficult case'} for label,index in choices]

def responsiveness_summary(records,responses):
    valid=[r for r in records if r['status']=='OK'];out={'attempts':len(records),'valid_records':len(valid),'complete_prefixes':len(responses),'no_independence_assumed':True}
    planned=len({r['event_id'] for r in records})
    out.update(planned_adjacent_pairs=3*planned,planned_all_pairs=6*planned,undefined_adjacent_pairs=3*(planned-len(responses)),undefined_all_pairs=6*(planned-len(responses)),
               adjacent_success=0,adjacent_ties=0,adjacent_inversions=0,all_pair_success=0,all_pair_ties=0,all_pair_inversions=0,strict_monotonic_prefixes=0,
               adjacent_success_percentage=0.,all_pair_success_percentage=0.)
    if valid:out['goal']=goal_statistics(valid)
    if responses:
        out.update(adjacent_success=sum(x['adjacent_successes'] for x in responses),adjacent_ties=sum(x['adjacent_ties'] for x in responses),adjacent_inversions=sum(x['adjacent_inversions'] for x in responses),
                   all_pair_success=sum(x['all_pair_successes'] for x in responses),all_pair_ties=sum(x['all_pair_ties'] for x in responses),all_pair_inversions=sum(x['all_pair_inversions'] for x in responses),
                   strict_monotonic_prefixes=sum(x['strict_monotonic'] for x in responses))
        out['adjacent_success_percentage']=100*out['adjacent_success']/(3*planned);out['all_pair_success_percentage']=100*out['all_pair_success']/(6*planned)
        out['response_distributions']={key:stats([x[key] for x in responses]) for key in ('achieved_span_m_s','requested_span_m_s','span_ratio','response_slope','pairwise_trajectory_distance_median_m')}
        out['adjacent_achieved_differences_m_s']=stats([x['achieved_difference_m_s'] for row in responses for x in row['adjacent_comparisons']])
    return out
