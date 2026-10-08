"""Prespecified descriptive summaries, with no inference over replicated seeds."""
import numpy as np
from autonomous_scenarios.evaluation.factual_metrics import stats,goal_statistics,paired,distribution,ACCURACY_KEYS

def group_summary(rows,refs):
    valid=[r for r in rows if r['status']=='OK'];reference={r['event_id']:r for r in refs}
    if not valid:return {'attempts':len(rows),'valid':0}
    physical_keys=[k for k,v in valid[0]['physical'].items() if isinstance(v,(int,float))]
    out={'attempts':len(rows),'valid':len(valid),'unique_events':len({r['event_id'] for r in rows}),
         'accuracy':{k:stats([r['accuracy'][k] for r in valid]) for k in valid[0]['accuracy']},'goal_tracking':goal_statistics(valid),
         'physical':{k:stats([r['physical'][k] for r in valid if r['physical'][k] is not None]) for k in physical_keys},
         'backward_motion_records':sum(r['physical']['backward_intervals']>0 for r in valid),
         'backward_motion_unique_events':len({r['event_id'] for r in valid if r['physical']['backward_intervals']>0}),
         'stages':{s:{k:stats([r['stages'][s][k] for r in valid]) for k in valid[0]['stages'][s]} for s in valid[0]['stages']},
         'crossing_status_counts':{s:sum(r['physical']['crossing_status']==s for r in valid) for s in ('crossed','never_crossed','already_crossed_at_start')},
         'crossing_time_error_s':stats([r['crossing_time_error_s'] for r in valid if r['crossing_time_error_s'] is not None]),
         'physical_distribution_comparison':{k:distribution([r['physical'][k] for r in valid if r['physical'][k] is not None],[reference[r['event_id']]['physical'][k] for r in valid if r['physical'][k] is not None and reference[r['event_id']]['physical'][k] is not None]) for k in physical_keys if k!='crossing_first_time_s'}}
    return out

def summarize(rows,refs):
    out={'unit_of_analysis':'315 distinct event identities; neural seeds are repeated fitted models, not independent road users','statistical_inference':'descriptive only; no p-values, bootstrap, seed selection, or prediction ensemble','methods':{},'paired_comparisons':{},'reference':{}}
    for fold in (0,1,2,3):
        rr=refs if fold==0 else [r for r in refs if r['fold']==fold]
        keys=[k for k,v in rr[0]['physical'].items() if isinstance(v,(int,float))]
        out['reference'][str(fold)]={'n':len(rr),'backward_events':sum(r['physical']['backward_intervals']>0 for r in rr),'physical':{k:stats([r['physical'][k] for r in rr if r['physical'][k] is not None]) for k in keys},'crossing_status_counts':{s:sum(r['physical']['crossing_status']==s for r in rr) for s in ('crossed','never_crossed','already_crossed_at_start')}}
    for method in ('conditioned','unconditioned','ridge','constant_velocity','goal_aware_kinematic'):
        pool=[r for r in rows if r['method']==method];neural=method in ('conditioned','unconditioned');result={'pooled_replicated_rows':group_summary(pool,refs),'folds':{},'seed_pooled':{}}
        for fold in (1,2,3):
            fr=[r for r in pool if r['fold']==fold];fs={'combined_replicated_rows':group_summary(fr,refs),'seeds':{}}
            if neural:
                for seed in (42,43,44):fs['seeds'][str(seed)]=group_summary([r for r in fr if r['seed']==seed],refs)
                fs['seed_stability']={k:stats([fs['seeds'][str(s)]['accuracy'][k]['mean'] for s in (42,43,44)]) for k in ACCURACY_KEYS}
                for k in ('MAE_m_s','RMSE_m_s'):fs['seed_stability']['goal_'+k]=stats([fs['seeds'][str(s)]['goal_tracking'][k] for s in (42,43,44)])
                for k in ('maximum_adjacent_displacement_m','seam_displacement_norm_m','jerk_magnitude_m_s3__RMS','longitudinal_acceleration_m_s2__RMS'):
                    fs['seed_stability']['physical_'+k]=stats([fs['seeds'][str(s)]['physical'][k]['mean'] for s in (42,43,44)])
            result['folds'][str(fold)]=fs
        if neural:
            for seed in (42,43,44):result['seed_pooled'][str(seed)]=group_summary([r for r in pool if r['seed']==seed],refs)
            # Descriptive mean of scalar metrics per event: NOT an ensemble prediction.
            valid=[r for r in pool if r['status']=='OK'];ids=sorted({r['event_id'] for r in valid})
            result['event_mean_over_seeds_accuracy']={k:stats([np.mean([r['accuracy'][k] for r in valid if r['event_id']==eid]) for eid in ids]) for k in ACCURACY_KEYS}
        result['macro_recording_mean_accuracy']={k:float(np.mean([result['folds'][str(f)]['combined_replicated_rows']['accuracy'][k]['mean'] for f in (1,2,3)])) for k in ACCURACY_KEYS}
        out['methods'][method]=result
    for comparator in ('unconditioned','constant_velocity','goal_aware_kinematic','ridge'):
        comparisons={}
        for fold in (0,1,2,3):
            per_seed={}
            for seed in (42,43,44):
                a={r['event_id']:r for r in rows if r['method']=='conditioned' and r['seed']==seed and (fold==0 or r['fold']==fold)}
                b={r['event_id']:r for r in rows if r['method']==comparator and (r['seed']==seed if comparator=='unconditioned' else r['seed'] is None) and (fold==0 or r['fold']==fold)}
                if any(r['status']!='OK' for r in list(a.values())+list(b.values())):
                    per_seed[str(seed)]={'status':'INCOMPLETE_PAIRED_METRICS_FAILURES_RETAINED'}
                else:per_seed[str(seed)]=paired(a,b)
            comparisons[str(fold)]={'per_seed':per_seed}
        out['paired_comparisons'][comparator]=comparisons
    return out
