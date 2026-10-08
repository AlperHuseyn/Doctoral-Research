"""Prespecified outer metrics: raw SI positions; descriptive replicated-seed summaries."""
import numpy as np
from autonomous_scenarios.evaluation.trajectory_metrics import factual_metrics, physical_metrics, derivatives, positions, STAGES, achieved_goal
from autonomous_scenarios.evaluation.control_metrics import distribution_comparison

ACCURACY_KEYS=('ADE_5s_m','FDE_m','lateral_MAE_m','lateral_RMSE_m','longitudinal_MAE_m','longitudinal_RMSE_m','final_lateral_absolute_error_m','final_longitudinal_absolute_error_m')+tuple(f'endpoint_{s}s_m' for s in range(1,6))

def stats(values):
    a=np.asarray(values,dtype=np.float64)
    if not len(a):return {'n':0}
    if not np.isfinite(a).all():raise ValueError('Do not omit nonfinite observations')
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),'std_ddof0':float(a.std()),'min':float(a.min()),'max':float(a.max()),**{f'q{int(q*100):02d}':float(np.quantile(a,q)) for q in (.05,.25,.75,.95)}}

def physical_flat(prefix,future,support):
    p=physical_metrics(prefix,future,support);sequence=positions(prefix,future);d=derivatives(sequence)
    out={'seam_displacement_norm_m':float(np.linalg.norm(p['seam_displacement_m'])),
         'seam_velocity_change_norm_m_s':float(np.linalg.norm(p['seam_velocity_change_m_s'])),
         'seam_acceleration_norm_m_s2':float(np.linalg.norm(p['seam_acceleration_m_s2'])),
         'seam_jerk_norm_m_s3':float(np.linalg.norm(p['seam_jerk_m_s3'])),
         'maximum_adjacent_displacement_m':p['position_step_m']['max'],
         'backward_intervals':p['backward_longitudinal_intervals'],
         'lateral_total_variation_m':float(np.abs(np.diff(sequence[29:,0])).sum()),
         'lateral_excursion_m':p['lateral_excursion_m'],'lateral_net_displacement_m':p['lateral_net_displacement_m'],
         'longitudinal_progress_m':p['longitudinal_progress_m'],
         'final_second_speed_m_s':achieved_goal(future),'terminal_longitudinal_speed_m_s':float(d['velocity'][-1,1]),
         'terminal_planar_speed_m_s':float(np.linalg.norm(d['velocity'][-1]))}
    for channel in ('longitudinal_speed_m_s','planar_speed_m_s','lateral_rate_m_s','longitudinal_acceleration_m_s2','lateral_acceleration_m_s2','acceleration_magnitude_m_s2','longitudinal_jerk_m_s3','lateral_jerk_m_s3','jerk_magnitude_m_s3'):
        for measure in ('mean','median','RMS','mean_absolute','min','max','max_absolute'):
            out[channel+'__'+measure]=p[channel][measure]
    crossing=p.get('crossing_proxy',{})
    out.update(crossing_status=crossing.get('status'),crossing_first_time_s=(crossing.get('forward_times_s') or [None])[0],recrossings=crossing.get('recrossings'))
    return out,p

def score(prefix,future,reference,goal,support):
    future=np.asarray(future)
    if future.shape!=(50,2):return {'status':'MALFORMED_SHAPE','shape':list(future.shape)}
    if not np.isfinite(future).all():return {'status':'NONFINITE_OUTPUT'}
    m=factual_metrics(prefix,future,reference,goal,support);e=future-reference
    physical,details=physical_flat(prefix,future,support)
    accuracy={k:m[k] for k in ('ADE_5s_m','FDE_m')}
    for axis,name in enumerate(('lateral','longitudinal')):
        accuracy.update({name+'_MAE_m':m['axis_MAE_m'][axis],name+'_RMSE_m':m['axis_RMSE_m'][axis],
                         'final_'+name+'_signed_error_m':float(e[-1,axis]),'final_'+name+'_absolute_error_m':float(abs(e[-1,axis]))})
    for sec in range(1,6):
        accuracy[f'endpoint_{sec}s_m']=m['horizons'][str(sec)]['endpoint_error_m'];accuracy[f'ADE_{sec}s_m']=m['horizons'][str(sec)]['ADE_m']
    achieved=achieved_goal(future)
    stages={name:{'ADE_m':float(np.linalg.norm(e[lo-30:hi-30],axis=1).mean()),'lateral_MAE_m':float(abs(e[lo-30:hi-30,0]).mean()),'longitudinal_MAE_m':float(abs(e[lo-30:hi-30,1]).mean()),'lateral_RMSE_m':float(np.sqrt(np.mean(e[lo-30:hi-30,0]**2))),'longitudinal_RMSE_m':float(np.sqrt(np.mean(e[lo-30:hi-30,1]**2)))} for name,(lo,hi) in STAGES.items()}
    return {'status':'OK','accuracy':accuracy,'requested_goal_m_s':float(goal),'achieved_goal_m_s':achieved,'signed_goal_error_m_s':achieved-float(goal),'absolute_goal_error_m_s':abs(achieved-float(goal)),
            'physical':physical,'physical_details':details,'stages':stages,'crossing_time_error_s':m.get('crossing_proxy_time_error_s')}

def ranks(a):
    a=np.asarray(a);order=np.argsort(a,kind='stable');result=np.empty(len(a),dtype=float);i=0
    while i<len(a):
        j=i+1
        while j<len(a) and a[order[j]]==a[order[i]]:j+=1
        result[order[i:j]]=(i+j-1)/2+1;i=j
    return result

def correlation(x,y):
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    return None if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0 else float(np.corrcoef(x,y)[0,1])

def goal_statistics(rows):
    x=np.array([r['requested_goal_m_s'] for r in rows]);y=np.array([r['achieved_goal_m_s'] for r in rows]);e=y-x
    if not len(x):return {'n':0}
    slope=float(np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2)) if np.ptp(x)>0 else None
    return {'n':len(x),'MAE_m_s':float(abs(e).mean()),'RMSE_m_s':float(np.sqrt(np.mean(e*e))),'signed_error':stats(e),'Pearson':correlation(x,y),'Spearman':correlation(ranks(x),ranks(y)),
            'slope':slope,'intercept':None if slope is None else float(y.mean()-slope*x.mean()),'interpretation':'cross-event factual association, not a fixed-prefix condition intervention'}

def paired(a,b,keys=ACCURACY_KEYS):
    if set(a)!=set(b):raise ValueError('Paired populations must be identical')
    out={}
    for key in keys:
        dif=np.array([a[e]['accuracy'][key]-b[e]['accuracy'][key] for e in sorted(a)])
        out[key]={'difference_conditioned_minus_comparator':stats(dif),'conditioned_win_fraction':float(np.mean(dif<0)),'exact_tie_fraction':float(np.mean(dif==0))}
    return out

def distribution(a,b):return distribution_comparison(a,b)
