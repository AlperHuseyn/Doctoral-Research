"""Prespecified continuous responsiveness/diversity tools; synthetic tests only in4C."""
from collections import defaultdict
import hashlib,json
import numpy as np
from autonomous_scenarios.evaluation.trajectory_metrics import positions,derivatives,achieved_goal,physical_metrics

def rankdata(values):
    """Average ranks for exact ties, implemented without optional dependencies."""
    x=np.asarray(values);order=np.argsort(x,kind='stable');out=np.empty(len(x),dtype=float);lo=0
    while lo<len(x):
        hi=lo+1
        while hi<len(x) and x[order[hi]]==x[order[lo]]:hi+=1
        out[order[lo:hi]]=(lo+1+hi)/2;lo=hi
    return out

def fingerprint(values):
    a=np.array(values,dtype='<f8',copy=True,order='C')
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all():raise ValueError('Finite XY sequence fingerprint required')
    a[a==0]=0
    header=json.dumps({'shape':list(a.shape),'dtype':'<f8'},sort_keys=True).encode()
    return hashlib.sha256(header+a.tobytes()).hexdigest()

def descriptor(prefix,future):
    m=physical_metrics(prefix,future)
    return {k:m[k] for k in ('lateral_excursion_m','lateral_net_displacement_m','longitudinal_progress_m','final_second_mean_longitudinal_speed_m_s')} | {
        k+'_'+stat:m[k][stat] for k in ('longitudinal_speed_m_s','longitudinal_acceleration_m_s2','lateral_rate_m_s','longitudinal_jerk_m_s3') for stat in ('mean','min','max','mean_absolute','RMS','max_absolute')}

def pair_distances(prefix_a,a,prefix_b,b):
    pa,pb=positions(prefix_a,a),positions(prefix_b,b);a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    delta=a-b;anchored=(a-pa[29])-(b-pb[29]);shape=delta-delta.mean(axis=0)
    da,db=derivatives(pa),derivatives(pb);v=da['velocity'][29:]-db['velocity'][29:];acc=da['acceleration'][28:]-db['acceleration'][28:]
    desc_a,desc_b=descriptor(prefix_a,a),descriptor(prefix_b,b)
    return {'mean_pointwise_2D_m':float(np.linalg.norm(delta,axis=1).mean()),'axis_MAE_m':np.abs(delta).mean(axis=0).tolist(),
            'axis_RMSE_m':np.sqrt((delta**2).mean(axis=0)).tolist(),'anchored_mean_pointwise_2D_m':float(np.linalg.norm(anchored,axis=1).mean()),
            'translation_insensitive_shape_RMS_m':float(np.sqrt(np.sum(shape**2,axis=1).mean())),
            'translation_vector_m':delta.mean(axis=0).tolist(),'longitudinal_speed_profile_RMSE_m_s':float(np.sqrt(np.mean(v[:,1]**2))),
            'longitudinal_acceleration_profile_RMSE_m_s2':float(np.sqrt(np.mean(acc[:,1]**2))),
            'exact_duplicate':fingerprint(a)==fingerprint(b),'binary_near_duplicate':None,
            'descriptor_differences':{k:desc_a[k]-desc_b[k] for k in desc_a}}

def response_metrics(prefix,requested,futures):
    c=np.asarray(requested,dtype=np.float64);f=np.asarray(futures,dtype=np.float64)
    if c.shape!=(4,) or f.shape!=(4,50,2) or not np.isfinite(c).all() or not np.all(np.diff(c)>0):raise ValueError('Exactly four ordered prespecified controls required')
    achieved=np.array([achieved_goal(x) for x in f]);dc=c-c.mean();slope=float(dc@(achieved-achieved.mean())/(dc@dc))
    ranks=rankdata(achieved);rank_correlation=None if np.ptp(ranks)==0 else float(np.corrcoef(rankdata(c),ranks)[0,1])
    differences=np.diff(achieved)
    pattern='unchanged' if np.all(differences==0) else 'increasing' if np.all(differences>0) else 'reversing' if np.all(differences<0) else 'mixed'
    return {'requested_goal_m_s':c.tolist(),'achieved_goal_m_s':achieved.tolist(),'goal_abs_error_m_s':np.abs(achieved-c).tolist(),
            'response_slope':slope,'rank_correlation':rank_correlation,'achieved_span_m_s':float(np.ptp(achieved)),
            'requested_span_m_s':float(np.ptp(c)),'span_ratio':float(np.ptp(achieved)/np.ptp(c)),
            'signed_endpoint_span_ratio':float((achieved[-1]-achieved[0])/(c[-1]-c[0])),
            'adjacent_comparisons':[{'pair':[i,i+1],'achieved_difference_m_s':float(d),'tie':bool(d==0),'inversion':bool(d<0)} for i,d in enumerate(differences)],
            'pairwise_comparisons':[{'pair':[i,j],'tie':bool(achieved[j]==achieved[i]),'inversion':bool(achieved[j]<achieved[i]),
                                    'distances':pair_distances(prefix,f[i],prefix,f[j])} for i in range(4) for j in range(i+1,4)],
            'adjacent_ties':int(np.sum(differences==0)),'adjacent_inversions':int(np.sum(differences<0)),
            'diagnostic_pattern':pattern,'physical_per_goal':[physical_metrics(prefix,x) for x in f],
            'causality':'input-to-generator response only; not identified real-driver causal effect'}

def distribution_comparison(generated,reference):
    a,b=np.asarray(generated,dtype=np.float64).reshape(-1),np.asarray(reference,dtype=np.float64).reshape(-1)
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Finite nonempty distribution samples required')
    points=np.sort(np.unique(np.concatenate((a,b))));sa,sb=np.sort(a),np.sort(b)
    ks=float(np.max(np.abs(np.searchsorted(sa,points,side='right')/len(a)-np.searchsorted(sb,points,side='right')/len(b))))
    def ecdf(x):return {'values':x.tolist(),'cumulative_probability':(np.arange(1,len(x)+1)/len(x)).tolist(),'quantiles':np.quantile(x,[0,.05,.25,.5,.75,.95,1]).tolist()}
    wasserstein=float(np.sum(np.abs(np.searchsorted(sa,points[:-1],side='right')/len(a)-np.searchsorted(sb,points[:-1],side='right')/len(b))*np.diff(points)))
    return {'generated':ecdf(sa),'reference':ecdf(sb),'Wasserstein_physical_unit':wasserstein,
            'KS_descriptive_statistic':ks,'p_value':None,'independence_assumed':False}

def duplicate_relations(outputs,ids,references=None,reference_ids=None):
    if len(outputs)!=len(ids) or len(set(ids))!=len(ids):raise ValueError('Output identity mismatch')
    groups=defaultdict(list)
    for i,x in zip(ids,outputs):groups[fingerprint(x)].append(i)
    for indices in groups.values():
        a=np.asarray(outputs[ids.index(indices[0])])
        if not all(np.array_equal(a,outputs[ids.index(k)]) for k in indices):raise ValueError('Hash collision/numeric duplicate mismatch')
    copies={}
    if references is not None:
        if reference_ids is None or len(reference_ids)!=len(references):raise ValueError('Reference identity mismatch')
        for i,x in zip(ids,outputs):copies[i]=[r for y,r in zip(references,reference_ids) if fingerprint(x)==fingerprint(y) and np.array_equal(x,y)]
    return {'exact_unique_outputs':len(groups),'duplicate_records_beyond_first':len(outputs)-len(groups),
            'duplicate_groups':[v for v in groups.values() if len(v)>1],'exact_reference_copies':copies,'binary_near_duplicate_count':None}

def local_reference_ids(neighbor_ids,neighbor_goals,requested_goal):
    if len(neighbor_ids)!=20 or len(neighbor_goals)!=20 or len(set(neighbor_ids))!=20:raise ValueError('Prespecified20-neighbor reference set required')
    return sorted(zip(neighbor_ids,neighbor_goals),key=lambda p:(abs(p[1]-requested_goal),p[0]))[:5]

def nearest_reference_distances(prefix,future,references):
    """References are explicit fold-training inputs only; no source lookup here."""
    if not references:raise ValueError('Reference population empty')
    records=[{'reference_id':rid,'metrics':pair_distances(prefix,future,h,f)} for rid,h,f in references]
    keys=('mean_pointwise_2D_m','anchored_mean_pointwise_2D_m','translation_insensitive_shape_RMS_m','longitudinal_speed_profile_RMSE_m_s','longitudinal_acceleration_profile_RMSE_m_s2')
    return {k:min(records,key=lambda r:(r['metrics'][k],r['reference_id'])) for k in keys}

def diversity_levels(records):
    """Explicitly separate condition-driven pairs from different-prefix pairs."""
    pairs={'within_prefix_condition_driven':[],'between_prefix_input_driven':[]}
    for i,a in enumerate(records):
        for b in records[i+1:]:
            key='within_prefix_condition_driven' if a['event_id']==b['event_id'] else 'between_prefix_input_driven'
            pairs[key].append({'a':a['record_id'],'b':b['record_id'],'metrics':pair_distances(a['prefix'],a['future'],b['prefix'],b['future'])})
    return pairs|{'stochastic_diversity':False,'binary_novelty_rule':None}
