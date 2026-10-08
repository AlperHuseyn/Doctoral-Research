"""Evaluation-only fixed recorded neighbors; never imported by inference."""
import json
import numpy as np
from autonomous_scenarios.training.data import sha
from autonomous_scenarios.evaluation.statistics import summary


def evaluate_context(future,context):
    f=np.asarray(future,dtype=np.float64)
    if f.shape!=(50,2) or not np.isfinite(f).all():raise ValueError('Finite physical future50x2 required')
    result={'event_id':context['event_id'],'evaluation_only':True,'reactive_traffic':False,'safety_certificate':False,'neighbors':{}}
    for side in ('leader','follower'):
        n=context['neighbors'][side];clearance=[];distance=[];aligned=[];missing=0;dimensions_missing=0
        if len(n['replay'])!=50 or len(n['replay_times_ms'])!=50:raise ValueError('Wrong replay schedule')
        for i,(time,obs) in enumerate(zip(n['replay_times_ms'],n['replay'])):
            if obs is None:missing+=1;aligned.append(None);continue
            if n['cutoff'] is None or obs['track_id']!=n['cutoff']['track_id'] or obs['global_time_ms']!=time or obs['recording_epoch_ms']!=context['recording_epoch_ms']:raise ValueError('Replay identity/time mismatch')
            p=np.asarray(obs['position_m']);distance.append(float(np.linalg.norm(p-f[i])))
            length=obs['length_m'] if side=='leader' else context['ego_cutoff']['length_m']
            if length is None:dimensions_missing+=1;aligned.append(None);continue
            gap=float(p[1]-f[i,1]) if side=='leader' else float(f[i,1]-p[1])
            value=gap-length;clearance.append(value);aligned.append(value)
        result['neighbors'][side]={'available_frames':50-missing,'missing_frames':missing,'dimension_missing_frames':dimensions_missing,
                                    'longitudinal_clearance_m':summary(clearance),'clearance_by_frame_m':aligned,
                                    'front_center_planar_distance_m':summary(distance),'missing_cutoff_reason':n['missing_reason']}
    result['limitation']='Fixed recorded paths do not react; signed longitudinal clearance does not establish lateral overlap or collision. No inferred road geometry.'
    return result