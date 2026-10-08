"""SI raw position-derived diagnostics for observed30 + future50; no repair."""
import numpy as np
from autonomous_scenarios.evaluation.statistics import summary
DT=.1
STAGES={'approach':(30,35),'alignment':(35,40),'merge':(40,41),'stabilization':(41,80)}
def positions(prefix,future):
    h=np.asarray(prefix,dtype=np.float64);f=np.asarray(future,dtype=np.float64)
    if h.shape not in ((30,4),(30,2)) or f.shape!=(50,2) or not np.isfinite(h).all() or not np.isfinite(f).all():raise ValueError('Finite observed30/future50 positions required')
    return np.concatenate((h[:,:2],f),axis=0)

def derivatives(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all():raise ValueError('FiniteXY positions required')
    velocity=np.diff(p,axis=0)/DT;acceleration=np.diff(velocity,axis=0)/DT;jerk=np.diff(acceleration,axis=0)/DT
    return {'velocity':velocity,'velocity_endpoints':np.arange(1,len(p)),
            'acceleration':acceleration,'acceleration_endpoints':np.arange(2,len(p)),
            'jerk':jerk,'jerk_endpoints':np.arange(3,len(p))}

def achieved_goal(future):
    f=np.asarray(future,dtype=np.float64)
    if f.shape!=(50,2) or not np.isfinite(f).all():raise ValueError('Invalid future')
    return float((f[49,1]-f[39,1])/1.)

def crossing_proxy(p,boundary,direction):
    if direction not in (-1,1) or not np.isfinite(boundary):raise ValueError('Nonzero prespecified training direction required')
    u=(np.asarray(p)[:,0]-boundary)*direction;forward=[];reverse=[]
    for i in range(len(u)-1):
        if u[i]<0 and u[i+1]>=0:forward.append(float((i-u[i]/(u[i+1]-u[i]))*DT))
        if u[i]>=0 and u[i+1]<0:reverse.append(float((i-u[i]/(u[i+1]-u[i]))*DT))
    return {'status':'already_crossed_at_start' if u[0]>=0 else 'crossed' if forward else 'never_crossed',
            'forward_times_s':forward,'reverse_times_s':reverse,'recrossings':len(reverse),
            'boundary_x_m':float(boundary),'direction':direction,'map_certified':False}

def stage_metrics(p):
    result={}
    for name,(lo,hi) in STAGES.items():
        segment=np.asarray(p)[lo:hi];d=derivatives(segment)
        result[name]={'frames':hi-lo,'lateral_position_m':summary(segment[:,0]),'longitudinal_position_m':summary(segment[:,1]),
                      'longitudinal_speed_m_s':summary(d['velocity'][:,1]),'lateral_rate_m_s':summary(d['velocity'][:,0]),
                      'acceleration_m_s2':summary(np.linalg.norm(d['acceleration'],axis=1)),
                      'jerk_m_s3':summary(np.linalg.norm(d['jerk'],axis=1))}
    return result

def physical_metrics(prefix,future,crossing=None):
    p=positions(prefix,future);d=derivatives(p)
    v=d['velocity'][d['velocity_endpoints']>=30];a=d['acceleration'][d['acceleration_endpoints']>=30];j=d['jerk'][d['jerk_endpoints']>=30]
    delta=np.diff(p,axis=0)[29:];tol=64*np.finfo(np.float64).eps*np.maximum(1,np.maximum(np.abs(p[29:-1,1]),np.abs(p[30:,1])))
    seam_change=d['velocity'][29]-d['velocity'][28]
    result={'sample_interval_s':DT,'future_frames':50,'physical_acceptance':None,'seam_displacement_m':delta[0].tolist(),
            'seam_velocity_change_m_s':seam_change.tolist(),'seam_acceleration_m_s2':d['acceleration'][28].tolist(),
            'seam_jerk_m_s3':d['jerk'][27].tolist(),'position_step_m':summary(np.linalg.norm(delta,axis=1)),
            'backward_longitudinal_intervals':int(np.sum(delta[:,1]<-tol)),'longitudinal_speed_m_s':summary(v[:,1]),
            'planar_speed_m_s':summary(np.linalg.norm(v,axis=1)),'lateral_rate_m_s':summary(v[:,0]),
            'longitudinal_acceleration_m_s2':summary(a[:,1]),'lateral_acceleration_m_s2':summary(a[:,0]),
            'acceleration_magnitude_m_s2':summary(np.linalg.norm(a,axis=1)),
            'longitudinal_jerk_m_s3':summary(j[:,1]),'lateral_jerk_m_s3':summary(j[:,0]),'jerk_magnitude_m_s3':summary(np.linalg.norm(j,axis=1)),
            'lateral_excursion_m':float(np.ptp(p[29:,0])),'lateral_net_displacement_m':float(p[-1,0]-p[29,0]),
            'longitudinal_progress_m':float(p[-1,1]-p[29,1]),'final_position_m':p[-1].tolist(),
            'final_second_mean_longitudinal_speed_m_s':achieved_goal(future),'stages':stage_metrics(p),
            'road_lane_feasibility':'not certified; no registered lane geometry','postprocessing':'none'}
    if crossing:result['crossing_proxy']=crossing_proxy(p,crossing['crossing_proxy_x_m'],crossing['crossing_proxy_direction'])
    return result

def factual_metrics(prefix,prediction,reference,factual_goal,crossing=None):
    p,q=positions(prefix,prediction),positions(prefix,reference);error=np.asarray(prediction)-np.asarray(reference)
    distance=np.linalg.norm(error,axis=1);d,e=derivatives(p),derivatives(q)
    result={'interpretation':'oracle-goal conditional completion','online_prediction':False,'ADE_5s_m':float(distance.mean()),
            'FDE_m':float(distance[-1]),'axis_MAE_m':np.abs(error).mean(axis=0).tolist(),'axis_RMSE_m':np.sqrt((error**2).mean(axis=0)).tolist(),
            'goal_error_m_s':float(abs(achieved_goal(prediction)-factual_goal)),
            'longitudinal_speed_error_m_s':summary((d['velocity']-e['velocity'])[29:,1]),
            'longitudinal_acceleration_error_m_s2':summary((d['acceleration']-e['acceleration'])[28:,1]),
            'horizons':{str(sec):{'ADE_m':float(distance[:sec*10].mean()),'endpoint_error_m':float(distance[sec*10-1])} for sec in (1,2,3,4,5)},
            'stage_errors':{name:{'ADE_m':float(distance[lo-30:hi-30].mean()),'axis_RMSE_m':np.sqrt(np.mean(error[lo-30:hi-30]**2,axis=0)).tolist()} for name,(lo,hi) in STAGES.items()},
            'physical':physical_metrics(prefix,prediction,crossing)}
    if crossing:
        cp,cq=crossing_proxy(p,crossing['crossing_proxy_x_m'],crossing['crossing_proxy_direction']),crossing_proxy(q,crossing['crossing_proxy_x_m'],crossing['crossing_proxy_direction'])
        result['crossing_proxy_time_error_s']=abs(cp['forward_times_s'][0]-cq['forward_times_s'][0]) if cp['forward_times_s'] and cq['forward_times_s'] else None
    return result
