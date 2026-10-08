"""Strict fold-training-only statistics and exact target representations."""
import numpy as np
from autonomous_scenarios.training.data import INPUT_FEATURES,AXES,derive_targets,observed_prefix

def statistics(values,feature_order,units):
    values=np.asarray(values,dtype=np.float64)
    if values.shape[-1]!=len(feature_order) or not np.isfinite(values).all() or values.size==0:
        raise ValueError("Nonfinite/empty values or feature-order mismatch")
    flat=values.reshape(-1,len(feature_order)); mean=flat.mean(axis=0); std=flat.std(axis=0,ddof=0)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
        raise ValueError("Nonfinite or zero standard deviation: no fallback allowed")
    return {"feature_order":list(feature_order),"units":list(units),"mean":mean.tolist(),"std":std.tolist(),
            "count_per_feature":len(flat),"ddof":0,"dtype":"float64","scope":"fold_training_events_only"}

def fit_fold_scalers(training_trajectories,training_event_ids):
    x=np.asarray(training_trajectories,dtype=np.float64)
    if len(x)!=len(training_event_ids) or len(set(training_event_ids))!=len(x):
        raise ValueError("Training membership/count mismatch")
    targets=derive_targets(x)
    result={"training_events":len(x),"training_event_ids":list(training_event_ids),
            "input":statistics(observed_prefix(x[:,:30,:]),INPUT_FEATURES,("m","m","m/s","m/s^2")),
            "goal":statistics(targets["factual_goal"][:,None],("final_second_mean_longitudinal_speed",),("m/s",)),
            "increments":statistics(targets["future_increments"],("delta_x_m","delta_y_m"),("m","m")),
            "offset":statistics(targets["future_offsets"],AXES,("m","m"))}
    result["offset"]["application"]="divide offsets/errors by std only; mean stored as provenance, not subtracted in loss or ridge target"
    validate_scalers(result)
    return result

def validate_scalers(s):
    for key,order,expected in (("input",INPUT_FEATURES,s["training_events"]*30),
                               ("goal",("final_second_mean_longitudinal_speed",),s["training_events"]),
                               ("increments",("delta_x_m","delta_y_m"),s["training_events"]*50),
                               ("offset",AXES,s["training_events"]*50)):
        component=s[key]
        if component["feature_order"]!=list(order) or component["count_per_feature"]!=expected or component["ddof"]!=0:
            raise ValueError("Scaler feature/count/ddof mismatch")
        for field in ("mean","std"):
            v=np.asarray(component[field]);
            if v.shape!=(len(order),) or not np.isfinite(v).all() or field=="std" and np.any(v<=0):
                raise ValueError("Invalid scaler: "+key)

def standardize(values,component):
    return (np.asarray(values,dtype=np.float64)-np.asarray(component["mean"]))/np.asarray(component["std"])

def normalize_inputs(prefix,s):
    validate_scalers(s)
    return standardize(observed_prefix(prefix),s["input"])

def normalize_goals(goal,s):
    return standardize(np.asarray(goal,dtype=np.float64)[:,None],s["goal"])[:,0]

def normalize_increments(increments,s):
    return standardize(increments,s["increments"])

def integrate_normalized_increments(values,p29,s):
    values=np.asarray(values,dtype=np.float64); p29=np.asarray(p29,dtype=np.float64)
    if values.ndim!=3 or values.shape[1:]!=(50,2) or p29.shape!=(len(values),2):
        raise ValueError("Invalid normalized-increment/origin shape")
    increments=values*np.asarray(s["increments"]["std"])+np.asarray(s["increments"]["mean"])
    return p29[:,None,:]+np.cumsum(increments,axis=1)

def condition_observed_inputs(normalized_prefix,normalized_goal):
    h=np.asarray(normalized_prefix);g=np.asarray(normalized_goal)
    if h.ndim!=3 or h.shape[1:]!=(30,4) or g.shape!=(len(h),): raise ValueError("Invalid explicit condition interface")
    return np.concatenate((h,np.broadcast_to(g[:,None,None],(len(h),30,1))),axis=2)

def ridge_features(normalized_prefix,normalized_goal):
    h=np.asarray(normalized_prefix);g=np.asarray(normalized_goal)
    if h.shape[1:]!=(30,4) or g.shape!=(len(h),): raise ValueError("Invalid ridge view")
    return np.column_stack((h.reshape(len(h),120,order="C"),g))

def observed_ols_velocity(prefix):
    h=np.asarray(prefix,dtype=np.float64)
    if h.ndim!=3 or h.shape[1:]!=(30,4): raise ValueError("OLS accepts observed prefixes only")
    t=np.arange(11,dtype=float)*.1;t-=t.mean()
    return (h[:,19:30,:2]*t[None,:,None]).sum(axis=1)/(t@t)

def fit_lateral_template(training_trajectories):
    x=np.asarray(training_trajectories,dtype=np.float64)
    t=np.arange(1,51,dtype=float)*.1
    vx=observed_ols_velocity(x[:,:30,:])[:,0]
    residual=x[:,30:80,0]-x[:,29:30,0]-vx[:,None]*t
    return residual.mean(axis=0)

def analytic_kinematic_positions(prefix,goal,lateral_template):
    """Prespecified formula for analytic unit fixtures; no outer execution in experiment."""
    prefix=np.asarray(prefix);goal=np.asarray(goal);t=np.arange(1,51,dtype=float)*.1
    v=observed_ols_velocity(prefix);p29=prefix[:,29,:2]
    result=np.empty((len(prefix),50,2),dtype=np.float64)
    result[:,:,0]=p29[:,0,None]+v[:,0,None]*t+np.asarray(lateral_template)[None,:]
    a=(goal-v[:,1])/4.5
    result[:,:,1]=p29[:,1,None]+v[:,1,None]*t+.5*a[:,None]*t*t
    return result
