"""Exact reproduction of prespecified experiment training-only matching and controls."""
import json
import numpy as np
from autonomous_scenarios.training.data import read_csv

DESCRIPTORS=("x29","x29_minus_x0","vx_OLS_last_1s","vy_mean_last_1s","ay_two_half_seconds")
def descriptors(prefix):
    if prefix.ndim!=3 or prefix.shape[1:]!=(30,4): raise ValueError("Observed prefixes only")
    x,y=prefix[:,:,0],prefix[:,:,1];t=np.arange(11,dtype=float)*.1;t-=t.mean()
    vx=(x[:,19:30]@t)/(t@t)
    return np.column_stack((x[:,29],x[:,29]-x[:,0],vx,y[:,29]-y[:,19],4*(y[:,29]-2*y[:,24]+y[:,19])))

def fit_training_support(training_trajectories,ids):
    if ids!=sorted(ids) or len(set(ids))!=len(ids): raise ValueError("Training IDs must be unique and lexicographically sorted for ties")
    h=descriptors(training_trajectories[:,:30,:]);mean=h.mean(axis=0);std=h.std(axis=0)
    if not np.isfinite(h).all() or np.any(std<=0): raise ValueError("Invalid matching scale")
    z=(h-mean)/std;g=training_trajectories[:,79,1]-training_trajectories[:,69,1]
    d=np.linalg.norm(z[:,None,:]-z[None,:,:],axis=2);np.fill_diagonal(d,np.inf)
    order=np.argsort(d,axis=1,kind="stable")
    spans={k:np.quantile(g[order[:,:k]],.8,axis=1)-np.quantile(g[order[:,:k]],.2,axis=1) for k in (5,10,20)}
    limit=float(np.quantile(np.take_along_axis(d,order[:,19:20],axis=1)[:,0],.95))
    y=training_trajectories[:,:30,1];r=y[:,10:30]-y[:,:20]
    background=float(np.median(np.quantile(r,.8,axis=1)-np.quantile(r,.2,axis=1)))
    return dict(ids=ids,descriptors=h,mean=mean,std=std,z=z,goals=g,distance=d,order=order,spans=spans,limit=limit,background=background)

def query_observed_prefix(prefix,s):
    z=(descriptors(prefix[None,:,:])[0]-s["mean"])/s["std"]
    d=np.linalg.norm(s["z"]-z,axis=1);order=np.argsort(d,kind="stable")[:20]
    goals=np.quantile(s["goals"][order],[.2,.4,.6,.8])
    eligible=bool(d[order[-1]]<=s["limit"] and goals[0]>0 and np.all(np.diff(goals)>0) and goals[-1]-goals[0]>s["background"])
    return {"neighbor_ids":[s["ids"][j] for j in order],"neighbor_goals":s["goals"][order].tolist(),
            "goal_values":goals.tolist(),"radius":float(d[order[-1]]),"eligible":eligible}

