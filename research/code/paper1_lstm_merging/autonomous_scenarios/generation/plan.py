"""Exact scenario identities and TRAIN-neighborhood controls."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from autonomous_scenarios.training.data import read_csv
from autonomous_scenarios.training.support import fit_training_support,query_observed_prefix

def tasks():
    out=[{'method':m,'seed':s,'fold':f} for m in ('conditioned','unconditioned') for s in (42,43,44) for f in (1,2,3)]
    return out+[{'method':m,'seed':None,'fold':f} for m in ('goal_aware_kinematic','ridge','constant_velocity') for f in (1,2,3)]
def block_path(root,task):return Path(root)/('conditioned' if task['method']=='conditioned' else 'controls')/f"{task['method']}_seed{task['seed']}_fold{task['fold']}"
def load_plan(cat):
    rows=read_csv(cat.project/'configs/scenario_plan.csv');groups=defaultdict(list);support={}
    for f in (1,2,3):
        b=cat.training(f,'TRAIN',False);x=np.concatenate((b.raw_prefix,np.pad(b.absolute_future,((0,0),(0,0),(0,2)))),axis=1)
        support[f]=fit_training_support(x,list(b.event_ids))
    for r in rows:
        for key in ('fold','recording_epoch_ms','dataset_index'):r[key]=int(r[key])
        for key in ('goal_m_s','goal_quantile'):r[key]=float(r[key])
        r['control_rank']=[.2,.4,.6,.8].index(r['goal_quantile'])+1
        obs=cat.observed(r['fold'],'OUTER');i=list(obs['event_id']).index(r['source_event_id']);q=query_observed_prefix(obs['absolute_observed_features'][i],support[r['fold']])
        if not q['eligible'] or q['neighbor_ids']!=json.loads(r['neighbor_ids']) or q['goal_values'][r['control_rank']-1]!=r['goal_m_s']:raise ValueError('Scenario support differs')
        r['prepared']={'training_neighbor_ids':q['neighbor_ids'],'training_neighbor_goal_distribution_m_s':q['neighbor_goals']};groups[r['source_event_id']].append(r)
    if len(rows)!=200 or len(groups)!=50 or any(len(g)!=4 for g in groups.values()):raise ValueError('Scenario plan differs')
    return rows,dict(groups)
