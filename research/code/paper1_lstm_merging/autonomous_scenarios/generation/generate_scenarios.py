"""Deterministic 50-history x four-goal scenarios and replicated-seed controls."""
import argparse,json,os
from pathlib import Path
import numpy as np
from autonomous_scenarios.training.dataset import Catalog,project_root
from autonomous_scenarios.training.artifacts import verify_models,configure_cpu,atomic_json,utc
from autonomous_scenarios.training.data import jsonl,sha,array_hash
from autonomous_scenarios.evaluation.control_metrics import fingerprint
from autonomous_scenarios.evaluation.trajectory_metrics import achieved_goal
from .plan import tasks,block_path,load_plan
from .predict import load,predict

def execute(project,models,output):
    cat=Catalog(project);verify_models(cat,models);rows,groups=load_plan(cat);env=configure_cpu();output=Path(output)
    if output.exists():raise FileExistsError('Use a new scenario directory; existing predictions are immutable')
    contexts={r['event_id']:r for r in map(json.loads,cat.read('context/evaluation_context.jsonl').read_text().splitlines())}
    output.mkdir(parents=True);started=utc();counts={}
    for task in tasks():
        folder=block_path(output,task);folder.mkdir(parents=True);attempts=folder/'attempts';attempts.mkdir()
        method,seed,fold=task['method'],task['seed'],task['fold'];s=cat.scalers(fold);model=load(cat,models,method,fold,seed)
        h=cat.observed(fold,'OUTER');lookup={str(e):i for i,e in enumerate(h['event_id'])};records=[];futures=[];prefixes=[]
        for row in [r for r in rows if r['fold']==fold]:
            prefix=h['absolute_observed_features'][lookup[row['source_event_id']]];goal=row['goal_m_s'];future=None;raw=None
            meta={'record_id':row['record_id'],'event_id':row['source_event_id'],'recording':row['recording_epoch_ms'],**task,'control_rank':row['control_rank'],'requested_goal_m_s':goal,'prefix_sha256':array_hash(prefix),'reference_future_used_for_generation':False,'postprocessing':'none','condition_semantics':'externally specified TRAIN-neighborhood control' if method in ('conditioned','ridge','goal_aware_kinematic') else 'fictitious label; not supplied to model'}
            try:
                future,raw,inputs=predict(model,method,prefix,goal,s)
                if np.asarray(future).shape!=(50,2) or not np.isfinite(future).all():raise ValueError('Malformed/nonfinite output')
                again,raw2,_=predict(model,method,prefix,goal,s)
                if not np.array_equal(future,again) or raw is not None and not np.array_equal(raw,raw2):raise RuntimeError('Deterministic inference differs')
                achieved=achieved_goal(future);meta.update(status='OK',future_fingerprint=fingerprint(future),full_fingerprint=fingerprint(np.concatenate((prefix[:,:2],future))),achieved_goal_m_s=achieved,absolute_goal_error_m_s=abs(achieved-goal),signed_goal_error_m_s=achieved-goal,deterministic_repeat_exact=True)
            except Exception as exc:meta.update(status='FAILED',failure=str(exc))
            # Every attempt is durable, including raw failed outputs.
            np.savez_compressed(attempts/(row['record_id']+'.npz'),prefix=prefix,future=np.array([]) if future is None else future,normalized_increments=np.array([]) if raw is None else raw)
            atomic_json(attempts/(row['record_id']+'.json'),meta)
            records.append(meta);prefixes.append(prefix);futures.append(future if meta['status']=='OK' else np.full((50,2),np.nan))
        np.savez_compressed(folder/'outputs.npz',prefix=prefixes,future=futures);jsonl(folder/'records.jsonl',records);counts[str(task)]=len(records)
        print(task,'attempts',len(records),'failures',sum(r['status']!='OK' for r in records),flush=True)
        if seed is not None:
            from autonomous_scenarios.training.trajectory_model import tensorflow
            tensorflow().keras.backend.clear_session()
    if sum(counts.values())!=1800:raise ValueError('Scenario and comparator accounting differs')
    from autonomous_scenarios.evaluation.analyze_scenarios import analyze
    analyze(cat,models,None,rows,groups,contexts,output,output/'analysis')
    verify_models(cat,models)
    atomic_json(output/'manifest.json',{'configuration_sha256':cat.manifest['configuration_sha256'],'model_manifest_sha256':sha(Path(models)/'manifest.json'),'plan_sha256':sha(cat.project/'configs/scenario_plan.csv'),'environment':env,'started':started,'counts':counts,'model_fitting':False,'files':{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()}})
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=project_root());p.add_argument('--models',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();execute(a.project,a.models or a.project/'runs/models',a.output or a.project/'runs/scenarios')
if __name__=='__main__':main()
