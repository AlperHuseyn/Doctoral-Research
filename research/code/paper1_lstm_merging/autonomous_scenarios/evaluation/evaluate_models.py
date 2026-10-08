"""Recording-blocked oracle-goal completion and matched-reference diagnostics."""
import argparse,json
from pathlib import Path
import numpy as np
from autonomous_scenarios.training.dataset import Catalog,project_root
from autonomous_scenarios.training.artifacts import verify_models,configure_cpu,atomic_json,utc
from autonomous_scenarios.training.data import jsonl,sha,array_hash
from autonomous_scenarios.generation.predict import load,predict
from .factual_metrics import score,physical_flat
from .summarize_models import summarize

METHODS=('conditioned','unconditioned','ridge','constant_velocity','goal_aware_kinematic')
def evaluate(project,models,output):
    cat=Catalog(project);verify_models(cat,models);env=configure_cpu();output=Path(output)
    if output.exists():raise FileExistsError('Use a new evaluation directory')
    output.mkdir(parents=True);records=[];refs=[];opened=utc()
    for fold in (1,2,3):
        b=cat.outer(fold,False,models);s=cat.scalers(fold);support=cat.baseline_support(fold)
        for i,eid in enumerate(b.event_ids):refs.append({'event_id':eid,'fold':fold,'physical':physical_flat(b.raw_prefix[i],b.absolute_future[i],support)[0]})
        for method in METHODS:
            for seed in ((42,43,44) if method in ('conditioned','unconditioned') else (None,)):
                model=load(cat,models,method,fold,seed);future,raw,inputs=predict(model,method,b.raw_prefix,b.factual_goals,s)
                again,_,_=predict(model,method,b.raw_prefix,b.factual_goals,s)
                if not np.array_equal(future,again,equal_nan=True):raise ValueError('Deterministic inference differs')
                folder=output/'predictions'/method;folder.mkdir(parents=True,exist_ok=True)
                arrays={'event_id':b.event_ids,'prefix':b.raw_prefix,'reference':b.absolute_future,'factual_goal':b.factual_goals,'p29':b.p29,'future':future}
                if raw is not None:arrays.update(raw_normalized_increments=raw,normalized_model_input=inputs)
                np.savez_compressed(folder/f'fold{fold}_seed{seed}.npz',**arrays)
                for i,eid in enumerate(b.event_ids):records.append(dict(event_id=eid,fold=fold,recording=int(eid.split(':')[2]),method=method,seed=seed,interpretation='oracle-goal conditional completion' if method in ('conditioned','ridge','goal_aware_kinematic') else 'goal-free future completion',output_sha256=array_hash(future[i]),**score(b.raw_prefix[i],future[i],b.absolute_future[i],b.factual_goals[i],support)))
                if seed is not None:
                    from autonomous_scenarios.training.trajectory_model import tensorflow
                    tensorflow().keras.backend.clear_session()
    if len(records)!=2835 or len(refs)!=315 or len({r['event_id'] for r in refs})!=315:raise ValueError('Evaluation accounting differs')
    jsonl(output/'predictions.jsonl',records);jsonl(output/'references.jsonl',refs);atomic_json(output/'summary.json',summarize(records,refs))
    verify_models(cat,models)
    atomic_json(output/'manifest.json',{'configuration_sha256':cat.manifest['configuration_sha256'],'model_manifest_sha256':sha(Path(models)/'manifest.json'),'environment':env,'evaluation_started':opened,'counts':{'events':315,'prediction_records':2835},'model_fitting':False,'files':{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()}})
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=project_root());p.add_argument('--models',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();evaluate(a.project,a.models or a.project/'runs/models',a.output or a.project/'runs/evaluation')
if __name__=='__main__':main()
