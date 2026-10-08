"""Serial, restart-safe fitting of the complete recording-blocked experiment."""
import argparse,json,os,sys,subprocess,time,shutil,uuid
from pathlib import Path
import numpy as np
from .artifacts import *
from .dataset import Catalog,project_root
from .trajectory_model import build_model,compile_model,tensorflow
from .training_loop import epoch_history,with_logging_metrics,fitting_dataset
from .baselines import select_ridge

def fit_one(cat,root,kind,fold,seed):
    folder=model_path(root,kind,fold,seed)
    if folder.exists():raise FileExistsError('Worker requires new output directory')
    folder.mkdir(parents=True);c=contract(cat,kind,fold,seed);atomic_json(folder/'contract.json',c);start=time.perf_counter()
    if kind in ('conditioned','unconditioned'):
        env=configure_cpu(seed);tf=tensorflow();tf.keras.backend.clear_session();s=cat.scalers(fold)
        train=cat.training(fold,'TRAIN',kind=='conditioned');val=cat.training(fold,'VALIDATION',kind=='conditioned')
        model=with_logging_metrics(compile_model(build_model(kind=='conditioned',seed),s),s);history={'epoch':[]}
        initial=hashlib.sha256(b''.join(w.tobytes() for w in model.get_weights())).hexdigest()
        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                epoch_history(history,epoch+1,logs);atomic_json(folder/'history.json',history)
                print(f'{kind} fold={fold} seed={seed} epoch={epoch+1}/150 loss={logs["loss"]:.8g} val_loss={logs["val_loss"]:.8g} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        model.fit(fitting_dataset(train,seed,True),validation_data=fitting_dataset(val,seed,False),epochs=150,verbose=0,callbacks=[Progress()])
        model.save(folder/'model.keras');atomic_json(folder/'environment.json',env)
        loaded=tf.keras.models.load_model(folder/'model.keras',compile=False)
        if loaded.count_params()!=model.count_params():raise ValueError('Saved model differs')
        c.update(final_epoch=150,parameters=model.count_params(),initial_weights_sha256=initial)
    elif kind=='ridge':
        m,selection=select_ridge(cat.training(fold,'TRAIN',True),cat.training(fold,'VALIDATION',True),cat.scalers(fold))
        np.savez_compressed(folder/'coefficients.npz',coefficients=m.coefficients,intercept=m.intercept)
        atomic_json(folder/'selection.json',selection);c.update(alpha=m.alpha,selection_role='VALIDATION')
    else:atomic_json(folder/'support.json',cat.baseline_support(fold))
    c.update(elapsed_s=time.perf_counter()-start,finished_at=utc());complete(folder,c)

def run(project,root,dry=False):
    cat=Catalog(project);root=Path(root).resolve();allowed=(cat.project/'runs').resolve()
    if root==allowed or not root.is_relative_to(allowed):raise ValueError('Use a named run within project/runs')
    tasks=matrix()+[('ridge',f,None) for f in (1,2,3)]+[(k,f,None) for k in ('constant_velocity','goal_aware_kinematic') for f in (1,2,3)]
    if shutil.disk_usage(cat.project).free<1024**3:raise OSError('At least 1 GiB free space required')
    if dry:
        for k,f,s in tasks:
            p=model_path(root,k,f,s);done=(p/'complete.json').exists()
            if done:verify_run(cat,p,k,f,s)
            print(k,f,s,'COMPLETE_VERIFIED' if done else 'PENDING')
        return
    root.mkdir(parents=True,exist_ok=True)
    with lock(root/'execution.lock'):
        for number,(k,f,s) in enumerate(tasks,1):
            p=model_path(root,k,f,s)
            if (p/'complete.json').exists():verify_run(cat,p,k,f,s);print('Verified; skip',k,f,s);continue
            if p.exists():
                if not (p/'contract.json').exists() or json.loads((p/'contract.json').read_text())!=contract(cat,k,f,s):raise ValueError('Unknown incomplete directory')
                q=root/'incomplete'/uuid.uuid4().hex;q.parent.mkdir(exist_ok=True);p.rename(q)
            print(f'[{number}/{len(tasks)}] {k} fold={f} seed={s}',flush=True)
            env=dict(os.environ,**CPU_POLICY,PYTHONHASHSEED=str(s or 42));log=root/'logs'/f'{k}_{f}_{s}.log';log.parent.mkdir(exist_ok=True)
            args=[sys.executable,'-B','-m','autonomous_scenarios.training.train_models','--project',str(cat.project),'--root',str(root),'--worker','--kind',k,'--fold',str(f)]
            if s is not None:args+=['--seed',str(s)]
            with log.open('a',encoding='utf-8') as output:
                proc=subprocess.Popen(args,cwd=cat.project,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
                for line in proc.stdout:print(line,end='',flush=True);output.write(line);output.flush()
                if proc.wait()!=0:raise RuntimeError('Worker failed; inspect '+str(log))
            verify_run(cat,p,k,f,s)
        finalize(cat,root);print('All 18 neural models, 3 ridge models and 6 baseline bindings verified; evaluation remains a separate command.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=project_root());p.add_argument('--root',type=Path);p.add_argument('--dry-run',action='store_true');p.add_argument('--verify',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--kind',choices=['conditioned','unconditioned','ridge','constant_velocity','goal_aware_kinematic']);p.add_argument('--fold',type=int,choices=[1,2,3]);p.add_argument('--seed',type=int,choices=[42,43,44]);a=p.parse_args();root=a.root or a.project/'runs/models'
    from .snapshot import verify_snapshot
    snapshot=verify_snapshot(a.project)
    if (a.dry_run or a.verify) and not snapshot['prepared_data_present']:
        print(json.dumps(dict(snapshot,local_artifact_verification='NOT_AVAILABLE: run prepare and train first',training_executed=False),indent=2))
        if a.dry_run:
            for k,f,seed in matrix()+[('ridge',f,None) for f in (1,2,3)]+[(k,f,None) for k in ('constant_velocity','goal_aware_kinematic') for f in (1,2,3)]:print(k,f,seed,'PENDING_LOCAL_DATA_AND_MODELS')
        return
    if a.verify and not (root/'manifest.json').is_file():
        Catalog(a.project)
        print(json.dumps(dict(snapshot,local_artifact_verification='PREPARED_DATA_VERIFIED_MODELS_NOT_COMPLETE'),indent=2));return
    if a.verify:print(json.dumps(verify_models(Catalog(a.project),root),indent=2))
    elif a.worker:fit_one(Catalog(a.project),root,a.kind,a.fold,a.seed)
    else:run(a.project,root,a.dry_run)
if __name__=='__main__':main()
