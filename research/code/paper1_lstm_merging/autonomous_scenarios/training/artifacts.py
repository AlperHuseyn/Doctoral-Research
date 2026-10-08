"""Artifact integrity, serial execution, and deterministic CPU configuration."""
import json,os,sys,hashlib,uuid,datetime,contextlib
from pathlib import Path
import numpy as np
from .data import sha,PROTOCOL_SHA
from .trajectory_model import CONFIG,architecture_spec,canonical_hash
CPU_POLICY={'CUDA_VISIBLE_DEVICES':'-1','TF_DETERMINISTIC_OPS':'1','TF_ENABLE_ONEDNN_OPTS':'0','TF_NUM_INTRAOP_THREADS':'1','TF_NUM_INTEROP_THREADS':'1','TF_CPP_MIN_LOG_LEVEL':'2','PYTHONUNBUFFERED':'1'}
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic_json(path,obj,exclusive=False):
    if exclusive and Path(path).exists():raise FileExistsError(path)
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp-'+uuid.uuid4().hex)
    with tmp.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def matrix():return [(kind,fold,seed) for kind in ('conditioned','unconditioned') for fold in (1,2,3) for seed in (42,43,44)]
def configure_cpu(seed=42):
    os.environ.update(CPU_POLICY)
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU');tf.config.threading.set_intra_op_parallelism_threads(1);tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.experimental.enable_op_determinism()
    import keras,platform
    if (np.__version__,tf.__version__,keras.__version__)!=('2.4.3','2.21.0','3.15.1'):raise ValueError('Use the documented package versions')
    return {'python':platform.python_version(),'numpy':np.__version__,'tensorflow':tf.__version__,'keras':keras.__version__,'platform':platform.system(),'devices':[str(d) for d in tf.config.get_visible_devices()],'settings':dict(CPU_POLICY,PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'))}
def contract(cat,kind,fold,seed=None):
    train=cat.observed(fold,'TRAIN')['event_id'].tolist();val=cat.observed(fold,'VALIDATION')['event_id'].tolist()
    return {'kind':kind,'fold':fold,'seed':seed,'configuration_sha256':PROTOCOL_SHA,'dataset_manifest_sha256':sha(cat.run/'manifest.json'),'scaler_sha256':sha(cat.run/f'fold{fold}/scalers.json'),'training_configuration':CONFIG.digest,'train_ids':train,'validation_ids':val,'fresh_initialization':True,'warm_start':False,'outer_data_used_for_fitting':False}
def complete(folder,metadata):
    folder=Path(folder)
    if (folder/'complete.json').exists():raise FileExistsError('Completion already exists')
    files={p.name:sha(p) for p in folder.iterdir() if p.is_file() and '.tmp-' not in p.name}
    atomic_json(folder/'complete.json',dict(metadata,files=files,status='COMPLETE'))
def verify_run(cat,folder,kind,fold,seed=None):
    folder=Path(folder);r=json.loads((folder/'complete.json').read_text());expected=contract(cat,kind,fold,seed)
    if r['status']!='COMPLETE' or any(r[k]!=v for k,v in expected.items()):raise ValueError('Run provenance mismatch')
    for n,h in r['files'].items():
        if Path(n).name!=n or sha(folder/n)!=h:raise ValueError('Artifact hash mismatch')
    if kind in ('conditioned','unconditioned'):
        history=json.loads((folder/'history.json').read_text())
        if history['epoch']!=list(range(1,151)) or r['final_epoch']!=150 or r['parameters']!=architecture_spec(kind=='conditioned')['parameters']:raise ValueError('Neural artifact contract failed')
        for k in ('loss','val_loss','position_term','increment_term','val_position_term','val_increment_term'):
            if len(history[k])!=150 or not np.isfinite(history[k]).all():raise ValueError('Incomplete/nonfinite history')
    return r

def verify_models(cat,root=None):
    root=Path(root or cat.project/'runs/models');manifest=root/'manifest.json'
    if not manifest.is_file():raise PermissionError('All models must be finalized before outer evaluation')
    m=json.loads(manifest.read_text())
    expected=[(k,f,s) for k,f,s in matrix()]+[('ridge',f,None) for f in (1,2,3)]+[(k,f,None) for k in ('constant_velocity','goal_aware_kinematic') for f in (1,2,3)]
    if m['configuration_sha256']!=PROTOCOL_SHA or len(m['models'])!=27 or {(r['kind'],r['fold'],r['seed']) for r in m['models']}!=set(expected):raise PermissionError('Incomplete model manifest')
    for r in m['models']:
        p=(root/r['path']).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p/'complete.json')!=r['receipt_sha256']:raise PermissionError('Model receipt differs')
        verify_run(cat,p,r['kind'],r['fold'],r['seed'])
    return m

def model_path(root,kind,fold,seed=None):return Path(root)/kind/f'fold_{fold}'/(f'seed_{seed}' if seed is not None else 'fit')
def finalize(cat,root):
    rows=[]
    for kind,fold,seed in matrix()+[('ridge',f,None) for f in (1,2,3)]+[(k,f,None) for k in ('constant_velocity','goal_aware_kinematic') for f in (1,2,3)]:
        p=model_path(root,kind,fold,seed);verify_run(cat,p,kind,fold,seed);rows.append({'kind':kind,'fold':fold,'seed':seed,'path':p.relative_to(root).as_posix(),'receipt_sha256':sha(p/'complete.json')})
    atomic_json(Path(root)/'manifest.json',{'configuration_sha256':PROTOCOL_SHA,'models':rows});return verify_models(cat,root)

@contextlib.contextmanager
def lock(path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a+b') as f:
        if p.stat().st_size==0:f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)
