"""Load verified fitted models; preserve the original batch-shaped numerical paths."""
import numpy as np
from autonomous_scenarios.training.artifacts import model_path,verify_run
from autonomous_scenarios.training.baselines import RidgeModel,ridge_positions,constant_velocity,GoalAwareKinematic
from autonomous_scenarios.training.scaling import normalize_inputs,normalize_goals
from autonomous_scenarios.training.trajectory_model import tensorflow,architecture_spec
from .inference import model_inputs,physical_future

def load(cat,root,method,fold,seed):
    folder=model_path(root,method,fold,seed);receipt=verify_run(cat,folder,method,fold,seed)
    if method in ('conditioned','unconditioned'):
        m=tensorflow().keras.models.load_model(folder/'model.keras',compile=False);spec=architecture_spec(method=='conditioned')
        if m.count_params()!=spec['parameters'] or m.input_shape!=(None,*spec['input_shape']) or m.output_shape!=(None,50,2):raise ValueError('Loaded architecture differs')
        return m
    if method=='ridge':
        with np.load(folder/'coefficients.npz',allow_pickle=False) as d:return RidgeModel(fold,receipt['alpha'],d['coefficients'],d['intercept'],tuple(receipt['train_ids']))
    return GoalAwareKinematic.from_catalog(cat,fold) if method=='goal_aware_kinematic' else None

def predict(model,method,prefix,goals,scalers):
    h=np.asarray(prefix);single=h.ndim==2
    if single:h=h[None];goals=np.array([goals])
    raw=None;inputs=None
    if method in ('conditioned','unconditioned'):
        inputs,_=model_inputs(h,goals if method=='conditioned' else None,scalers,method=='conditioned')
        raw=np.asarray(model(inputs,training=False),dtype=np.float64)
        if raw.shape!=(len(h),50,2):raise ValueError('Malformed neural output')
        # Keep nonfinite raw predictions; callers preserve them as failed records.
        if np.isfinite(raw).all():future=physical_future(raw,h[:,29,:2],scalers)
        else:
            future=np.full((len(h),50,2),np.nan)
            for i,z in enumerate(raw):
                if np.isfinite(z).all():future[i]=physical_future(z,h[i,29,:2],scalers)
    elif method=='ridge':future=ridge_positions(model,normalize_inputs(h,scalers),normalize_goals(np.asarray(goals),scalers),h[:,29,:2],scalers)
    elif method=='goal_aware_kinematic':future=model.predict(prefix,goals[0] if single else goals)
    else:future=constant_velocity(prefix)
    if single and np.asarray(future).ndim==3:future=future[0]
    return future,raw,inputs
