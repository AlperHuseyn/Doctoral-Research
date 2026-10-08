"""One canonical position-only future path; no source-future/context lookup."""
from dataclasses import dataclass
import numpy as np
from autonomous_scenarios.training.data import PROTOCOL_SHA,array_hash
from autonomous_scenarios.training.scaling import (validate_scalers,normalize_inputs,normalize_goals,
    condition_observed_inputs,integrate_normalized_increments)
from autonomous_scenarios.training.baselines import prefix_batch
from autonomous_scenarios.training.trajectory_model import canonical_hash,architecture_spec,tensorflow

class InferenceFailure(ValueError):
    """Caller can persist returned arrays and failure metadata without replacement."""
    def __init__(self,message,raw_prediction,metadata):
        super().__init__(message);self.raw_prediction=raw_prediction;self.metadata=metadata

@dataclass(frozen=True)
class PrefixEvent:
    event_id:str
    recording:int
    fold:int
    observed:np.ndarray
    def __post_init__(self):
        x=np.array(self.observed,dtype=np.float64,copy=True)
        if x.shape!=(30,4) or not np.isfinite(x).all() or self.fold not in (1,2,3):raise ValueError('Only valid30x4 observed event input accepted')
        x.setflags(write=False);object.__setattr__(self,'observed',x)

@dataclass(frozen=True)
class ModelHandle:
    network:object
    fold:int
    seed:int
    conditioned:bool
    checkpoint_sha256:str
    status:str

def model_inputs(prefix,goal,scalers,conditioned=True):
    validate_scalers(scalers);h,single=prefix_batch(prefix)
    for key in ('input','goal','increments','offset'):
        if 'statistics_sha256' in scalers[key]:
            c=dict(scalers[key]);digest=c.pop('statistics_sha256')
            if canonical_hash(c)!=digest:raise ValueError('Inference scaler component changed')
    normalized=normalize_inputs(h,scalers)
    if conditioned:
        c=np.asarray(goal,dtype=np.float64).reshape(-1)
        if c.shape!=(len(h),) or not np.isfinite(c).all():raise ValueError('Explicit finite scalar condition required')
        normalized=condition_observed_inputs(normalized,normalize_goals(c,scalers))
    return normalized,single

def physical_future(normalized_increments,p29,scalers):
    validate_scalers(scalers);z=np.asarray(normalized_increments,dtype=np.float64);p=np.asarray(p29,dtype=np.float64)
    single=z.ndim==2
    if single:z=z[None,:,:];p=p[None,:]
    if not np.isfinite(z).all() or not np.isfinite(p).all():raise ValueError('Nonfinite output retained as failure; cannot integrate')
    out=integrate_normalized_increments(z,p,scalers)
    return out[0] if single else out

def generate(event,requested_goal,model,scalers):
    """Return future and traceable receipt; callers must preserve all failed attempts."""
    if model.fold!=event.fold or scalers['fold']!=event.fold or scalers['protocol_sha256']!=PROTOCOL_SHA:raise ValueError('Cross-fold/protocol inference prohibited')
    x,_=model_inputs(event.observed,np.array([requested_goal]),scalers,model.conditioned)
    failure_meta={'event_id':event.event_id,'fold':event.fold,'seed':model.seed,'requested_goal_m_s':float(requested_goal),
                  'checkpoint_sha256':model.checkpoint_sha256,'protocol_sha256':PROTOCOL_SHA,'status':'FAILED_NO_REPLACEMENT'}
    pred=None
    try:
        pred=model.network(x,training=False);z=np.asarray(pred,dtype=np.float64)
        if z.shape!=(1,50,2):raise ValueError('Invalid normalized increment output shape')
        future=physical_future(z,event.observed[29,:2][None,:],scalers)[0]
    except Exception as exc:
        raise InferenceFailure(str(exc),None if pred is None else np.asarray(pred),failure_meta) from exc
    return future,{'event_id':event.event_id,'recording':event.recording,'fold':event.fold,'seed':model.seed,
                   'goal_requested_m_s':float(requested_goal),'goal_semantics':'externally_specified_control',
                   'conditioned':model.conditioned,'checkpoint_sha256':model.checkpoint_sha256,'model_status':model.status,
                   'protocol_sha256':PROTOCOL_SHA,'prefix_sha256':array_hash(event.observed),'input_sha256':array_hash(x),
                   'scaler_payload_sha256':canonical_hash(scalers),
                   'normalized_increment_sha256':array_hash(z),'future_sha256':array_hash(future),
                   'reference_future_looked_up':False,'phase_input':False,'context_input':False,'postprocessing':'none'}

