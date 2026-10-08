"""Prespecified goal-aware baselines; real fitting is deferred to experiment."""
from dataclasses import dataclass
import numpy as np
from autonomous_scenarios.training.scaling import observed_ols_velocity,ridge_features,normalize_inputs,normalize_goals

FUTURE_SECONDS=np.arange(1,51,dtype=np.float64)*.1
ALPHAS=(.01,.1,1.,10.)
def prefix_batch(prefix):
    h=np.asarray(prefix,dtype=np.float64);single=h.ndim==2
    if single:h=h[None,:,:]
    if h.ndim!=3 or h.shape[1:]!=(30,4) or not np.isfinite(h).all():raise ValueError('Observed30x4 prefixes only')
    return h,single

def constant_velocity(prefix):
    h,single=prefix_batch(prefix);v=observed_ols_velocity(h)
    result=h[:,29,None,:2]+v[:,None,:]*FUTURE_SECONDS[None,:,None]
    return result[0] if single else result

@dataclass(frozen=True)
class GoalAwareKinematic:
    fold:int
    template:tuple
    training_ids:tuple
    support_sha256:str
    @classmethod
    def from_catalog(cls,catalog,fold):
        from autonomous_scenarios.training.data import sha
        b=catalog.baseline_support(fold)
        return cls(fold,tuple(b['lateral_residual_template_m']),tuple(b['training_ids']),sha(catalog.evidence/f'fold{fold}/baseline_support.json'))
    def predict(self,prefix,goal):
        h,single=prefix_batch(prefix);c=np.asarray(goal,dtype=np.float64).reshape(-1)
        template=np.asarray(self.template,dtype=np.float64)
        if c.shape!=(len(h),) or template.shape!=(50,) or not np.isfinite(c).all() or not np.isfinite(template).all():raise ValueError('Invalid prespecified baseline inputs')
        v=observed_ols_velocity(h);p=h[:,29,:2];t=FUTURE_SECONDS
        out=np.empty((len(h),50,2),dtype=np.float64)
        out[:,:,0]=p[:,0,None]+v[:,0,None]*t+template
        a=(c-v[:,1])/4.5
        out[:,:,1]=p[:,1,None]+v[:,1,None]*t+.5*a[:,None]*t*t
        return out[0] if single else out

@dataclass(frozen=True)
class RidgeModel:
    fold:int
    alpha:float
    coefficients:np.ndarray
    intercept:np.ndarray
    training_ids:tuple
    def predict_scaled(self,features):return np.asarray(features,dtype=np.float64)@self.coefficients+self.intercept

def fit_ridge(training,alpha):
    if training.role!='TRAIN':raise PermissionError('Ridge coefficients use TRAIN only')
    if alpha not in ALPHAS:raise ValueError('Prespecified alpha grid only')
    x=ridge_features(training.normalized_prefix,training.normalized_goals)
    y=np.asarray(training.scaled_offsets,dtype=np.float64).reshape(len(x),100,order='C')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite ridge data')
    xm,ym=x.mean(axis=0),y.mean(axis=0);xc,yc=x-xm,y-ym
    u,s,vt=np.linalg.svd(xc,full_matrices=False)
    # Prespecified objective: mean over ALL N*100 residual entries + alpha*sum(beta**2).
    # Consequently the normal-equation penalty is N*100*alpha, not sklearn's default alpha.
    penalty=len(x)*y.shape[1]*alpha
    coef=(vt.T*(s/(s*s+penalty)))@(u.T@yc);intercept=ym-xm@coef
    coef.setflags(write=False);intercept.setflags(write=False)
    return RidgeModel(training.fold,alpha,coef,intercept,training.event_ids)

def ridge_positions(model,normalized_prefix,normalized_goal,p29,scalers):
    if scalers['fold']!=model.fold:raise ValueError('Wrong fold ridge scaler')
    features=ridge_features(normalized_prefix,normalized_goal)
    offsets=model.predict_scaled(features).reshape(len(features),50,2,order='C')*np.asarray(scalers['offset']['std'])
    return np.asarray(p29,dtype=np.float64)[:,None,:]+offsets

def choose_alpha(scores):
    if set(scores)!=set(ALPHAS) or not np.isfinite(list(scores.values())).all():raise ValueError('All four inner scores required')
    return min(ALPHAS,key=lambda alpha:(scores[alpha],-alpha))

def select_ridge(training,validation,scalers):
    if training.role!='TRAIN' or validation.role!='VALIDATION':raise PermissionError('No OUTER/EMBARGO ridge selection')
    if training.fold!=validation.fold or training.fold!=scalers['fold']:raise ValueError('Wrong fold')
    if set(training.event_ids)&set(validation.event_ids):raise ValueError('Training/validation overlap')
    models={a:fit_ridge(training,a) for a in ALPHAS};scores={}
    for a,m in models.items():
        pred=ridge_positions(m,validation.normalized_prefix,validation.normalized_goals,validation.p29,scalers)
        scores[a]=float(np.linalg.norm(pred-validation.absolute_future,axis=2).mean())
    alpha=choose_alpha(scores)
    return models[alpha],{'alpha':alpha,'validation_ADE_m':scores,'role':'VALIDATION','tie_rule':'larger_alpha',
                          'objective':'mean_N_times_100_squared_scaled_offset_error + alpha*sum_coefficients_squared'}
