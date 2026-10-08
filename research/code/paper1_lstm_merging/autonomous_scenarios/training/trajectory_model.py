"""Prespecified experiment LSTM architecture/loss. Building never fits a model."""
from dataclasses import dataclass,asdict
import hashlib,json,os
import numpy as np
from autonomous_scenarios.training.data import PROTOCOL_SHA
from autonomous_scenarios.training.scaling import validate_scalers

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class TrainingConfig:
    protocol_sha256:str=PROTOCOL_SHA
    optimizer:str='Adam'
    learning_rate:float=.001
    batch_size:int=16
    epochs:int=150
    seeds:tuple=(42,43,44)
    folds:tuple=(1,2,3)
    checkpoint:str='final_epoch_150'
    initialization:str='fresh_per_fold_kind_seed'
    early_stopping:bool=False
    warm_start:bool=False
    pretrained:bool=False
    loss_weights:tuple=(1.,1.)
    def __post_init__(self):
        expected=(PROTOCOL_SHA,'Adam',.001,16,150,(42,43,44),(1,2,3),'final_epoch_150','fresh_per_fold_kind_seed',False,False,False,(1.,1.))
        if tuple(asdict(self).values())!=expected:raise ValueError('Prespecified training choices cannot be overridden')
    @property
    def digest(self):return canonical_hash(asdict(self))

CONFIG=TrainingConfig()
def architecture_spec(conditioned):
    if type(conditioned) is not bool:raise ValueError('Explicit conditioned boolean required')
    return {'input_shape':[30,5 if conditioned else 4],'layers':[
        {'type':'LSTM','units':128,'return_sequences':True,'dropout':0.,'recurrent_dropout':0.},
        {'type':'LSTM','units':128,'return_sequences':False,'dropout':0.,'recurrent_dropout':0.},
        {'type':'Dense','units':100,'activation':'linear'}, {'type':'Reshape','shape':[50,2]}],
        'parameters':213092 if conditioned else 212580,'output':'standardized_future_xy_increments',
        'postprocessing':'none','protocol_sha256':PROTOCOL_SHA}

def tensorflow():
    os.environ.setdefault('TF_DETERMINISTIC_OPS','1')
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    return tf

def build_model(conditioned,seed):
    if seed not in CONFIG.seeds:raise ValueError('Unprescribed initialization seed')
    tf=tensorflow();tf.keras.utils.set_random_seed(seed)
    spec=architecture_spec(conditioned)
    model=tf.keras.Sequential([
        tf.keras.layers.Input(shape=tuple(spec['input_shape'])),
        tf.keras.layers.LSTM(128,return_sequences=True,dropout=0.,recurrent_dropout=0.),
        tf.keras.layers.LSTM(128,return_sequences=False,dropout=0.,recurrent_dropout=0.),
        tf.keras.layers.Dense(100,activation='linear'),tf.keras.layers.Reshape((50,2))],
        name='experiment_conditioned' if conditioned else 'experiment_unconditioned')
    count=sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    if count!=spec['parameters'] or model.count_params()!=count:
        raise ValueError(f'Parameter-count discrepancy: {count}, expected {spec["parameters"]}')
    return model

def loss_terms_numpy(target,prediction,scalers):
    validate_scalers(scalers)
    true,pred=np.asarray(target,dtype=np.float64),np.asarray(prediction,dtype=np.float64)
    if true.shape!=pred.shape or true.ndim!=3 or true.shape[1:]!=(50,2) or not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError('Loss requires matching finite normalized increment batches')
    error=pred-true
    physical_error=error*np.asarray(scalers['increments']['std'])
    position=np.mean((np.cumsum(physical_error,axis=1)/np.asarray(scalers['offset']['std']))**2,axis=(1,2))
    increment=np.mean(error**2,axis=(1,2))
    return {'position_per_event':position,'increment_per_event':increment,'total':float(np.mean(position+increment)),
            'scalar_form':'position_term + increment_term; weights1,1'}

def make_loss(scalers):
    """Training scales copied into constants; no data-fitting path exists here."""
    validate_scalers(scalers);tf=tensorflow()
    increment_std=tuple(scalers['increments']['std']);offset_std=tuple(scalers['offset']['std'])
    class IncrementPositionLoss(tf.keras.losses.Loss):
        def __init__(self):super().__init__(name='position_plus_increment',reduction='sum_over_batch_size',dtype='float64')
        def call(self,y_true,y_pred):
            error=tf.cast(y_pred,tf.float64)-tf.cast(y_true,tf.float64)
            position_error=tf.cumsum(error*tf.constant(increment_std,dtype=tf.float64),axis=1)/tf.constant(offset_std,dtype=tf.float64)
            return tf.reduce_mean(tf.square(position_error),axis=(1,2))+tf.reduce_mean(tf.square(error),axis=(1,2))
    return IncrementPositionLoss()

def compile_model(model,scalers):
    """Compile only: no fit, warm-start, checkpoint lookup or optimizer step."""
    tf=tensorflow();model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=CONFIG.learning_rate),loss=make_loss(scalers))
    return model
