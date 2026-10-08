import numpy as np
from .trajectory_model import CONFIG,tensorflow
class TrainingError(RuntimeError):pass
class IntegrityError(RuntimeError):pass

def epoch_history(history,epoch,logs):
    required=('loss','val_loss','position_term','increment_term','val_position_term','val_increment_term')
    values={k:float(logs[k]) for k in required}
    if not np.isfinite(list(values.values())).all():raise TrainingError('Nonfinite epoch history; no completed checkpoint')
    if epoch!=len(history['epoch'])+1:raise IntegrityError('Epoch sequence mismatch')
    history['epoch'].append(epoch)
    for k,v in values.items():history.setdefault(k,[]).append(v)

def with_logging_metrics(model,scalers):
    tf=tensorflow();inc=tf.constant(scalers['increments']['std'],tf.float64);offset=tf.constant(scalers['offset']['std'],tf.float64)
    def position_term(y_true,y_pred):
        e=tf.cast(y_pred,tf.float64)-tf.cast(y_true,tf.float64)
        return tf.reduce_mean(tf.square(tf.cumsum(e*inc,axis=1)/offset),axis=(1,2))
    def increment_term(y_true,y_pred):return tf.reduce_mean(tf.square(tf.cast(y_pred,tf.float64)-tf.cast(y_true,tf.float64)),axis=(1,2))
    model.compile(optimizer=model.optimizer,loss=model.loss,metrics=[tf.keras.metrics.MeanMetricWrapper(position_term,name='position_term',dtype='float64'),
                  tf.keras.metrics.MeanMetricWrapper(increment_term,name='increment_term',dtype='float64')])
    return model

def fitting_dataset(batch,seed,training):
    if batch.role!=('TRAIN' if training else 'VALIDATION'):raise PermissionError('Only fitting roles enter datasets')
    tf=tensorflow();ds=tf.data.Dataset.from_tensor_slices((batch.inputs,batch.normalized_increments))
    if training:ds=ds.shuffle(len(batch.event_ids),seed=seed,reshuffle_each_iteration=True)
    ds=ds.batch(CONFIG.batch_size,drop_remainder=False)
    options=tf.data.Options();options.deterministic=True;options.threading.private_threadpool_size=1;options.threading.max_intra_op_parallelism=1
    return ds.with_options(options).prefetch(1)