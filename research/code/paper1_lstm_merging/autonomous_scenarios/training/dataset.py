"""Portable dataset catalog and TRAIN-only derivation for the published experiment."""
import argparse,json,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .data import *
from .scaling import *
from .support import fit_training_support,query_observed_prefix

def project_root():return Path(__file__).resolve().parents[2]
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def source_view(project):
    p=Path(project);c=p/'configs'
    if sha(c/'experiment.json')!=PROTOCOL_SHA:raise ValueError('Experiment configuration changed')
    entries=json.loads((c/'events.json').read_text());roles=read_csv(c/'fold_assignments.csv');plan=read_csv(c/'scenario_plan.csv')
    with np.load(p/'data/processed/merging_scenarios.npz',allow_pickle=False) as d:x,phase,ids=d['trajectory'],d['phase'],d['event_id']
    if x.shape!=(328,80,4) or len(entries)!=328 or not np.isfinite(x).all():raise ValueError('Cohort shape/count/finite mismatch')
    for e in entries:
        i=e['dataset_index'];t=np.asarray(e['global_times_ms']);f=np.asarray(e['frame_ids'])
        if ids[i]!=e['event_id'] or hashlib.sha256(x[i].astype('<f8').tobytes()).hexdigest()!=e['trajectory_sha256']:raise ValueError('Cohort event differs')
        if not np.all(np.diff(t)==100) or not np.all(np.diff(f)==1) or not np.all(t-100*f==e['recording_epoch_ms']):raise ValueError('Continuity differs')
    if not np.all(phase==[0]*35+[1]*5+[2]+[3]*39):raise ValueError('Temporal annotations differ')
    recorded={r['event_id']:r for r in map(json.loads,(p/'data/processed/events.jsonl').read_text().splitlines()) if r['retained']}
    if len(recorded)!=328:raise ValueError('Extracted event count differs')
    for e in entries:
        r=recorded[e['event_id']]
        for key in ('track_id','recording_epoch_ms','dataset_index','source_partition','source_partition_sha256','source_row_numbers','frame_ids','global_times_ms','trajectory_sha256'):
            if r[key]!=e[key]:raise ValueError('Extracted provenance differs: '+key)
    lookup={e['event_id']:e for e in entries}
    for r in roles:
        e=lookup[r['event_id']]
        for key in ('track_id','trajectory_sha256'):
            if r[key]!=e[key]:raise ValueError('Role identity differs')
        for key in ('dataset_index','recording_epoch_ms'):
            if int(r[key])!=e[key]:raise ValueError('Role index differs')
    overlap=check_disjoint(entries,roles)
    for fold,counts in zip((1,2,3),((169,43,103,13),(174,44,97,13),(159,41,115,13))):
        if tuple(overlap[str(fold)]['counts'][r] for r in ('TRAIN','VALIDATION','OUTER','EMBARGO'))!=counts:raise ValueError('Role counts differ')
    if len(plan)!=200 or len({r['record_id'] for r in plan})!=200 or len({r['source_event_id'] for r in plan})!=50:raise ValueError('Scenario accounting differs')
    return dict(x=x,phase=phase,ids=ids,entries=entries,roles=roles,plan=plan,overlap=overlap)

def prepare(project,context=True):
    project=Path(project);v=source_view(project);out=project/'data/prepared';ensure_new_output(out);out.mkdir(parents=True)
    expected=json.loads((project/'configs/training_statistics.json').read_text());lookup={e['event_id']:e for e in v['entries']}
    for fold in (1,2,3):
        root=out/f'fold{fold}';root.mkdir();idx,rows=fold_indices(v['roles'],fold,'TRAIN');ids=[r['event_id'] for r in rows];train=v['x'][idx]
        s=fit_fold_scalers(train,ids)
        for key in ('input','goal','increments','offset'):
            for field in ('mean','std','count_per_feature','feature_order','ddof'):
                if s[key][field]!=expected[str(fold)]['scalers'][key][field]:raise ValueError('Training statistics differ')
        s.update(fold=fold,protocol_sha256=PROTOCOL_SHA);write_json(root/'scalers.json',s)
        support=fit_training_support(train,ids)
        b={'fold':fold,'training_ids':ids,'lateral_residual_template_m':fit_lateral_template(train).tolist(),'crossing_proxy_x_m':float(np.median((train[:,39,0]+train[:,40,0])/2)),'crossing_proxy_direction':int(np.sign(np.median(train[:,40,0]-train[:,39,0]))),'outer_fitted':False}
        for k,value in expected[str(fold)]['baseline'].items():
            if b[k]!=value:raise ValueError('Baseline support differs')
        write_json(root/'baseline_support.json',b)
        for role in ('TRAIN','VALIDATION','OUTER'):
            i,rs=fold_indices(v['roles'],fold,role);rd=root/role;rd.mkdir();x=v['x'][i];h=x[:,:30].copy();t=derive_targets(x)
            z=normalize_inputs(h,s);g=normalize_goals(t['factual_goal'],s);inc=normalize_increments(t['future_increments'],s)
            np.testing.assert_allclose(integrate_normalized_increments(inc,t['p29'],s),t['future_absolute'],rtol=1e-12,atol=1e-10)
            np.savez_compressed(rd/'prefix.npz',event_id=v['ids'][i],dataset_index=i,absolute_observed_features=h,physical_prefix=observed_prefix(h),normalized_prefix=z,prefix_timestamps_ms=np.array([lookup[r['event_id']]['global_times_ms'][:30] for r in rs]),prefix_frame_ids=np.array([lookup[r['event_id']]['frame_ids'][:30] for r in rs]),p29=t['p29'])
            np.savez_compressed(rd/'targets.npz',event_id=v['ids'][i],factual_goal=t['factual_goal'],normalized_goal=g,absolute_future=t['future_absolute'],future_offsets=t['future_offsets'],future_increments=t['future_increments'],normalized_increments=inc,scaled_offsets=t['future_offsets']/np.array(s['offset']['std']),future_timestamps_ms=np.array([lookup[r['event_id']]['global_times_ms'][30:] for r in rs]),future_frame_ids=np.array([lookup[r['event_id']]['frame_ids'][30:] for r in rs]),future_phases=v['phase'][i,30:])
        for row in v['plan']:
            if int(row['fold'])!=fold:continue
            q=query_observed_prefix(v['x'][int(row['dataset_index']),:30],support);slot=[.2,.4,.6,.8].index(float(row['goal_quantile']))
            if not q['eligible'] or q['neighbor_ids']!=json.loads(row['neighbor_ids']) or q['goal_values'][slot]!=float(row['goal_m_s']):raise ValueError('Scenario support or selection differs')
    if context:
        from autonomous_scenarios.preprocessing.traffic_context import create_context_sidecar
        v['source_manifest']=json.loads((project/'data/raw/source_manifest.json').read_text());create_context_sidecar(project,v,out/'context')
    inventory={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    write_json(out/'manifest.json',{'configuration_sha256':PROTOCOL_SHA,'config_files':{p.name:sha(p) for p in sorted((project/'configs').iterdir()) if p.is_file()},'files':inventory,'overlap':v['overlap'],'context_prepared':context})
    return out

class Catalog:
    def __init__(self,project=None):
        self.project=Path(project or project_root());self.run=self.evidence=self.project/'data/prepared'
        self.manifest=json.loads((self.run/'manifest.json').read_text())
        if self.manifest['configuration_sha256']!=PROTOCOL_SHA:raise ValueError('Dataset configuration differs')
        for n,h in self.manifest['config_files'].items():
            if sha(self.project/'configs'/n)!=h:raise ValueError('Dataset membership/control configuration differs')
        for n,h in self.manifest['files'].items():
            if sha(self.run/n)!=h:raise ValueError('Prepared artifact differs: '+n)
    def read(self,name):
        if name not in self.manifest['files'] or sha(self.run/name)!=self.manifest['files'][name]:raise ValueError('Unverified artifact')
        return self.run/name
    def scalers(self,fold):
        if fold not in (1,2,3):raise ValueError('Unknown fold')
        s=json.loads(self.read(f'fold{fold}/scalers.json').read_text());validate_scalers(s)
        if s['fold']!=fold or s['protocol_sha256']!=PROTOCOL_SHA:raise ValueError('Scaler provenance differs')
        return s
    def baseline_support(self,fold):return json.loads(self.read(f'fold{fold}/baseline_support.json').read_text())
    def observed(self,fold,role):
        if role not in ('TRAIN','VALIDATION','OUTER'):raise PermissionError('Unsupported data role')
        with np.load(self.read(f'fold{fold}/{role}/prefix.npz'),allow_pickle=False) as d:out={k:d[k] for k in d.files}
        if out['normalized_prefix'].shape[1:]!=(30,4):raise ValueError('Invalid observed prefix')
        return out
    def batch(self,fold,role,conditioned=False,finalization=None):
        if role=='OUTER':
            from .artifacts import verify_models
            verify_models(self,finalization)
        if role not in ('TRAIN','VALIDATION','OUTER'):raise PermissionError('Unsupported role')
        h=self.observed(fold,role)
        with np.load(self.read(f'fold{fold}/{role}/targets.npz'),allow_pickle=False) as d:t={k:d[k] for k in d.files}
        if not np.array_equal(h['event_id'],t['event_id']):raise ValueError('Input-target identity differs')
        inputs=condition_observed_inputs(h['normalized_prefix'],t['normalized_goal']) if conditioned else h['normalized_prefix'].copy()
        return SimpleNamespace(fold=fold,role=role,event_ids=tuple(h['event_id']),inputs=inputs,normalized_prefix=h['normalized_prefix'],normalized_goals=t['normalized_goal'],normalized_increments=t['normalized_increments'],absolute_future=t['absolute_future'],scaled_offsets=t['scaled_offsets'],raw_prefix=h['absolute_observed_features'],p29=h['p29'],factual_goals=t['factual_goal'])
    def outer(self,fold,conditioned,finalization):
        return self.batch(fold,"OUTER",conditioned,finalization)
    def training(self,fold,role,conditioned):
        if role not in ('TRAIN','VALIDATION'):raise PermissionError('Fitting cannot open OUTER/EMBARGO')
        return self.batch(fold,role,conditioned)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=project_root());p.add_argument('--without-context',action='store_true');a=p.parse_args();print(prepare(a.project,not a.without_context))
if __name__=='__main__':main()
