"""Export compact result tables without recomputing predictions or changing metrics."""
import argparse,csv,json,shutil
from pathlib import Path
from autonomous_scenarios.training.dataset import project_root

def export(factual,controlled,output):
    factual,controlled,output=map(Path,(factual,controlled,output))
    if output.exists():raise FileExistsError('Use a new summary directory')
    output.mkdir(parents=True)
    def write(name,rows):
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (output/name).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    f=json.loads((factual/'summary.json').read_text());rows=[];folds=[];stability=[];physical=[];paired=[]
    for method,item in f['methods'].items():
        def row(g):return {'method':method,'prediction_records':g['attempts'],'unique_events':g['unique_events'],**{k:g['accuracy'][k]['mean'] for k in ['ADE_5s_m','FDE_m','lateral_MAE_m','lateral_RMSE_m','longitudinal_MAE_m','longitudinal_RMSE_m',*[f'endpoint_{i}s_m' for i in range(1,6)]]},'goal_MAE_m_s':g['goal_tracking']['MAE_m_s'],'goal_RMSE_m_s':g['goal_tracking']['RMSE_m_s'],'backward_motion_records':g['backward_motion_records']}
        rows.append(row(item['pooled_replicated_rows']))
        for fold,v in item['folds'].items():
            folds.append(dict(fold=fold,**row(v['combined_replicated_rows'])))
            for seed,g in v['seeds'].items():stability.append(dict(fold=fold,seed=seed,**row(g)))
    for comparator,byfold in f['paired_comparisons'].items():
        for fold,v in byfold.items():
            for seed,metrics in v['per_seed'].items():
                for metric in ('ADE_5s_m','FDE_m'):
                    m=metrics[metric];d=m['difference_conditioned_minus_comparator'];paired.append({'comparator':comparator,'fold':fold,'seed':seed,'metric':metric,'n':d['n'],'mean_difference':d['mean'],'median_difference':d['median'],'conditioned_win_fraction':m['conditioned_win_fraction'],'exact_tie_fraction':m['exact_tie_fraction']})
    write('factual_metrics.csv',rows);write('factual_by_recording.csv',folds);write('factual_seed_sensitivity.csv',stability);write('conditioning_comparisons.csv',paired)
    for name in ('control_responsiveness.csv','prefix_controllability_primary.csv','seed_sensitivity.csv','physical_by_goal_rank.csv','context_diagnostics.csv'):shutil.copy2(controlled/'analysis/tables'/name,output/name)
    s=json.loads((controlled/'analysis/tables/summary.json').read_text());account=[]
    for k,v in s.items():
        if k=='interpretation':continue
        method,seed=k.rsplit('_seed',1);account.append({'method':method,'seed':seed,'attempts':v['attempts'],'complete_prefixes':v['complete_prefixes'],'finite_outputs':v['duplicates']['finite_outputs'],'unique_outputs':v['duplicates']['unique_outputs'],'duplicates':v['duplicates']['duplicate_records_beyond_first'],'backward_records':v['backward_records'],'strict_monotonic_prefixes':v['strict_monotonic_prefixes']})
    write('scenario_accounting.csv',account)
    for method,p in [(m,i['pooled_replicated_rows']['physical']) for m,i in f['methods'].items()]+[('observed_reference',f['reference']['0']['physical'])]:
        for metric in ('maximum_adjacent_displacement_m','seam_displacement_norm_m','seam_acceleration_norm_m_s2','longitudinal_acceleration_m_s2__RMS','jerk_magnitude_m_s3__RMS','lateral_total_variation_m'):physical.append({'method':method,'metric':metric,**p[metric]})
    write('factual_physical_diagnostics.csv',physical)
def main():
    p=argparse.ArgumentParser(description=__doc__);base=project_root();p.add_argument('--factual',type=Path,default=base/'runs/evaluation');p.add_argument('--controlled',type=Path,default=base/'runs/scenarios');p.add_argument('--output',type=Path,default=base/'runs/results');a=p.parse_args();export(a.factual,a.controlled,a.output)
if __name__=='__main__':main()
