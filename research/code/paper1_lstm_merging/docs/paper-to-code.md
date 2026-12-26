# From the article to the implementation

[Paper](../../../../papers/paper1_lstm_merging/) · [Study](../README.md) · [Run instructions](reproducibility.md)

Table numbers follow the accepted manuscript. All paths resolve within this study unless otherwise indicated.

| Paper | Question | Implementation | Evidence |
|---|---|---|---|
| Section 3.1 · Table 2 | Which events qualify? | [Acquisition](../autonomous_scenarios/preprocessing/download_us101.py), [extraction](../autonomous_scenarios/preprocessing/us101.py), [independent validation](../autonomous_scenarios/preprocessing/validate_dataset.py) | [Retained windows](../configs/events.json) and local `data/processed/validation_report.json` for exclusions |
| Section 3.1 · Table 3 | Which recording is held out? | [Data roles](../autonomous_scenarios/training/data.py), [prepare](../autonomous_scenarios/training/dataset.py) | [Fold memberships](../configs/fold_assignments.csv) |
| Section 3.2 · Table 4 | What is fitted? | [build_model and make_loss](../autonomous_scenarios/training/trajectory_model.py), [scaling](../autonomous_scenarios/training/scaling.py), [fit_one](../autonomous_scenarios/training/train_models.py) | [Experiment](../configs/experiment.json), [training statistics](../configs/training_statistics.json) |
| Section 3.3 · Table 5, lines 1–6 | Where do the four requests come from? | [query_observed_prefix](../autonomous_scenarios/training/support.py) and [load_plan](../autonomous_scenarios/generation/plan.py) | [Requests and training neighbor IDs](../configs/scenario_plan.csv) |
| Section 3.3 · Table 5, lines 7–18 | How are positions generated? | [generate](../autonomous_scenarios/generation/inference.py), [prediction](../autonomous_scenarios/generation/predict.py), [batch generation](../autonomous_scenarios/generation/generate_scenarios.py) | [Scenario counts](../results/scenario_accounting.csv) |
| Section 4.1 · Table 6 | What is the factual displacement error? | [Baselines](../autonomous_scenarios/training/baselines.py), [evaluation](../autonomous_scenarios/evaluation/evaluate_models.py), [metrics](../autonomous_scenarios/evaluation/factual_metrics.py) | [Factual summary](../results/factual_metrics.csv) |
| Section 4.1 · Table 7 | How large are longitudinal derivative errors? | [Derivative convention](../autonomous_scenarios/evaluation/trajectory_metrics.py), [post hoc calculation](../companion/tables.py) | [Derivative MAE and RMSE](../companion/tables/table-7.csv) |
| Section 4.2 | Does motion follow the request? | [Control metrics](../autonomous_scenarios/evaluation/control_metrics.py) | [Ordered pairs](../results/control_responsiveness.csv), [prefix distances](../results/prefix_controllability_primary.csv) |
| Section 4.2 | What happens around other vehicles? | [Neighbor selection](../autonomous_scenarios/preprocessing/traffic_context.py), [evaluate_context](../autonomous_scenarios/evaluation/context_metrics.py) | [Clearance counts](../results/context_diagnostics.csv) |
| Section 4.2 · Table 8 | How are the 1,000 references selected? | [local_reference_ids](../autonomous_scenarios/evaluation/control_metrics.py), [analysis](../autonomous_scenarios/evaluation/analyze_scenarios.py), [quartiles](../companion/tables.py) | [Primary distributions](../companion/tables/table-8.csv) |

Table 1 reviews prior work. Figure 1 illustrates the road layout. Neither depends on model training. The [companion plots](results.md) are generated from the research outputs independently of journal typesetting.

### What can I check from the public files?

The [notebook](../examples/explore_results.ipynb) reads the compact tables and scenario plan. [charts.py](../companion/charts.py) regenerates summary graphics. To recompute Tables 7 and 8 or regenerate the trajectory example, follow [the local run instructions](reproducibility.md#rebuild-the-companion-materials). Event-level arrays are intentionally excluded.
