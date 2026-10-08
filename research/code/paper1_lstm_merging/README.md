# Goal-controlled highway-merging trajectories

This repository implements an LSTM model that maps **30 observed frames plus an explicit speed goal to 50 future position frames**, at 10 Hz. The primary experiment constructs 200 controlled trajectory variants from 50 empirical histories and four goals per history. Seeds 43 and 44 repeat the same experiment as sensitivity analyses; seed 42 is primary. A fixed input, goal, and model produce one deterministic output.

The results support limited goal-controlled transformation of empirical merging trajectories. The contribution is controllable ego-trajectory variation under a narrowly defined observational cohort, with explicit evaluation against simple goal-aware constructions. It is not evidence of universal neural-model superiority or fully validated dynamic realism.

## Data and cohort

The source is the [NGSIM trajectory dataset](https://data.transportation.gov/resource/8ect-6jqj), restricted to US-101. The recorded snapshot contains 4,802,933 rows; collapsing 704,000 exact full-row duplicate copies leaves 4,098,933 unique observations and 6,101 validated recording-specific tracks. The recording-aware identity is `(source_dataset_id, location, global_time - 100*frame_id, vehicle_id)`. Repeated numeric vehicle IDs across recordings are not treated as globally unique road users.

The operational cohort consists of observed on-ramp-origin **7â†’6â†’5** maneuvers. From 434 candidates, 106 exclusions leave 328 distinct continuous 80-frame trajectories. Direct 7â†’5 and 8â†’5 transitions are outside this operational cohort definition, not physically impossible. Each window contains 40 frames before the first lane-5 observation, the anchor frame, and 39 subsequent frames. Feet are converted to metres by 0.3048. All retained trajectories are continuous at 10 Hz with no cross-site or cross-recording assembly.

Thirteen boundary-embargo events are reserved; 315 events enter three recording-blocked outer folds:

| Fold | Held-out recording origin (ms) | Train | Validation | Outer evaluation | Embargo |
|---|---:|---:|---:|---:|---:|
| 1 | 1118846978900 | 169 | 43 | 103 | 13 |
| 2 | 1118847842000 | 174 | 44 | 97 | 13 |
| 3 | 1118848757000 | 159 | 41 | 115 | 13 |

Exact memberships and source-row provenance are in `configs/events.json` and `configs/fold_assignments.csv`. No event, recording-specific track, source row, or exact trajectory fingerprint crosses roles within a fold. All three recordings and this cohort were examined during method development; the outer results are recording-blocked evaluation, **not a historically untouched confirmatory test**. They do not establish unseen-road, unseen-site, or unseen-day generalization.

## Representation and model

Observed frames 0â€“29 contain, in order: local X, local Y relative to Y29, reported source scalar speed, and reported source acceleration. The explicit scalar control is the desired final-second mean longitudinal speed in m/s. Its factual value is `(Y79-Y69)/1.0 s`, derived from positions; it is not the reported scalar-speed channel or instantaneous terminal speed.

The scalar goal is standardized using the current fold's training events, repeated over the 30 observed timesteps, and appended as channel five. The architecture is:

```text
Input(30,5) â†’ LSTM(128, sequences) â†’ LSTM(128, final state)
            â†’ Dense(100, linear) â†’ Reshape(50,2)
```

There are 213,092 trainable parameters. The unconditioned ablation removes the goal channel and has 212,580 parameters. Both retain the same target, loss, training budget, and data roles. No phase or surrounding-vehicle information enters either model.

Outputs are standardized X/Y displacement increments. Fold-specific training-only inverse scaling and cumulative integration from P29 yield physical future positions. Speed, acceleration, and jerk are derived from these positions for evaluation. There is no smoothing, clipping, snapping, or trajectory repair.

The loss is **position term + increment term**, with fixed weights 1 and 1. The position term is the mean squared cumulative physical increment error divided by the training future-offset standard deviation; the increment term is mean squared standardized increment error. The stored offset mean is not subtracted. Training uses Adam, learning rate 0.001, batch size 16, 150 epochs, and fresh seeds 42/43/44 for every fold and model kind. Epoch 150 is preselected; validation does not choose another epoch. Training-only scales are separate for observed input, goal, increments, and position offsets.

## Baselines and evaluation

* **Unconditioned LSTM:** the essential conditioning ablation.
* **Constant velocity:** X/Y OLS motion over observed frames 19â€“29, extrapolated for 0.1â€“5.0 seconds.
* **Goal-aware kinematic:** longitudinal acceleration `(goal-vY_OLS)/4.5`, with a prefix-anchored training-mean lateral residual template. This analytically matches the requested final-second mean speed.
* **Conditional ridge:** 120 time-major normalized prefix values plus normalized goal; targets are future offsets divided by training offset standard deviation. The unpenalized intercept and objective `mean over NÃ—100 squared residuals + alpha*sum(coefficientsÂ²)` are explicit. Alphas 0.01/0.1/1/10 are selected by inner-validation mean 5-second ADE; exact ties choose the larger alpha.

All 18 neural fits, three ridge fits, and six baseline-support bindings must be complete and hash-verified before the evaluation loader opens outer targets. Factual evaluation supplies the held-out event's future-derived goal to applicable models: **oracle-goal conditional completion**, not ordinary online forecasting. ADE, FDE, horizon errors, axis errors, stage errors, and goal tracking are reported across every recording and seed. Predictions are not ensembled and no seed is selected by outer results.

Mean factual ADE across event/seed records is 2.0202 m for the conditioned LSTM, 3.1098 m for the unconditioned LSTM, 1.8091 m for ridge, 1.7771 m for goal-aware kinematics, and 3.2113 m for constant velocity. Conditioning helps the neural model, but the simple goal-aware baselines remain strong. See `results/factual_metrics.csv`, recording/seed tables, and paired comparisons for the complete precision and scope.

## Controlled trajectory construction

`configs/scenario_plan.csv` defines 50 fixed prefixes (17/16/17 across recordings), each with four external goals: the 0.2/0.4/0.6/0.8 quantiles of a comparable **training-only** 20-neighbor goal distribution. Matching uses five observed-prefix descriptors, training-only standardization, deterministic event-ID tie breaking, training leave-one-out calibration, and explicit support requirements. Neighborhood sizes 5/10/20 retain their support diagnostics. Goals do not use the selected event's own future.

The 200 primary records deliberately share prefixes. Seeds 43/44 produce another 200 records each; these are replicated trained models, not stochastic scenario draws. All 600 conditioned outputs are unique within their respective 200-record seed sets, and all attempts complete. Primary seed 42 has 149/150 adjacent-goal orderings and 299/300 pairwise orderings in the requested direction, with one inversion; the other seeds have no inversions. The unconditioned and constant-velocity controls return the same trajectory under all four fictitious goal labels.

Alternative external goals have **no matched counterfactual ground truth**. Their analysis reports goal response, within-prefix differences, between-prefix differences, exact duplicates, continuous shape/profile distances, local-training-reference comparisons, and physical/context diagnostics. It does not assign counterfactual ADE/FDE or an arbitrary binary novelty label.

## Physical and context limitations

Raw forward finite differences at 0.1 s produce seam, displacement, longitudinal/planar speed, acceleration, jerk, lateral-motion, progress, and crossing-proxy descriptors. Undefined one-frame derivatives remain null. There is no overall physical-validity percentage. The data-extraction 10 m step guard detects gross assembly errors; it is not a comfort criterion. The empirical training-derived lateral crossing proxy is not surveyed lane geometry.

The controlled outputs avoid backward longitudinal intervals, but acceleration and jerk remain imperfect. In factual evaluation the conditioned model's median per-event longitudinal acceleration RMS is approximately 4.763 m/sÂ² versus 1.690 m/sÂ² for observed references; planar jerk RMS is approximately 79.14 versus 19.53 m/sÂ³. Goal response alone therefore does not establish realistic dynamics.

Surrounding leader/follower tracks are selected from same-recording source observations in target lane 5 at the observed cutoff. Their recorded futures are replayed unchanged for evaluation only, using front-center coordinates and available dimensions. Missing or ambiguous context remains explicit; 49 of the 50 selected prefixes have both full leader and follower replay. Signed longitudinal clearance is a compatibility diagnostic, not a collision/safety certificate. This system does not learn reactive traffic, yielding, negotiation, or gap acceptance.

Four event-aligned temporal annotations remain: approach (35 frames), alignment (5), merge (1), stabilization (39). Future-stage counts are 5/5/1/39. They are reporting segments, not discovered behavioral states or model controls.

## Reproducibility

The verified environment is Windows 11 x64, Python 3.13.7, TensorFlow 2.21.0, Keras 3.15.1, and NumPy 2.4.3. CPU execution uses deterministic operations, disabled oneDNN, one intra-op thread, one inter-op thread, and per-run Python/TensorFlow/NumPy seeds. CUDA is not required. Exact numerical reproduction is established in this environment; different backends or versions may differ.

From this project directory, create/use an environment and install `requirements.txt`. Then run:

```powershell
python -m pip install -r requirements.txt
.\scripts\reproduce_experiment.ps1 -Python python -Stage test
.\scripts\reproduce_experiment.ps1 -Python python -Stage prepare
.\scripts\reproduce_experiment.ps1 -Python python -DryRun
.\scripts\reproduce_experiment.ps1 -Python python -Stage train
.\scripts\reproduce_experiment.ps1 -Python python -Stage evaluate
.\scripts\reproduce_experiment.ps1 -Python python -Stage generate
.\scripts\reproduce_experiment.ps1 -Python python -Stage results
.\scripts\reproduce_experiment.ps1 -Python python -Stage verify
```

`-Python` also accepts a full executable path. `-Stage all` executes the data-to-results workflow for a new local run. Source acquisition retains complete rows and verifies hashes; if the public source changes, cohort/configuration checks fail rather than silently substituting a different experiment. See `reproducibility_manifest.json` for the source snapshot identity. Network access is needed only for downloading source data and installing dependencies.

Training runs serially. Repeating `-Stage train` verifies and skips completed fits, retains interrupted artifacts in `runs/models/incomplete`, and restarts only incomplete fits from fresh initialization. Keep AC power connected and prevent sleep manually. Training never selects an epoch using evaluation results. Prepared datasets and evaluation/generation outputs refuse overwrite; use the Python modules' explicit output arguments for a separate run. The test suite uses analytic fixtures and does not train the experiment.

Platform-neutral Python entry points mirror the script:

```text
python -B -m autonomous_scenarios.training.dataset
python -B -m autonomous_scenarios.training.train_models
python -B -m autonomous_scenarios.evaluation.evaluate_models
python -B -m autonomous_scenarios.generation.generate_scenarios
python -B -m autonomous_scenarios.evaluation.export_results
```

Raw data go in `data/raw`, extracted windows in `data/processed`, and fold-specific views/context in `data/prepared`. Models, detailed predictions, attempt records, logs, and analysis outputs go in `runs/`. These directories are ignored. `results/` contains compact published tables, while `runs/results/` contains regenerated tables. Numerical equality checks cover all nine data views, all scaler/template values, 2,835 factual predictions, 1,800 controlled/comparator records, and their complete descriptive summaries without retraining.

Repository organization and provenance hashes differ from earlier internal storage. Scientific/numerical behavior difference: **NONE**. The public manifest identifies the current configuration, implementation, environment, and result hashes. The dataset exposure and scientific limitations stated above remain part of the interpretation.

A fresh code-only checkout supports `-Stage test`, `-DryRun`, and `-Stage verify` before data download. Verification distinguishes public file/hash integrity from local model completion; it explicitly reports unavailable datasets/models and never treats their absence as completed training.
