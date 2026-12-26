# Reading the results

[Study overview](../README.md) · [Code and table index](paper-to-code.md) · [Run the notebook](../examples/explore_results.ipynb)

## One history, four futures

![Spatial paths and raw speeds for the same approach under four requested speeds](../../../../docs/assets/paper1/trajectory.png)

We sort [50 primary histories](../results/prefix_controllability_primary.csv) by their median pairwise separation, breaking ties by event ID, and take the upper middle example (26th). Its separation is 2.319 m. The cohort median is 2.276 m. This rule selects an example near the center of the sample without picking the best tracking result.

**Trace the example.** In [the plan](../configs/scenario_plan.csv), find `scenario_165` through `scenario_168`. They share fold 3, vehicle 610, anchor frame 3177 and seed 42 for the primary run. The prediction cutoff is frame 3166. The first 30 observations are identical. The graph plots position differences at 0.1 s intervals without smoothing.

[Animated replay](../../../../docs/assets/paper1/replay.gif) · [Plotting and selection code](../companion/example.py)

## Factual completion

![Average and final displacement errors for five methods](../../../../docs/assets/paper1/factual.png)

| Method | Recorded goal | ADE over 5 s (m) | FDE (m) |
|---|---|---:|---:|
| Conditioned LSTM | Yes | 2.020 | 3.534 |
| Unconditioned LSTM | No | 3.110 | 7.642 |
| Constant velocity | No | 3.211 | 7.714 |
| Conditional ridge | Yes | 1.809 | 4.212 |
| Goal-aware kinematics | Yes | 1.777 | 2.974 |

Average displacement error (ADE) averages Euclidean distance over 50 future frames. Final displacement error (FDE) uses frame 79. Each neural method contributes 945 predictions across the same 315 events. Each deterministic baseline contributes 315. The conditioned LSTM improves over its ablation, while kinematics achieves the lowest errors on both measures.

[Full precision](../results/factual_metrics.csv) · [By recording](../results/factual_by_recording.csv) · [By seed and fold](../results/factual_seed_sensitivity.csv) · [Paired comparisons](../results/conditioning_comparisons.csv)

**Derivative errors.** [Table 7](../companion/tables/table-7.csv) compares longitudinal velocity, acceleration and jerk against each event's observed future. Compute successive forward differences with the observed prefix attached. Assign each difference to its ending frame and keep endpoints 30–79. Average event-level mean absolute error (MAE) and root mean square error (RMSE). Pooling squared errors first would give a different RMSE.

## Controlling speed

For each prefix there are three adjacent comparisons and six unordered pairs. Compare the achieved final-second means in the same order as the requested goals.

| Seed | Adjacent pairs in order | All pairs in order | Goal MAE (m/s) |
|---|---:|---:|---:|
| 42 | 149 / 150 | 299 / 300 | 0.407 |
| 43 | 150 / 150 | 300 / 300 | 0.439 |
| 44 | 150 / 150 | 300 / 300 | 0.460 |

Across seeds, the achieved order agrees with 449/450 adjacent and 899/900 all-pair requests. The seed-level mean ± sample standard deviation is **0.435 ± 0.027 m/s** for goal MAE and **0.601 ± 0.062 m/s** for goal RMSE. These summarize three fits per fold. Repeating a seed on the same histories does not add independent traffic events.

The four alternatives within each history give six pairwise distances. For each pair, average the Euclidean separation over the 50 future frames. Take the median over pairs, then the median over the 50 histories. The primary result is **2.28 m**. Ordered speeds alone do not guarantee smooth or safe paths.

[Goal tracking](../results/control_responsiveness.csv) · [Seed summaries](../results/seed_sensitivity.csv) · [Output counts](../results/scenario_accounting.csv)

## Physical behavior

![Quartiles of speed, acceleration, jerk and crossing time for generated and local reference records](../../../../docs/assets/paper1/physical.png)

[Table 8](../companion/tables/table-8.csv) uses **seed 42 only**. For each of the 200 requests, take the five training neighbors whose recorded goals are closest to the request among the 20 matched histories. The resulting 1,000 records may reuse events. The plot shows quartiles of these dependent samples. Crossing time is measured from the start of the 80-frame window against a lateral proxy learned on the training fold.

The [12 seed-by-rank groups](../results/physical_by_goal_rank.csv) answer a different question. Across these groups of 50 outputs, median longitudinal acceleration RMS ranges from 4.51 to 5.23 m/s². Median jerk magnitude RMS ranges from 75.16 to 85.48 m/s³. Compare with the [observed factual references](../results/factual_physical_diagnostics.csv) separately.

## Running out of space

![Negative leader clearance increases from 10.2 to 38.8 percent, while follower clearance violations decline from 12.7 to 2.7 percent](../../../../docs/assets/paper1/clearance.png)

| Goal rank | Negative leader clearance | Negative follower clearance |
|---|---:|---:|
| 1 · Q20 | 15/147 (10.2%) | 19/150 (12.7%) |
| 2 · Q40 | 24/147 (16.3%) | 12/150 (8.0%) |
| 3 · Q60 | 35/147 (23.8%) | 6/150 (4.0%) |
| 4 · Q80 | 57/147 (38.8%) | 4/150 (2.7%) |

The [raw counts](../results/context_diagnostics.csv) pool three seeds. Each rank has 150 outputs but one history lacks usable leader context across all seeds. Count an output once per side if any frame has a negative signed longitudinal gap. Lateral overlap and other drivers' reactions are outside this calculation. A negative gap alone cannot establish a crash.
