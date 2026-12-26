# From US-101 observations to merging events

[Study overview](../README.md) · [Method](methodology.md) · [Reproduction](reproducibility.md)

The U.S. Department of Transportation's [NGSIM dataset](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajectori/8ect-6jqj) covers multiple sites. The [downloader](../autonomous_scenarios/preprocessing/download_us101.py) limits acquisition to US-101. The [manifest](../reproducibility_manifest.json) records the source version, raw partitions, fields and checksums.

## Forming tracks

The source snapshot contains 4,802,933 observations. Removing 704,000 exact duplicate rows leaves 4,098,933 observations across 6,101 recording-specific tracks. Vehicle IDs can recur, so a track key combines dataset ID, location, recording origin (`global_time − 100 × frame_id` in ms) and vehicle ID.

The first observation in lane 5 after lane 6 anchors each maneuver. We require an observed ramp origin and the **7 → 6 → 5** sequence. Direct 7 → 5 and 8 → 5 cases fall outside this cohort definition. Each window spans 40 frames before the anchor, the anchor at index 40 and 39 more frames. At 10 Hz the first and last timestamps are 7.9 s apart.

| Extraction step | Count |
|---|---:|
| Candidate transitions | 434 |
| Ineligible observed lane transition | −58 |
| No observed ramp origin | −16 |
| Prior mainline entry | −10 |
| Insufficient pre-anchor samples | −22 |
| Continuous 80-frame windows | **328** |
| Shared boundary embargo | −13 |
| Distinct outer evaluation events | **315** |

Positions use metres, with X lateral and Y longitudinal. Multiply feet-based measurements by 0.3048. The 10 m adjacent-position guard catches gross assembly errors. Finite differences amplify noise, so acceleration and jerk describe both motion and the measurement process. No trajectory smoothing or repair is applied.

## How the recordings are separated

| Fold | Held-out recording origin (ms) | Train | Validation | Outer | Controlled histories |
|---|---:|---:|---:|---:|---:|
| 1 | 1118846978900 | 169 | 43 | 103 | 17 |
| 2 | 1118847842000 | 174 | 44 | 97 | 16 |
| 3 | 1118848757000 | 159 | 41 | 115 | 17 |

The same 13 events are excluded in every fold. Each of the remaining events appears in the outer set once. Within a fold, roles share no event, recording-specific track, source row or exact trajectory fingerprint. Method development involved all three recordings. These results support comparisons within this cohort. Generalization to a new site or day is untested.

Inspect [events](../configs/events.json), [fold assignments](../configs/fold_assignments.csv) and the [scenario plan](../configs/scenario_plan.csv). The 50 controlled histories are a selected subset of the outer events.

## Which frames enter the network?

- Frames 0–29 supply the observed history. Frame 29 is the last known position.
- Frames 30–79 cover the generated future. Frames 69 and 79 delimit its last second.
- The approach (0–34), alignment (35–39), merge (40) and stabilization (41–79) labels serve only for diagnostics. Their durations are fixed by construction.
- Recorded neighbors are selected at the cutoff in lane 5. The evaluation replays their later positions without feeding them to the model.
