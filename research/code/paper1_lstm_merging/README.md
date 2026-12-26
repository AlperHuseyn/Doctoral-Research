# Goal-controlled highway-merging trajectories

[Article and citation](../../../papers/paper1_lstm_merging/) · [Data](docs/dataset.md) · [Method](docs/methodology.md) · [Results](docs/results.md) · [Paper to code](docs/paper-to-code.md) · [Run the study](docs/reproducibility.md)

The same 30-frame approach can lead to different merges. Each colored marker below follows one of four model outputs for the same vehicle. The gray markers replay the same recorded neighbors from the observation cutoff onward.

![Four ego trajectories over eight seconds with fixed recorded traffic. Each row varies only the requested speed.](../../../docs/assets/paper1/replay.gif)

[Static version with speed profiles](../../../docs/assets/paper1/trajectory.png) · [Selection rule and plotting code](docs/results.md#one-history-four-futures)

### Choose a starting point

| Goal | What you need |
|---|---|
| [Read the results](docs/results.md) | A browser. All charts and rounded tables are included. |
| [Recalculate the summary statistics](examples/explore_results.ipynb) | A notebook kernel with Python's standard library. No model or data download. |
| [Verify the snapshot](docs/reproducibility.md#check-the-distribution) | Python and NumPy. Check 39 implementation and test files, 5 configuration files and 11 result tables. |
| [Repeat the experiment](docs/reproducibility.md#run-the-full-experiment) | The pinned environment, network access for data acquisition, local storage and CPU training time. |

### What the model receives

At 10 Hz, each frame supplies lateral position, relative longitudinal position, reported speed and reported acceleration. A fifth channel repeats the requested mean longitudinal speed for the last second of the forecast horizon. The network predicts all 50 displacement increments in one pass. Integration from the last observation produces five seconds of motion.

**Factual completion** uses the recorded future to calculate the goal for methods that accept one. This measures how closely the methods reproduce 315 observed merges with that information.

**Controlled generation** uses goals drawn from similar training events. We keep the history fixed, vary only the goal and measure how the resulting paths change. Each alternative lacks a matching recorded future. We evaluate speed response, smoothness and geometric compatibility with fixed neighboring traffic.

### Repository map

| Path | Contents |
|---|---|
| [autonomous_scenarios/](autonomous_scenarios/) | Preprocessing, training, generation and evaluation |
| [configs/](configs/) | Event identities, data roles, training statistics and requested goals |
| [results/](results/) | Eleven compact CSV exports from the reference experiment |
| [reproducibility_manifest.json](reproducibility_manifest.json) | File digests, data snapshot, reference environment and historical run checks |
| [scripts/](scripts/) · [tests/](tests/) | PowerShell runner and unit tests |
| [companion/](companion/) | Independent table and figure generators, plus Tables 7 and 8 |
| `data/` and `runs/` | Local products created during reproduction and excluded from Git |

The [reference implementation](https://github.com/AlperHuseyn/Doctoral-Research/tree/83733b363c02c7a879116fbdcea933d443275880/research/code/paper1_lstm_merging) predates these companion materials. Use `git rev-parse HEAD` to record the exact revision you run.
