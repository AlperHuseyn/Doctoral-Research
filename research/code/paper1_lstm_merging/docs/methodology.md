# How the speed goal controls the merge

[Study overview](../README.md) · [Data](dataset.md) · [Implementation map](paper-to-code.md)

```mermaid
flowchart TD
    A["US-101 • 328 complete windows"] --> B["315 outer events • 3 recording folds"]
    B --> C["30 observed frames × 4 channels"]
    B --> D["Factual goal from the recorded future"]
    C --> E["Controlled goals from 20 training neighbors"]
    D --> F["Choose the goal for this evaluation"]
    E --> F
    C --> G["Standardize with training statistics"]
    F --> G
    G --> H["30 × 5 → LSTM 128 → LSTM 128"]
    H --> I["Linear head → 50 × 2 increments"]
    I --> J["Inverse scale and integrate from frame 29"]
    J --> K["Factual • 315 events per seed"]
    J --> L["Controlled • 50 histories × 4 goals per seed"]
    K --> M["Displacement and derivative errors"]
    L --> N["Ordering, separation, smoothness and clearance"]
```

## One goal, two ways to obtain it

The target is the **mean longitudinal speed during the last prediction second**, in m/s. The position-based definition is `g = (Y₇₉ − Y₆₉) / 1 s`. This differs from an instantaneous speed or the scalar speed supplied by NGSIM.

**Factual completion.** Goal-aware methods receive the goal from the same event's recorded future. This oracle information makes it possible to compare completed trajectories against an observed path. Only the unconditioned LSTM and constant-velocity baseline see history alone.

**Controlled generation.** For each selected history, compare frames 0–29 with the corresponding fold's training histories. Five descriptors capture final X, net lateral displacement, a fitted lateral velocity over the last second, mean longitudinal velocity over that second, and the change in mean longitudinal velocity between its halves divided by 0.5 s.

Standardize descriptors on the training fold, rank by Euclidean distance and break ties by event ID. Use the 20th, 40th, 60th and 80th percentiles of the 20 neighbors' recorded goals. The selected event's future does not determine its four requests.

The 20th-neighbor distance must be within the training leave-one-out 95th percentile. Goals must be positive and distinct. Their span must exceed the median training history's spread between its 20th and 80th percentiles of rolling one-second mean speeds. See [support.py](../autonomous_scenarios/training/support.py).

## From frames to positions

Each history uses the model, training neighbors and normalization statistics for its own fold. The four input features are X, Y relative to Y at frame 29, reported speed and reported acceleration. Append the standardized goal to every observed frame.

| Layer | Output per history |
|---|---|
| Input | 30 × 5 |
| LSTM, 128 units, return sequences | 30 × 128 |
| LSTM, 128 units | 128 |
| Linear dense layer | 100 |
| Reshape | 50 × 2 standardized X/Y increments |

The conditioned network has 213,092 parameters. The four-channel ablation has 212,580. Each model emits the entire sequence in one forward pass. Inverse scaling and a cumulative sum starting at the last observed position recover positions. The sum never calls the network again.

For standardized increment error `e`, the objective is the mean of `e²` plus the mean of `(sΔ × cumsum(e) / sP)²` over time and axes. The training standard deviations `sΔ` and `sP` scale increments and future offsets respectively. The cumulative sum runs along time.

## Training and baseline comparisons

Each of the three folds and seeds 42, 43 and 44 starts a fresh fit for both networks. Adam uses a 0.001 learning rate and batches of 16. Training lasts 150 epochs. Validation is monitored and epoch 150 is always used.

| Comparator | Inputs and rule |
|---|---|
| Unconditioned LSTM | Same training setup with the goal channel removed |
| Constant velocity | Fit X and Y by ordinary least squares over frames 19–29 and extrapolate |
| Goal-aware kinematics | Use longitudinal acceleration `(g − vY_OLS) / 4.5 s` and a training-mean lateral residual template |
| Conditional ridge | 120 time-major normalized history values and the goal. Scale offsets by training standard deviations. Select α from 0.01, 0.1, 1 and 10 by validation ADE, preferring larger α on ties. |

The kinematic model meets the goal analytically. Under constant acceleration, mean speed over seconds 4–5 equals the speed at 4.5 seconds. This provides a useful control when interpreting the learned model's tracking error.
