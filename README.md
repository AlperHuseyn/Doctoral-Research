# Doctoral Research

Research code, paper documents, literature, and thesis materials.

- [`papers/`](papers/README.md): the current revised IAREJ manuscript in Word and PDF.
- `thesis/`: thesis structure and figures.
- `research/datasets/`: dataset organization.
- `research/papers/`: research literature.
- [`research/code/paper1_lstm_merging`](research/code/paper1_lstm_merging/README.md): reproducible goal-controlled highway-merging trajectory study.

Code, experiment configuration, tests, and results for **Data-driven generation of LSTM-based dynamic highway merging scenarios**.

The study constructs deterministic, goal-controlled ego-trajectory variants from observed US-101 merging histories. Its supported contribution is **limited controlled transformation**: changing an externally specified final-second longitudinal-speed goal produces different future trajectories for the same observed history. Simple goal-aware baselines remain competitive, and acceleration/jerk realism remains a limitation.

The complete project is in [`research/code/paper1_lstm_merging`](research/code/paper1_lstm_merging/README.md). Start there for the dataset definition, quantitative results, and reproducibility commands.

This repository contains small configurations and result tables. Raw source data, prepared arrays, trained models, and detailed predictions are regenerated locally and excluded from Git. Code is distributed under the [MIT license](LICENSE); source-data terms are those of the data provider.
