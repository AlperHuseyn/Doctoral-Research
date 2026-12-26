# Doctoral research in autonomous driving

**[Alper Hüseyin Doğan](https://orcid.org/0000-0002-1782-0465)** · Electrical and Electronics Engineering · Istanbul University-Cerrahpasa

[Publication](papers/paper1_lstm_merging/) · [Code](research/code/paper1_lstm_merging/) · [Results](research/code/paper1_lstm_merging/docs/results.md) · [Reproduce](research/code/paper1_lstm_merging/docs/reproducibility.md) · [Cite](papers/paper1_lstm_merging/#citation)

How much can a merging vehicle's future motion change when its driving history stays the same? This repository studies how to generate and evaluate controlled variations of recorded driving scenarios.

## Highway merging on US-101

**[Data-driven generation of LSTM-based dynamic highway merging scenarios](https://doi.org/10.35860/iarej.2017860)**

Alper Hüseyin Doğan and Tarık Veli Mumcu · International Advanced Researches and Engineering Journal · 2026

A driver approaches a highway merge. We keep the first 30 observations fixed and ask for four different speeds over the last second of the next five seconds. A goal-conditioned LSTM produces a separate path for each request.

![Four futures from a common US-101 approach. Requested speeds of 9.67 to 13.64 m/s produce final-second mean speeds of 9.45 to 13.26 m/s.](docs/assets/paper1/trajectory.png)

[Watch the four paths alongside recorded traffic](docs/assets/paper1/replay.gif) · [How this example was selected](research/code/paper1_lstm_merging/docs/results.md#one-history-four-futures)

### What the experiments show

| Question | Evidence | Interpretation |
|---|---|---|
| Does the model respond to the requested speed? | **449 of 450** adjacent goal pairs were ordered correctly across three training seeds. | A higher request usually yields a higher final-second mean speed. |
| Does knowing the goal improve completion of a recorded path? | Mean displacement error fell from **3.110 to 2.020 m** for the LSTM. A goal-aware kinematic model achieved **1.777 m**. | The goal comes from the recorded future in this comparison. It gives these methods information unavailable for ordinary forecasting. |
| Do the outputs move smoothly? | Median jerk magnitude RMS was **79.25 m/s³** for 200 generated paths and **19.49 m/s³** for 1,000 local reference records. | Speed control alone leaves substantial variation in acceleration. |

The controlled experiment uses **50 histories × 4 goals × 3 seeds**. That gives 600 outputs from 200 distinct input configurations. A fixed model produces one deterministic path for each input. Surrounding vehicles follow their recorded paths, so the study cannot establish how other drivers would react or how often a collision would occur.

### Start with the question you have

| I want to… | Open |
|---|---|
| See how changing speed affects the gap ahead and behind | [Clearance and physical diagnostics](research/code/paper1_lstm_merging/docs/results.md#running-out-of-space) |
| Inspect the numbers without installing TensorFlow | [Results notebook](research/code/paper1_lstm_merging/examples/explore_results.ipynb) · [CSV files](research/code/paper1_lstm_merging/results/) |
| Trace an equation or table to the implementation | [Paper-to-code guide](research/code/paper1_lstm_merging/docs/paper-to-code.md) |
| Understand the cohort, model and controls | [Data](research/code/paper1_lstm_merging/docs/dataset.md) · [Method](research/code/paper1_lstm_merging/docs/methodology.md) |
| Check the software or rerun the study | [Installation, tests and reproduction](research/code/paper1_lstm_merging/docs/reproducibility.md) |

## Research materials

[Publication index](papers/) · [Data sources](research/datasets/) · [Related literature](research/literature/) · [Thesis materials](thesis/)

The [MIT license](LICENSE) covers the software. Cite the [research article](papers/paper1_lstm_merging/#citation) when using this study. Publication and source-data terms are separate. The repository includes configurations and summary tables. Raw observations, trained weights and event-level prediction files are generated locally.
