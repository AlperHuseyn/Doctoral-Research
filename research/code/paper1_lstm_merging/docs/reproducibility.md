# Reproduce the US-101 study

[Study overview](../README.md) · [What the numbers mean](results.md) · [Paper-to-code guide](paper-to-code.md)

## Choose how much to run

1. **Read results.** Open the [summary notebook](../examples/explore_results.ipynb) on GitHub or run its cells in a Python 3 notebook kernel from the study directory or `examples/`. It uses only the standard library and committed files.
2. **Verify files.** Check the hashes of the public distribution with NumPy. No observations or training are needed.
3. **Reproduce experiments.** Download the data, prepare folds, train models and regenerate predictions. Use a fresh checkout with adequate local storage and uninterrupted CPU time.

## Check the distribution

The reference environment is Windows 11 x64, Python 3.13.7, NumPy 2.4.3, TensorFlow 2.21.0 and Keras 3.15.1. A CPU is sufficient. The runner disables CUDA and oneDNN, enables deterministic operations and uses one inter-op and one intra-op thread. Other platforms or package versions may change numerical results.

Use PowerShell. Start from the repository root if you already have a checkout. Otherwise clone it first.

```powershell
git clone https://github.com/AlperHuseyn/Doctoral-Research.git
Set-Location Doctoral-Research
git rev-parse HEAD
Set-Location research/code/paper1_lstm_merging
python --version
python -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install numpy==2.4.3
.\scripts\reproduce_experiment.ps1 -Python $python -Stage verify
.\scripts\reproduce_experiment.ps1 -Python $python -DryRun
```

Select a Python 3.13.7 interpreter before creating the environment. While reviewing an unmerged branch, check out that branch before entering the study directory. All commands below assume this directory and the same PowerShell session.

Expect `PUBLIC_CODE_CONFIGURATION_RESULTS_VERIFIED` on a fresh checkout. `NOT_AVAILABLE: run prepare and train first` is expected until local artifacts exist. A dry run lists pending jobs without launching a fit. The [manifest](../reproducibility_manifest.json) covers the original 39 implementation and test files, 5 configurations and 11 result exports. It does not cover the companion materials.

## Test the implementation

```powershell
& $python -m pip install -r requirements.txt
.\scripts\reproduce_experiment.ps1 -Python $python -Stage test
```

The reference suite has 103 tests. It uses analytic fixtures and small synthetic model checks. It never runs the full study. No network is needed once dependencies are installed.

## Run the full experiment

Run each stage once in order. For a fresh run, `-Stage all` is an alternative to the six commands below. Some stages deliberately refuse existing output paths.

```powershell
.\scripts\reproduce_experiment.ps1 -Python $python -Stage prepare
.\scripts\reproduce_experiment.ps1 -Python $python -Stage train
.\scripts\reproduce_experiment.ps1 -Python $python -Stage evaluate
.\scripts\reproduce_experiment.ps1 -Python $python -Stage generate
.\scripts\reproduce_experiment.ps1 -Python $python -Stage results
.\scripts\reproduce_experiment.ps1 -Python $python -Stage verify
```

| Stage | What to inspect |
|---|---|
| Prepare | `data/raw/`, `data/processed/` and `data/prepared/`. Check the [cohort counts](dataset.md) and the 315 distinct outer events. |
| Train | `runs/models/`. Expect 18 neural fits, 3 ridge models and 6 baseline bindings. Each seed and fold starts independently. |
| Evaluate | `runs/evaluation/`. The 2,835 records comprise 2 × 945 neural predictions and 3 × 315 baseline predictions. |
| Generate | `runs/scenarios/`. There are 600 conditioned outputs, 600 unconditioned outputs and 600 baseline outputs. |
| Results | `runs/results/` contains the 11 regenerated tables. Compare them with [results/](../results/). |
| Verify | Checks the public snapshot and available local model artifacts. Compare newly exported CSV values separately. |

Compare `factual_metrics.csv`, `control_responsiveness.csv` and `context_diagnostics.csv` against the [reference results](results.md). Record the source version, Git revision, environment and any differences. Historical checks in the manifest describe the archived runs.

### Direct Python entry points

For shells without PowerShell, these are the underlying commands for a fresh run. Set the environment variables from the [runner](../scripts/reproduce_experiment.ps1) first. Use a virtual environment with the pinned packages. The reference platform remains Windows.

```sh
python -B -m unittest discover -s tests -v
python -B -m autonomous_scenarios.preprocessing.download_us101 --output data/raw
python -B -m autonomous_scenarios.preprocessing.us101 --source data/raw --output data/processed
python -B -m autonomous_scenarios.preprocessing.validate_dataset --source data/raw --dataset data/processed
python -B -m autonomous_scenarios.training.dataset
python -B -m autonomous_scenarios.training.train_models
python -B -m autonomous_scenarios.evaluation.evaluate_models
python -B -m autonomous_scenarios.generation.generate_scenarios
python -B -m autonomous_scenarios.evaluation.export_results
python -B -m autonomous_scenarios.training.train_models --verify
```

## Rebuild the companion materials

[Tables 7 and 8](../companion/tables/) were derived separately from archived predictions and reference distributions. Start with the committed tables to regenerate the three summary plots.

```powershell
& $python -m pip install -r companion/requirements.txt
& $python -B companion/charts.py
```

After running the full study, use the following to recalculate Tables 7 and 8 and render the recorded example.

```powershell
& $python -B companion/tables.py
& $python -B companion/example.py
```

- `tables.py` reads `runs/evaluation/predictions/` and `runs/scenarios/analysis/metrics/local_reference_distributions.json`. It writes to a new `runs/paper-tables/` and checks the rounded values against the companion CSVs.
- `example.py` reads the conditioned outputs and `data/prepared/context/evaluation_context.jsonl`. It checks the shared prefix, requested goals, achieved speeds and example separation before drawing.
- Both plotting scripts default to `runs/charts/`. Use `--output` for another location. Use `--help` for alternate run roots.

## If a run stops

- **Source changed or incomplete.** Check the official dataset version and partition checksums. Keep mismatched inputs separate. Do not update expected hashes just to pass a check.
- **Interrupted training.** Repeat `-Stage train`. Verified fits are skipped. Interrupted artifacts are retained under `runs/models/incomplete/` and incomplete fits restart from fresh weights.
- **Output already exists.** Keep the existing run. Start a fresh checkout or use distinct supported output paths. Repeating preparation can fail on existing validation files.
- **Missing local arrays.** The public notebook and summary charts still work. Prediction-level calculations require the full experiment or a compatible archived run.
