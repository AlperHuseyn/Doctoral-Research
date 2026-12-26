"""Recover the two post hoc tables from local run artifacts, without training."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
METHODS = ("conditioned", "constant_velocity", "goal_aware_kinematic", "ridge", "unconditioned")
DESCRIPTORS = (
    "longitudinal_speed_m_s__mean",
    "longitudinal_acceleration_m_s2__RMS",
    "jerk_magnitude_m_s3__RMS",
    "crossing_first_time_s",
)


def errors(prefix, future, reference):
    """One MAE and one RMSE per event, per derivative, for endpoints 30..79."""
    if (prefix.shape[1:] != (30, 4) or future.shape != (len(prefix), 50, 2)
            or reference.shape != future.shape):
        raise ValueError("Expected aligned observed and future windows")
    y = [np.concatenate([prefix[:, :, 1], f[:, :, 1]], axis=1)
         for f in (future, reference)]
    columns = []
    for _ in range(3):
        y = [np.diff(q, axis=1) / 0.1 for q in y]
        e = y[0][:, -50:] - y[1][:, -50:]
        columns += [np.mean(np.abs(e), axis=1), np.sqrt(np.mean(e**2, axis=1))]
    result = np.column_stack(columns)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite trajectory errors")
    return result


def table7(root):
    yield ["method", "records", "vY_MAE_m_s", "vY_RMSE_m_s", "aY_MAE_m_s2",
           "aY_RMSE_m_s2", "jY_MAE_m_s3", "jY_RMSE_m_s3"]
    seen = {}
    for method in METHODS:
        parts = []
        seeds = (42, 43, 44) if method in ("conditioned", "unconditioned") else (None,)
        for fold, n in enumerate((103, 97, 115), 1):
            for seed in seeds:
                path = root / "predictions" / method / f"fold{fold}_seed{seed}.npz"
                with np.load(path, allow_pickle=False) as a:
                    ids = set(a["event_id"].tolist())
                    if len(ids) != n or len(a["prefix"]) != n or seen.setdefault(fold, ids) != ids:
                        raise ValueError(f"Unexpected event membership in {path}")
                    parts.append(errors(a["prefix"], a["future"], a["reference"]))
        if len(set.union(*seen.values())) != 315:
            raise ValueError("Overlapping outer folds")
        values = np.vstack(parts)
        yield [method, len(values), *(f"{v:.2f}" for v in values.mean(axis=0))]


def table8(root):
    path = root / "analysis/metrics/local_reference_distributions.json"
    data = json.loads(path.read_text(encoding="utf-8"))["conditioned_seed42"]
    yield ["descriptor", "source", "records", "Q25", "median", "Q75"]
    for key in DESCRIPTORS:
        for side, count in (("generated", 200), ("reference", 1000)):
            values = np.asarray(data[key][side]["values"], dtype=float)
            if values.shape != (count,) or not np.isfinite(values).all():
                raise ValueError(f"Check primary run and crossing availability: {key} {side}")
            qs = np.quantile(values, [0.25, 0.5, 0.75])
            yield [key, side, len(values), *(f"{v:.2f}" for v in qs)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factual", type=Path, default=PROJECT / "runs/evaluation")
    parser.add_argument("--controlled", type=Path, default=PROJECT / "runs/scenarios")
    parser.add_argument("--output", type=Path, default=PROJECT / "runs/paper-tables")
    args = parser.parse_args()
    tables = {"table-7.csv": list(table7(args.factual)), "table-8.csv": list(table8(args.controlled))}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = args.output / name
        with path.open("x", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        reference = PROJECT / "companion/tables" / name
        if reference.is_file() and path.read_text() != reference.read_text():
            raise ValueError(f"Rounded values differ from the reference table: {path}")
        print(path)


if __name__ == "__main__":
    main()
