"""Build figures from the committed summaries. No TensorFlow or raw data required."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#102b42", "#455f72", "#dce5eb"
BLUE, TEAL, ORANGE, PURPLE = "#1366b0", "#007d70", "#c14b16", "#80439c"
COLORS = (BLUE, TEAL, ORANGE, PURPLE)
LABELS = {"conditioned": "Conditioned LSTM", "unconditioned": "Unconditioned LSTM",
          "goal_aware_kinematic": "Goal-aware kinematics", "ridge": "Conditional ridge",
          "constant_velocity": "Constant velocity"}


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def canvas(title, subtitle, height=5):
    mpl.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.major.size": 0, "ytick.major.size": 0})
    fig = plt.figure(figsize=(11.6, height), facecolor="white")
    fig.text(.045, 1-.44/height, title, fontsize=18, weight="bold")
    fig.text(.045, 1-.78/height, subtitle, fontsize=11, color=MUTED)
    return fig


def save(fig, path):
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def factual():
    values = {row["method"]: row for row in read("results/factual_metrics.csv")}
    fig = canvas("Position error over five seconds",
                 "315 held-out events    /    Lower is better    /    Each neural result pools three seeds")
    methods = ["goal_aware_kinematic", "ridge", "conditioned", "unconditioned", "constant_velocity"]
    for j, (metric, title, limit) in enumerate([("ADE_5s_m", "Mean displacement • ADE (m)", 4.15),
                                                ("FDE_m", "Final displacement • FDE (m)", 10)]):
        ax = fig.add_axes([.237+j*.39, .19, .335, .53])
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
        for i, m in enumerate(methods):
            v = float(values[m][metric])
            color = (BLUE if i == 2 else TEAL) if i < 3 else "#718395"
            ax.barh(i, v, height=.55, color=color)
            ax.text(v+limit*.017, i, f"{v:.3f}", va="center", fontsize=10, weight="bold")
        ax.set_yticks(range(5), [LABELS[m] for m in methods] if j == 0 else [""]*5)
        ax.set(xlim=(0, limit), ylim=(4.55, -.55))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.axhline(2.5, color=GRID, linestyle="--")
    fig.text(.045, .05, "The first three methods receive a speed goal computed from the recorded future. The last two receive history only.", fontsize=10)
    return fig


def clearance():
    rows = [r for r in read("results/context_diagnostics.csv") if r["method"] == "conditioned"]
    fig = canvas("How often did longitudinal clearance turn negative?",
                 "Recorded neighbors replayed unchanged    /    Three seeds pooled    /    One count per usable trajectory")
    ax = fig.add_axes([.105, .24, .72, .54])
    for side, color, style, denom in [("leader", BLUE, "o-", 147), ("follower", ORANGE, "s--", 150)]:
        values = []
        for rank in range(1, 5):
            group = [r for r in rows if r["side"] == side and int(r["rank"]) == rank]
            n = sum(int(r["usable_context_records"]) for r in group)
            if n != denom or sorted(int(r["seed"]) for r in group) != [42, 43, 44]:
                raise ValueError("Check usable records by seed")
            values.append(100 * sum(int(r["negative_signed_clearance_records"]) for r in group) / n)
        ax.plot(range(4), values, style, color=color, lw=2.7, markersize=8)
        for i, v in enumerate(values):
            offset = 2.3 if (i == 0) == (side == "follower") else -4.2
            if side == "follower" and i >= 2:
                offset = 2.4
            ax.text(i, v+offset, f"{v:.1f}%", color=color, ha="center", weight="bold")
        ax.text(3.18, values[-1], f"{side.title()}\nn = {denom}", color=color,
                va="center", weight="bold")
    ax.set_xticks(range(4), [f"Rank {i}  ·  Q{20*i}" for i in range(1, 5)])
    ax.set(ylim=(0, 46), xlim=(-.2, 3.12), ylabel="Usable records (%)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    fig.text(.045, .062, "A negative gap in the longitudinal direction alone cannot establish a collision. Each history has its own four speed goals.", fontsize=10)
    return fig


def physical():
    rows = read("companion/tables/table-8.csv")
    fig = canvas("How do the generated trajectories compare with local observations?",
                 "Seed 42    /    Lines span the 25th to 75th percentiles    /    Dots mark medians", 5.7)
    for j, (name, unit) in enumerate([("Mean longitudinal speed", "m/s"), ("Longitudinal acceleration RMS", "m/s²"),
                                      ("Jerk magnitude RMS", "m/s³"), ("First proxy crossing", "s")]):
        ax = fig.add_axes([.174+.455*(j % 2), .555-.395*(j//2), .31, .20])
        ax.set_title(f"{name} ({unit})", loc="left", fontsize=11, weight="bold")
        for i, color in enumerate([BLUE, TEAL]):
            row = rows[2*j+i]
            low, med, high = [float(row[k]) for k in ("Q25", "median", "Q75")]
            ax.plot([low, high], [1-i]*2, color=color, lw=4, solid_capstyle="round")
            ax.scatter(med, 1-i, color=color, s=110, zorder=3, edgecolor="white")
            ax.text(med, 1.22-i, f"{med:.2f}", ha="center", color=color, weight="bold", fontsize=10)
        ax.set_ylim(-.4, 1.6)
        ax.set_yticks([1, 0], ["Generated", "Local reference"] if j%2 == 0 else ["", ""])
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10)
    fig.text(.045, .04, "200 generated trajectories and 1,000 matched records. References may repeat. The crossing uses a fitted lateral proxy.", fontsize=10)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/charts")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    for name, func in [("factual", factual), ("clearance", clearance), ("physical", physical)]:
        save(func(), out / f"{name}.png")
