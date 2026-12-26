"""Render one central example from the actual primary run, never from a fitted curve."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
import numpy as np

from charts import ROOT, INK, MUTED, GRID, COLORS, canvas, read, save


def example(run, prepared):
    rows = sorted(read("results/prefix_controllability_primary.csv"),
                  key=lambda r: (float(r["median_pairwise_trajectory_distance_m"]), r["prefix_id"]))
    chosen = rows[len(rows) // 2]  # upper of the two central histories
    event = chosen["prefix_id"]
    group = run / "conditioned" / f"conditioned_seed42_fold{chosen['fold']}"
    records = [json.loads(line) for line in (group / "records.jsonl").read_text().splitlines()]
    ids = sorted((i for i, r in enumerate(records) if r["event_id"] == event),
                 key=lambda i: records[i]["control_rank"])
    selection = [records[i] for i in ids]
    if [r["control_rank"] for r in selection] != [1, 2, 3, 4] or any(
            r["status"] != "OK" or r["reference_future_used_for_generation"] for r in selection):
        raise ValueError("Expected four completed external controls")
    with np.load(group / "outputs.npz", allow_pickle=False) as arrays:
        h, f = arrays["prefix"][ids], arrays["future"][ids]
    if not np.all(h == h[0]):
        raise ValueError("Histories differ")
    distances = [np.linalg.norm(f[i]-f[j], axis=1).mean() for i in range(4) for j in range(i)]
    np.testing.assert_allclose(np.median(distances), float(chosen["median_pairwise_trajectory_distance_m"]))
    goals = np.array([r["requested_goal_m_s"] for r in selection])
    plan = {r["record_id"]: r for r in read("configs/scenario_plan.csv")}
    np.testing.assert_allclose(goals, [float(plan[r["record_id"]]["goal_m_s"]) for r in selection])
    achieved = f[:, -1, 1] - f[:, -11, 1]
    np.testing.assert_allclose(achieved, [r["achieved_goal_m_s"] for r in selection])
    with (prepared / "context/evaluation_context.jsonl").open() as stream:
        ctx = next(x for x in map(json.loads, stream) if x["event_id"] == event)
    np.testing.assert_allclose(h[0, -1, :2], ctx["ego_cutoff"]["position_m"])
    neighbors = []
    for side in ("leader", "follower"):
        n = ctx["neighbors"][side]
        neighbors.append(np.asarray([x["position_m"] for x in [n["cutoff"], *n["replay"]]]))
    print(event, [r["record_id"] for r in selection], goals, achieved)
    return np.concatenate([h[:, :, :2], f], axis=1), goals, achieved, np.array(neighbors)


def trajectory(p, goals, achieved):
    fig = canvas("One merging history, four requested speeds",
                 "US-101    /    Fold 3    /    Seed 42    /    Same 30 observed frames for every variant", 6.5)
    t = np.arange(-29, 51) / 10
    ax = fig.add_axes([.087, .59, .61, .23])
    speed = fig.add_axes([.087, .165, .61, .255])
    for panel in (ax, speed):
        panel.grid(color=GRID, linewidth=.65)
        panel.set_axisbelow(True)
        panel.axvline(0, ls="--", color=MUTED, lw=1.2)
    ax.set(xlabel="Longitudinal distance from cutoff (m)", ylabel="Local X (m)")
    speed.set(xlabel="Time from cutoff (s)", ylabel="Speed along Y (m/s)", xlim=(-3, 5.05))
    speed.axvspan(4, 5, color="#e1ebf1")
    v = np.diff(p[:, :, 1], axis=1) / .1
    y = p[:, :, 1] - p[0, 29, 1]
    ax.plot(y[0, :30], p[0, :30, 0], color=INK, lw=2.6)
    speed.plot(t[1:30], v[0, :29], color=INK, lw=2.4)
    for i, color in enumerate(COLORS):
        ax.plot(y[i, 29:], p[i, 29:, 0], color=color, lw=1.9)
        speed.plot(t[29:], v[i, 28:], color=color, lw=1.6)
        ax.scatter(y[i, -1], p[i, -1, 0], color=color, s=24, zorder=4)
    fig.text(.739, .79, "Final-second mean (m/s)", fontsize=12, weight="bold")
    for x, label in zip([.74, .85, .95], ["Goal", "Target", "Achieved"]):
        fig.text(x, .735, label, ha="right" if x > .8 else "left", color=MUTED, fontsize=10)
    for i, c in enumerate(COLORS):
        for x, label in zip([.74, .85, .95], [f"Q{20*(i+1)}", f"{goals[i]:.2f}", f"{achieved[i]:.2f}"]):
            fig.text(x, .675-.06*i, label, color=c, weight="bold", ha="right" if x > .8 else "left")
    fig.text(.74, .36, "Navy shows the shared history.\nThe dashed line marks the cutoff.\n\nThe shaded second defines\nthe speed goal. Raw differences\nretain frame-to-frame variation.",
             fontsize=10, linespacing=1.42, va="top")
    fig.text(.045, .027, "Example 26 of 50, ranked by within-history trajectory separation. Spatial axes use different scales.", fontsize=10, color=MUTED)
    return fig


def replay(p, goals, achieved, neighbors, path):
    fig = canvas("One history, four futures",
                 "Colored circles show the ego vehicle. Gray diamonds replay the same recorded leader and follower after the cutoff.", 6.2)
    origin = p[0, 29, 1]
    clock = fig.text(.94, .935, "", ha="right", color=MUTED, weight="bold")
    artists = []
    for i, c in enumerate(COLORS):
        ax = fig.add_axes([.089, .68-.181*i, .87, .142])
        ax.set(xlim=(-46, 93), ylim=(14, 21.6), yticks=[15, 20])
        ax.grid(axis="x", color=GRID)
        ax.axvline(0, color=MUTED, ls=":", lw=1)
        ax.text(.008, .14, f"Q{20*(i+1)}   {goals[i]:.2f} m/s", transform=ax.transAxes, color=c, fontsize=10, weight="bold")
        if i < 3:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Longitudinal distance from cutoff (m)")
        ax.plot(p[i, :30, 1]-origin, p[i, :30, 0], color=GRID, lw=1)
        history, = ax.plot([], [], color=INK, lw=2)
        line, = ax.plot([], [], color=c, lw=2.5)
        dots, = ax.plot([], [], "D", color="#8595a5", ms=6)
        ego, = ax.plot([], [], "o", color=c, ms=8, mec="white")
        artists.append((history, line, dots, ego))
    fig.text(.018, .47, "Local X (m)", rotation=90, va="center", fontsize=10)
    fig.text(.045, .027, "Markers show front-center positions. Axes use different scales. Neighbor motion is fixed throughout the replay.", color=MUTED, fontsize=10)
    writer = PillowWriter(fps=10)
    with writer.saving(fig, str(path), dpi=96):
        for k in range(80):
            clock.set_text(f"t = {(k-29)/10:+.1f} s")
            for i, (hist, line, dots, ego) in enumerate(artists):
                stop = min(k, 29) + 1
                hist.set_data(p[i, :stop, 1]-origin, p[i, :stop, 0])
                ego.set_data([p[i, k, 1]-origin], [p[i, k, 0]])
                if k >= 29:
                    line.set_data(p[i, 29:k+1, 1]-origin, p[i, 29:k+1, 0])
                    dots.set_data(neighbors[:, k-29, 1]-origin, neighbors[:, k-29, 0])
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controlled", type=Path, default=ROOT / "runs/scenarios")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/charts")
    args = parser.parse_args()
    inputs = example(args.controlled, args.prepared)
    args.output.mkdir(parents=True, exist_ok=True)
    save(trajectory(*inputs[:3]), args.output / "trajectory.png")
    replay(*inputs, args.output / "replay.gif")
