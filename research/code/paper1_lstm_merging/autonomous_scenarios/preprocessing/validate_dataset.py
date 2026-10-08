"""Independently check saved arrays and every retained source-row reference."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def validate(source, output):
    source, output = Path(source), Path(output)
    sm = json.loads((source / "source_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((output / "validation_report.json").read_text(encoding="utf-8"))
    if file_hash(source / "source_manifest.json") != report["source_manifest_sha256"]:
        raise ValueError("Source manifest changed.")
    for name, info in report["artifacts"].items():
        if file_hash(output / name) != info["sha256"]:
            raise ValueError("Dataset artifact changed: " + name)
    events = [json.loads(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    kept = [event for event in events if event["retained"]]
    if len(events) != report["counts"]["candidate_events"]:
        raise ValueError("Candidate count differs from event manifest.")
    if len(kept) != report["counts"]["retained_events"]:
        raise ValueError("Retained count differs from event manifest.")
    needed = defaultdict(set)
    for event in kept:
        for refs in event["source_row_numbers"]:
            needed[event["source_partition"]].update(refs)
    found = {}
    wanted_tracks = defaultdict(set)
    for event in kept:
        wanted_tracks[event["source_partition"]].add((event["recording_epoch_ms"], event["vehicle_id"]))
    complete_tracks = defaultdict(dict)
    # Use frozen CSV line numbers, not the extractor's in-memory observations.
    for part in sm["partitions"]:
        path = source / part["path"]
        if file_hash(path) != part["sha256"]:
            raise ValueError("Source partition changed.")
        if part["path"] not in needed:
            continue
        found[part["path"]] = {}
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
            for number, original in enumerate(csv.DictReader(f), start=2):
                row = {k.lower(): v for k, v in original.items()}
                context = (int(row["global_time"])-100*int(row["frame_id"]), int(row["vehicle_id"]))
                if context in wanted_tracks[part["path"]]:
                    complete_tracks[(part["path"], *context)][tuple(sorted(row.items()))] = row
                if number in needed[part["path"]]:
                    found[part["path"]][number] = row
        if set(found[part["path"]]) != needed[part["path"]]:
            raise ValueError("Missing source row references.")
    with np.load(output / "merging_scenarios.npz", allow_pickle=False) as data:
        x, phase, ids = data["trajectory"], data["phase"], data["event_id"]
    if x.shape != (len(kept), 80, 4) or phase.shape != (len(kept), 80):
        raise ValueError("Saved dataset shape mismatch.")
    if not np.isfinite(x).all() or len(set(ids.tolist())) != len(ids):
        raise ValueError("Nonfinite data or duplicate event IDs.")
    expected_phase = np.array([0]*35 + [1]*5 + [2] + [3]*39)
    max_step = 0.0
    verified_source_copies = 0
    for index, event in enumerate(kept):
        if event["dataset_index"] != index or ids[index] != event["event_id"]:
            raise ValueError("Event/array ordering mismatch.")
        full_track = list(complete_tracks[(event["source_partition"], event["recording_epoch_ms"],
                                          event["vehicle_id"])].values())
        full_track.sort(key=lambda r: int(r["frame_id"]))
        full_frames = [int(r["frame_id"]) for r in full_track]
        full_times = [int(r["global_time"]) for r in full_track]
        if full_frames != list(range(full_frames[0], full_frames[0]+len(full_frames))):
            raise ValueError("Complete source track has duplicate/missing frames.")
        if full_times != list(range(full_times[0], full_times[0]+100*len(full_times),100)):
            raise ValueError("Complete source track has duplicate/missing timestamps.")
        if {int(r["total_frames"]) for r in full_track} != {len(full_track)}:
            raise ValueError("Complete source track size disagrees with declaration.")
        before = [r for r in full_track if int(r["frame_id"]) < event["anchor_frame"]]
        before_lanes = [int(r["lane_id"]) for r in before]
        if before_lanes[0] != 7 or any(lane not in (6,7) for lane in before_lanes):
            raise ValueError("No clean observed on-ramp origin before first mainline entry.")
        if not any(before_lanes[i-1:i+1] == [7,6] for i in range(1,len(before_lanes))):
            raise ValueError("No observed on-ramp-to-auxiliary transition.")
        source_rows = []
        for refs in event["source_row_numbers"]:
            copies = [found[event["source_partition"]][n] for n in refs]
            if any(r != copies[0] for r in copies):
                raise ValueError("Nonidentical rows were collapsed.")
            source_rows.append(copies[0])
            verified_source_copies += len(copies)
        if len(source_rows) != 80:
            raise ValueError("Window length mismatch.")
        identities = {(r["location"], int(r["global_time"])-100*int(r["frame_id"]),
                       int(r["vehicle_id"])) for r in source_rows}
        if identities != {(event["site"], event["recording_epoch_ms"], event["vehicle_id"])}:
            raise ValueError("Mixed or incorrect source identity.")
        frames = [int(r["frame_id"]) for r in source_rows]
        times = [int(r["global_time"]) for r in source_rows]
        lanes = [int(r["lane_id"]) for r in source_rows]
        if frames != event["frame_ids"] or times != event["global_times_ms"] or lanes != event["lane_ids"]:
            raise ValueError("Source attributes disagree with manifest.")
        if frames != list(range(frames[0], frames[0]+80)):
            raise ValueError("Frame discontinuity.")
        if times != list(range(times[0], times[0]+8000, 100)):
            raise ValueError("Time discontinuity.")
        if lanes[39:41] != [6, 5] or frames[40] != event["anchor_frame"]:
            raise ValueError("Anchor is not first lane-5 observation following lane 6.")
        values = np.array([[float(r[k]) for k in ("local_x", "local_y", "v_vel", "v_acc")]
                           for r in source_rows]) * 0.3048
        if not np.array_equal(x[index], values) or not np.array_equal(phase[index], expected_phase):
            raise ValueError("Saved values/units/proxy labels disagree with source.")
        if hashlib.sha256(values.astype("<f8").tobytes()).hexdigest() != event["trajectory_sha256"]:
            raise ValueError("Trajectory content fingerprint mismatch.")
        step = float(np.linalg.norm(np.diff(values[:, :2], axis=0), axis=1).max())
        max_step = max(max_step, step)
        if step > 10:
            raise ValueError("Gross adjacent jump.")
    result = {"status": "PASS", "verified_windows": len(kept),
              "verified_source_observations": len(kept)*80,
              "verified_source_row_copies": verified_source_copies,
              "continuous_10hz_percent": 100.0, "source_identity_mismatches": 0,
              "duplicate_frames": 0, "duplicate_timestamps": 0,
              "source_value_mismatches": 0, "max_adjacent_step_m": max_step,
              "trajectory_array_sha256": hashlib.sha256(x.astype("<f8").tobytes()).hexdigest(),
              "phase_array_sha256": hashlib.sha256(phase.astype("<i8").tobytes()).hexdigest(),
              "validation_report_sha256": file_hash(output / "validation_report.json")}
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    result = validate(args.source, args.dataset)
    dest = Path(args.dataset) / "independent_validation.json"
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
