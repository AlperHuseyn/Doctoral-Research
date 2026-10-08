"""Focused synthetic fixtures test scientific requirements, not historical behavior."""
from contextlib import redirect_stdout
import csv
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from autonomous_scenarios.preprocessing.us101 import (
    EPOCHS, FEATURES, Observation, build, candidate_indices, collapse_exact_copies,
    continuity_reasons, event_reasons, identity, phase_proxy, sha, integer)
from autonomous_scenarios.preprocessing.validate_dataset import validate

COLUMNS = ["location", "vehicle_id", "frame_id", "global_time", "total_frames",
           "lane_id", *FEATURES, "v_width"]

def track(n=90, anchor=45, vehicle=1, epoch=EPOCHS[0], site="us-101"):
    return [Observation(site, epoch, vehicle, 100+i, epoch+(100+i)*100,
                        7 if i < 10 else (6 if i < anchor else 5),
                        n, (70.0-i*0.02, 100.0+i*1.0, 10.0, 0.0), [i+2])
            for i in range(n)]

def raw(row):
    return dict(zip(COLUMNS, map(str, [row.site, row.vehicle, row.frame, row.time,
                                      row.total, row.lane, *row.features_ft, 6.5])))

class IdentityTests(unittest.TestCase):
    def test_same_vehicle_different_sites_distinct(self):
        a = raw(track()[0]); b = dict(a, location="i-80")
        self.assertNotEqual(identity(a), identity(b))
    def test_same_vehicle_different_recordings_distinct(self):
        a = raw(track()[0]); b = dict(a, global_time=str(int(a["global_time"])+900000))
        self.assertNotEqual(identity(a), identity(b))
    def test_frame_clock_constant_within_recording(self):
        self.assertEqual(len({identity(raw(r)) for r in track()}), 1)
    def test_fractional_identifiers_not_truncated(self):
        with self.assertRaises(ValueError): integer("1.2")
    def test_exact_duplicates_preserve_all_references(self):
        r = raw(track()[0])
        rows, n = collapse_exact_copies([(r, 2), (r.copy(), 3)], COLUMNS)
        self.assertEqual(n, 1); self.assertEqual(rows[0].refs, [2, 3])
    def test_conflicting_nonfeature_column_not_silently_collapsed(self):
        r = raw(track()[0]); altered = dict(r, v_width="9")
        rows, n = collapse_exact_copies([(r, 2), (altered, 3)], COLUMNS)
        self.assertEqual(n, 0)
        self.assertIn("duplicate_frame", continuity_reasons(rows))

class ContinuityTests(unittest.TestCase):
    def test_valid_track(self):
        self.assertEqual(continuity_reasons(track(), whole_track=True), [])
    def test_missing_interval_rejected(self):
        rows=track(); del rows[20]
        self.assertIn("frame_discontinuity", continuity_reasons(rows, True))
        self.assertIn("time_discontinuity", continuity_reasons(rows, True))
    def test_duplicate_frame_and_timestamp_rejected(self):
        rows=track(); rows.insert(20, rows[20])
        reasons=continuity_reasons(rows)
        self.assertIn("duplicate_frame", reasons); self.assertIn("duplicate_timestamp", reasons)
    def test_cross_site_mix_rejected(self):
        rows=track(); rows[30].site="i-80"
        self.assertIn("cross_site_identity", continuity_reasons(rows))
    def test_cross_recording_mix_rejected(self):
        rows=track(); rows[30].epoch=EPOCHS[1]
        self.assertIn("cross_recording_identity", continuity_reasons(rows))
    def test_vehicle_mix_rejected(self):
        rows=track(); rows[30].vehicle=2
        self.assertIn("vehicle_identity_collision", continuity_reasons(rows))
    def test_nonfinite_rejected(self):
        rows=track(); rows[10].features_ft=(float("nan"),0,0,0)
        self.assertIn("nonfinite_features", continuity_reasons(rows))
    def test_gross_jump_rejected(self):
        rows=track(); rows[10].features_ft=(10000,10000,0,0)
        self.assertIn("adjacent_jump", continuity_reasons(rows))
    def test_declared_track_size_mismatch_rejected(self):
        rows=track()
        for r in rows:r.total+=1
        self.assertIn("incomplete_track", continuity_reasons(rows, True))
    def test_invalid_lane_rejected(self):
        rows=track(); rows[1].lane=99
        self.assertIn("invalid_lane", continuity_reasons(rows))

class EventTests(unittest.TestCase):
    def test_ramp_origin_auxiliary_to_mainline_entry(self):
        rows=track()
        self.assertEqual(candidate_indices(rows), [45])
        self.assertEqual(event_reasons(rows,45), [])
    def test_auxiliary_through_vehicle_is_not_ramp_origin(self):
        rows=track()
        for r in rows[:10]:r.lane=6
        self.assertIn("no_observed_onramp_origin", event_reasons(rows,45))
    def test_offramp_to_mainline_not_valid_merge(self):
        rows=track(); rows[44].lane=8
        self.assertIn("invalid_lane_transition", event_reasons(rows,45))
    def test_skipped_lane_transition_rejected(self):
        rows=track(); rows[44].lane=7
        self.assertIn("invalid_lane_transition", event_reasons(rows,45))
    def test_exact_boundary_window_including_final_row_allowed(self):
        rows=track(n=80,anchor=40)
        self.assertEqual(event_reasons(rows,40), [])
        self.assertEqual(len(rows[0:80]), 80)
    def test_one_missing_pre_frame(self):
        rows=track(n=80,anchor=39)
        self.assertIn("insufficient_pre_event_frames", event_reasons(rows,39))
    def test_one_missing_post_frame(self):
        rows=track(n=79,anchor=40)
        self.assertIn("insufficient_post_event_frames", event_reasons(rows,40))
    def test_repeat_mainline_entry_excluded(self):
        rows=track(); rows[20].lane=5
        self.assertIn("prior_mainline_entry", event_reasons(rows,45))
    def test_temporal_proxy_counts_unchanged(self):
        self.assertEqual(np.bincount(phase_proxy()).tolist(), [35,5,1,39])

def fixture_source(path):
    path.mkdir()
    rows = track(n=80,anchor=40)
    buffer=io.StringIO(newline="")
    writer=csv.DictWriter(buffer,fieldnames=COLUMNS); writer.writeheader()
    for r in rows:
        writer.writerow(raw(r)); writer.writerow(raw(r))  # source duplication
    part=path/"fixture.csv.gz"
    part.write_bytes(gzip.compress(buffer.getvalue().encode(),mtime=0))
    (path/"source_metadata.json").write_text("{}",encoding="utf-8")
    (path/"recording_profile.json").write_text("{}",encoding="utf-8")
    manifest={"dataset_id":"8ect-6jqj","site":"us-101","columns":COLUMNS,
              "raw_row_count":160,
              "recording_profile":[{"epoch_ms":str(e),"vehicles":str(int(i==0))}
                                   for i,e in enumerate(EPOCHS)],
              "metadata_sha256":sha(path/"source_metadata.json"),
              "recording_profile_sha256":sha(path/"recording_profile.json"),
              "partitions":[{"path":part.name,"sha256":sha(part),"rows":160,
                             "epoch_ms":EPOCHS[0],"vehicle_id_min_inclusive":0,
                             "vehicle_id_max_exclusive":500}]}
    (path/"source_manifest.json").write_text(json.dumps(manifest),encoding="utf-8")

class PipelineTests(unittest.TestCase):
    def test_end_to_end_traceability_units_and_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"source"; out=Path(tmp)/"dataset"; fixture_source(source)
            with redirect_stdout(io.StringIO()): report=build(source,out)
            self.assertEqual(report["counts"]["exact_duplicate_rows_collapsed"],80)
            self.assertEqual(report["counts"]["retained_events"],1)
            self.assertEqual(validate(source,out)["verified_source_row_copies"],160)
            with np.load(out/"merging_scenarios.npz") as data:
                self.assertEqual(data["trajectory"].shape,(1,80,4))
                self.assertEqual(data["trajectory"][0,0,2],10*0.3048)
            with self.assertRaises(FileExistsError): build(source,out)
    def test_source_tampering_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"source"; fixture_source(source)
            (source/"fixture.csv.gz").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):build(source,Path(tmp)/"dataset")
    def test_saved_dataset_tampering_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"source"; out=Path(tmp)/"dataset"; fixture_source(source)
            with redirect_stdout(io.StringIO()):build(source,out)
            (out/"merging_scenarios.npz").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"artifact changed"):validate(source,out)

if __name__=="__main__":unittest.main()
