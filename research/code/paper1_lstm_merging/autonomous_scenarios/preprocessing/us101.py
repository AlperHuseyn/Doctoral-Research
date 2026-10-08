"""Recording-aware US-101 merge extraction for the highway-merging study.

The source table has no recording filename column. Its three observed frame-clock
origins (Global_Time - 100 * Frame_ID) distinguish recording contexts. Never group
by Vehicle_ID alone. No splitting, fitting, training, or generation occurs here.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import numpy as np
DATASET_ID = '8ect-6jqj'
SITE = 'us-101'
EPOCHS = (1118846978900, 1118847842000, 1118848757000)
FEATURES = ('local_x', 'local_y', 'v_vel', 'v_acc')
FT_TO_M = 0.3048
FRAME_MS = 100
PRE = 40
POST = 39
LENGTH = PRE + 1 + POST
MAX_STEP_M = 10.0
REASONS = ('cross_site_identity', 'cross_recording_identity', 'vehicle_identity_collision', 'duplicate_frame', 'duplicate_timestamp', 'frame_discontinuity', 'time_discontinuity', 'nonfinite_features', 'invalid_lane', 'inconsistent_total_frames', 'incomplete_track', 'adjacent_jump', 'invalid_lane_transition', 'no_observed_onramp_origin', 'prior_mainline_entry', 'insufficient_pre_event_frames', 'insufficient_post_event_frames')

@dataclass
class Observation:
    site: str
    epoch: int
    vehicle: int
    frame: int
    time: int
    lane: int
    total: int
    features_ft: tuple
    refs: list

    @property
    def key(self):
        return (DATASET_ID, self.site, self.epoch, self.vehicle)

def integer(value):
    from decimal import Decimal
    number = Decimal(value)
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError('Non-integral identity/time field: ' + str(value))
    return int(number)

def identity(row):
    return (DATASET_ID, row['location'], integer(row['global_time']) - FRAME_MS * integer(row['frame_id']), integer(row['vehicle_id']))

def collapse_exact_copies(raw_rows, columns):
    """Collapse complete-row duplicates only; preserve all source row references."""
    unique = {}
    for row, ref in raw_rows:
        token = tuple((row[c] for c in columns))
        if token in unique:
            unique[token][1].append(ref)
        else:
            unique[token] = (row, [ref])
    observations = []
    for row, refs in unique.values():
        _, site, epoch, vehicle = identity(row)
        observations.append(Observation(site, epoch, vehicle, integer(row['frame_id']), integer(row['global_time']), integer(row['lane_id']), integer(row['total_frames']), tuple((float(row[f]) for f in FEATURES)), refs))
    observations.sort(key=lambda r: (r.frame, r.time, r.features_ft, r.lane))
    return (observations, len(raw_rows) - len(observations))

def continuity_reasons(rows, whole_track=False):
    if not rows:
        return ['incomplete_track']
    reasons = []
    if len({r.site for r in rows}) != 1:
        reasons.append('cross_site_identity')
    if len({r.epoch for r in rows}) != 1:
        reasons.append('cross_recording_identity')
    if len({r.vehicle for r in rows}) != 1:
        reasons.append('vehicle_identity_collision')
    frames = np.array([r.frame for r in rows], dtype=np.int64)
    times = np.array([r.time for r in rows], dtype=np.int64)
    if len(set(frames)) != len(rows):
        reasons.append('duplicate_frame')
    if len(set(times)) != len(rows):
        reasons.append('duplicate_timestamp')
    if not np.all(np.diff(frames) == 1):
        reasons.append('frame_discontinuity')
    if not np.all(np.diff(times) == FRAME_MS):
        reasons.append('time_discontinuity')
    values = np.array([r.features_ft for r in rows], dtype=np.float64)
    if not np.isfinite(values).all():
        reasons.append('nonfinite_features')
    if any((r.lane not in range(1, 9) for r in rows)):
        reasons.append('invalid_lane')
    if np.any(np.linalg.norm(np.diff(values[:, :2], axis=0) * FT_TO_M, axis=1) > MAX_STEP_M):
        reasons.append('adjacent_jump')
    if whole_track:
        totals = {r.total for r in rows}
        if len(totals) != 1:
            reasons.append('inconsistent_total_frames')
        elif totals != {len(rows)}:
            reasons.append('incomplete_track')
    return reasons

def candidate_indices(rows):
    """Broad audit denominator: transitions from lanes 6/7/8 to mainline 1..5."""
    return [i for i in range(1, len(rows)) if rows[i - 1].lane in (6, 7, 8) and rows[i].lane in range(1, 6)]

def event_reasons(rows, anchor):
    reasons = []
    if (rows[anchor - 1].lane, rows[anchor].lane) != (6, 5):
        reasons.append('invalid_lane_transition')
    prefix = rows[:anchor]
    observed_entry = any(((prefix[i - 1].lane, prefix[i].lane) == (7, 6) for i in range(1, len(prefix))))
    if rows[0].lane != 7 or not observed_entry or any((r.lane == 8 for r in prefix)):
        reasons.append('no_observed_onramp_origin')
    if any((r.lane in range(1, 6) for r in prefix)):
        reasons.append('prior_mainline_entry')
    if anchor < PRE:
        reasons.append('insufficient_pre_event_frames')
    if anchor + POST >= len(rows):
        reasons.append('insufficient_post_event_frames')
    return reasons

def phase_proxy():
    return np.array([0] * 35 + [1] * 5 + [2] + [3] * 39, dtype=np.int64)

def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def write_json(path, obj):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(obj, handle, indent=2)
        handle.write('\n')

def write_line(handle, obj):
    handle.write(json.dumps(obj, separators=(',', ':')) + '\n')

def build(source, output):
    source, output = (Path(source), Path(output))
    if source.resolve() == output.resolve():
        raise ValueError('Source and output must differ.')
    if output.exists():
        raise FileExistsError('Use a new output directory; existing outputs are immutable.')
    manifest = json.loads((source / 'source_manifest.json').read_text(encoding='utf-8'))
    if manifest['dataset_id'] != DATASET_ID or manifest['site'] != SITE:
        raise ValueError('This implementation is explicitly scoped to official US-101.')
    if tuple((int(r['epoch_ms']) for r in manifest['recording_profile'])) != EPOCHS:
        raise ValueError('Unreviewed recording origins.')
    if sha(source / 'source_metadata.json') != manifest['metadata_sha256']:
        raise ValueError('Source metadata hash mismatch.')
    if sha(source / 'recording_profile.json') != manifest['recording_profile_sha256']:
        raise ValueError('Recording profile hash mismatch.')
    for part in manifest['partitions']:
        if Path(part['path']).name != part['path']:
            raise ValueError('Partition path must be a basename.')
        if sha(source / part['path']) != part['sha256']:
            raise ValueError('Source partition hash mismatch: ' + part['path'])
    output.mkdir(parents=True, exist_ok=False)
    counters = Counter()
    track_reasons, exclusions, primary_exclusions = (Counter(), Counter(), Counter())
    recordings = {str(e): Counter() for e in EPOCHS}
    seen_tracks = set()
    numeric_ids = Counter()
    trajectories, event_ids = ([], [])
    max_steps = []
    track_path, event_path = (output / 'tracks.jsonl', output / 'events.jsonl')
    with track_path.open('x', encoding='utf-8', newline='\n') as track_file, event_path.open('x', encoding='utf-8', newline='\n') as event_file:
        for part in manifest['partitions']:
            part_count = 0
            with gzip.open(source / part['path'], 'rt', encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                if [c.lower() for c in reader.fieldnames] != manifest['columns']:
                    raise ValueError('Source columns changed.')

                def records():
                    nonlocal part_count
                    for line, original in enumerate(reader, start=2):
                        row = {k.lower(): v for k, v in original.items()}
                        key = identity(row)
                        if key[1] != SITE or key[2] != part['epoch_ms']:
                            raise ValueError('A source partition contains unexpected site/recording.')
                        if not part['vehicle_id_min_inclusive'] <= key[3] < part['vehicle_id_max_exclusive']:
                            raise ValueError('Vehicle outside source partition.')
                        part_count += 1
                        yield (row, line)
                for key, grouped in groupby(records(), lambda x: identity(x[0])):
                    if key in seen_tracks:
                        raise ValueError('Track is disjoint in sorted source or appears in multiple partitions.')
                    seen_tracks.add(key)
                    raw = list(grouped)
                    rows, duplicates = collapse_exact_copies(raw, manifest['columns'])
                    faults = continuity_reasons(rows, whole_track=True)
                    candidates = candidate_indices(rows)
                    track_id = ':'.join(map(str, key))
                    counters['raw_rows'] += len(raw)
                    counters['unique_source_observations'] += len(rows)
                    counters['exact_duplicate_rows_collapsed'] += duplicates
                    counters['physical_track_identities'] += 1
                    numeric_ids[key[3]] += 1
                    rc = recordings[str(key[2])]
                    rc['raw_rows'] += len(raw)
                    rc['tracks'] += 1
                    rc['candidate_events'] += len(candidates)
                    if faults:
                        counters['invalid_tracks'] += 1
                        track_reasons.update(faults)
                    else:
                        counters['valid_complete_tracks'] += 1
                        rc['valid_complete_tracks'] += 1
                    counters['tracks_with_exact_duplicates'] += int(duplicates > 0)
                    write_line(track_file, {'track_id': track_id, 'source_partition': part['path'], 'raw_rows': len(raw), 'unique_observations': len(rows), 'exact_copies_collapsed': duplicates, 'declared_total_frames': sorted({r.total for r in rows}), 'first_frame': rows[0].frame, 'last_frame': rows[-1].frame, 'first_global_time_ms': rows[0].time, 'last_global_time_ms': rows[-1].time, 'candidate_events': len(candidates), 'validation_reasons': faults})
                    for anchor in candidates:
                        counters['candidate_events'] += 1
                        reasons = list(dict.fromkeys(faults + event_reasons(rows, anchor)))
                        event_id = track_id + ':frame:' + str(rows[anchor].frame)
                        event = {'event_id': event_id, 'track_id': track_id, 'site': key[1], 'recording_epoch_ms': key[2], 'vehicle_id': key[3], 'source_partition': part['path'], 'source_partition_sha256': part['sha256'], 'anchor_frame': rows[anchor].frame, 'anchor_global_time_ms': rows[anchor].time, 'transition': [rows[anchor - 1].lane, rows[anchor].lane], 'anchor_source_rows': rows[anchor].refs, 'reasons': reasons, 'retained': not reasons}
                        if reasons:
                            counters['excluded_events'] += 1
                            exclusions.update(reasons)
                            primary_exclusions[reasons[0]] += 1
                        else:
                            window = rows[anchor - PRE:anchor + POST + 1]
                            wf = continuity_reasons(window)
                            if len(window) != LENGTH or wf:
                                raise AssertionError('Retained window failed validation: ' + str(wf))
                            x = np.array([r.features_ft for r in window], dtype=np.float64) * FT_TO_M
                            step = float(np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1).max())
                            max_steps.append(step)
                            event.update({'dataset_index': len(trajectories), 'anchor_index': PRE, 'source_row_numbers': [r.refs for r in window], 'frame_ids': [r.frame for r in window], 'global_times_ms': [r.time for r in window], 'lane_ids': [r.lane for r in window], 'max_adjacent_step_m': step, 'trajectory_sha256': hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()})
                            trajectories.append(x)
                            event_ids.append(event_id)
                            counters['retained_events'] += 1
                            rc['retained_events'] += 1
                        write_line(event_file, event)
            if part_count != part['rows']:
                raise ValueError('Partition row count mismatch.')
            print('Validated', part['path'], part_count, 'rows', flush=True)
    if counters['raw_rows'] != manifest['raw_row_count']:
        raise ValueError('Downloaded and processed row counts do not reconcile.')
    if len(seen_tracks) != sum((int(r['vehicles']) for r in manifest['recording_profile'])):
        raise ValueError('Official and constructed track-identity counts disagree.')
    if counters['candidate_events'] != counters['retained_events'] + counters['excluded_events']:
        raise AssertionError('Event accounting mismatch.')
    report = {'status': 'PASS' if trajectories else 'FAIL_NO_RETAINED_EVENTS', 'source_manifest_sha256': sha(source / 'source_manifest.json'), 'source_dataset_id': DATASET_ID, 'site': SITE, 'identity_key': ['source_dataset_id', 'location', 'global_time - 100 * frame_id', 'vehicle_id'], 'counts': dict(counters), 'distinct_numeric_vehicle_ids': len(numeric_ids), 'numeric_vehicle_ids_in_multiple_recordings': sum((n > 1 for n in numeric_ids.values())), 'track_validation_reasons': {r: track_reasons[r] for r in REASONS}, 'event_exclusion_reasons_nonexclusive': {r: exclusions[r] for r in REASONS}, 'event_primary_exclusion_reasons': {r: primary_exclusions[r] for r in REASONS}, 'by_recording': {k: dict(v) for k, v in recordings.items()}, 'retained_window_validation': {'windows': len(trajectories), 'continuous_10hz_percent': 100.0 if trajectories else None, 'cross_site_mixing': 0, 'cross_recording_mixing': 0, 'duplicate_frame_failures': 0, 'duplicate_timestamp_failures': 0, 'frame_discontinuities': 0, 'time_discontinuities': 0, 'adjacent_jump_failures': 0, 'max_adjacent_step_m': max(max_steps, default=None)}, 'window': {'frames': LENGTH, 'pre_anchor': PRE, 'anchor': 1, 'post_anchor': POST, 'anchor_definition': 'first lane-5 observation after lane 6', 'dt_seconds': 0.1, 'first_to_last_elapsed_seconds': 7.9, 'nominal_sample_duration_seconds': 8.0}, 'features': list(FEATURES), 'feature_units': ['m', 'm', 'm/s', 'm/s^2'], 'feet_to_metre': FT_TO_M, 'max_step_m': MAX_STEP_M, 'phase_labels': 'fixed temporal proxies: 35 approach, 5 alignment, 1 merge, 39 stabilization'}
    if trajectories:
        np.savez_compressed(output / 'merging_scenarios.npz', trajectory=np.stack(trajectories), phase=np.repeat(phase_proxy()[None, :], len(trajectories), axis=0), event_id=np.array(event_ids))
    report['artifacts'] = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in output.iterdir() if p.is_file()}
    write_json(output / 'validation_report.json', report)
    if not trajectories:
        raise ValueError('No retained events; do not proceed to training.')
    print(json.dumps(report['counts'], indent=2), flush=True)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Prespecified source snapshot directory')
    parser.add_argument('--output', required=True, help='New corrected dataset directory')
    args = parser.parse_args()
    build(args.source, args.output)
if __name__ == '__main__':
    main()
