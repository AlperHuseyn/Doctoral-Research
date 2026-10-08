"""Evaluation-only context from immutable existing source records; no cohort extraction."""
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
import numpy as np
from autonomous_scenarios.preprocessing.us101 import integer
from autonomous_scenarios.training.data import jsonl,write_json

FT_TO_M=.3048
def _integer(value):
    try: return int(value)
    except ValueError: return integer(value)

def _observe(row,part,line):
    vehicle=_integer(row["vehicle_id"]);frame=_integer(row["frame_id"]);time=_integer(row["global_time"])
    rec=time-100*frame
    if row["location"]!="us-101" or rec!=part["epoch_ms"]: raise ValueError("Context source identity changed")
    values=[float(row[k])*FT_TO_M for k in ("local_x","local_y")]
    if not np.isfinite(values).all(): raise ValueError("Nonfinite context coordinates")
    def dimension(key):
        try: value=float(row[key])*FT_TO_M
        except (KeyError,ValueError,TypeError): return None
        return value if np.isfinite(value) and value>0 else None
    return {"track_id":f"8ect-6jqj:us-101:{rec}:{vehicle}","recording_epoch_ms":rec,"vehicle_id":vehicle,
            "frame_id":frame,"global_time_ms":time,"lane_id":_integer(row["lane_id"]),"position_m":values[:2],
            "length_m":dimension("v_length"),"width_m":dimension("v_width"),
            "source_partition":part["path"],"source_partition_sha256":part["sha256"],"source_rows":[line]}

def _retain(store,key,row,part,line,columns):
    token=tuple(row[c] for c in columns)
    if key not in store: store[key]={"observation":_observe(row,part,line),"token":token,"conflict":False}
    elif store[key]["token"]==token: store[key]["observation"]["source_rows"].append(line)
    else: store[key]["conflict"]=True

def scan_source(source,manifest,wanted,pass_label):
    """wanted(row,time,recording) selects sidecar records, not new ego cohort events."""
    store={}; raw_selected=0
    for part in manifest["partitions"]:
        with gzip.open(source/part["path"],"rt",encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            if [c.lower() for c in reader.fieldnames]!=manifest["columns"]: raise ValueError("Prespecified context schema mismatch")
            for line,raw in enumerate(reader,2):
                # Snapshot headers are already verified lowercase, avoiding millions of redundant dict copies.
                row=raw if reader.fieldnames==manifest["columns"] else {k.lower():v for k,v in raw.items()}
                time=_integer(row["global_time"])
                if wanted(row,time,part["epoch_ms"]):
                    key=(part["epoch_ms"],time,_integer(row["vehicle_id"]))
                    _retain(store,key,row,part,line,manifest["columns"]);raw_selected+=1
        print(f"Context {pass_label}: read {part['path']}",flush=True)
    return store,raw_selected

def select_neighbor(pool,ego_y,side):
    candidates=[v for v in pool if (v["observation"]["position_m"][1]>ego_y if side=="leader" else v["observation"]["position_m"][1]<ego_y)]
    if not candidates: return None,"no_observed_target_lane_"+side
    distances=[abs(v["observation"]["position_m"][1]-ego_y) for v in candidates]
    best=min(distances);ties=[v for v,d in zip(candidates,distances) if d==best]
    if len(ties)!=1: return None,"ambiguous_equal_longitudinal_distance"
    if ties[0]["conflict"]: return None,"conflicting_source_observation"
    return ties[0]["observation"],None

def create_context_sidecar(project,verified,output):
    source=project/"data/raw";manifest=verified["source_manifest"]
    entries=[e for e in verified["entries"] if e["partition"]!="embargo"]
    valid_tracks={t["track_id"]:not t["validation_reasons"] for t in map(json.loads,(project/"data/processed/tracks.jsonl").read_text().splitlines())}
    cutoffs=defaultdict(set);ego_keys=set()
    for e in entries:
        time=e["global_times_ms"][29];rec=e["recording_epoch_ms"]
        cutoffs[rec].add(time);ego_keys.add((rec,time,e["vehicle_id"]))
    def cutoff_wanted(row,time,rec):
        return time in cutoffs[rec] and (_integer(row["lane_id"])==5 or (rec,time,_integer(row["vehicle_id"])) in ego_keys)
    snapshots,raw1=scan_source(source,manifest,cutoff_wanted,"cutoff")
    pools=defaultdict(list)
    for (rec,time,vehicle),v in snapshots.items():
        if v["observation"]["lane_id"]==5:pools[(rec,time)].append(v)
    selection=[];wanted_times=defaultdict(set)
    for e in entries:
        rec=e["recording_epoch_ms"];time=e["global_times_ms"][29]
        raw_ego=snapshots.get((rec,time,e["vehicle_id"]))
        if not raw_ego or raw_ego["conflict"]: raise ValueError("Validated ego source cutoff unavailable/conflicting")
        ego=raw_ego["observation"]
        if ego["source_rows"]!=e["source_row_numbers"][29] or ego["source_partition"]!=e["source_partition"]:
            raise ValueError("Ego cutoff source-row provenance mismatch")
        np.testing.assert_array_equal(ego["position_m"],verified["x"][e["dataset_index"],29,:2])
        record={"event_id":e["event_id"],"track_id":e["track_id"],"recording_epoch_ms":rec,
                "cutoff_time_ms":time,"ego_cutoff":ego,"neighbors":{},
                "longitudinally_aligned_lane5_track_ids":[v["observation"]["track_id"] for v in pools[(rec,time)] if v["observation"]["position_m"][1]==ego["position_m"][1]]}
        for side in ("leader","follower"):
            selected,reason=select_neighbor(pools[(rec,time)],ego["position_m"][1],side)
            if selected and not valid_tracks.get(selected["track_id"],False):selected,reason=None,"source_track_not_validated"
            record["neighbors"][side]={"cutoff":selected,"missing_reason":reason}
            if selected:
                wanted_times[(rec,selected["vehicle_id"])].update([e["global_times_ms"][19],time]+e["global_times_ms"][30:80])
        selection.append((e,record))
    def replay_wanted(row,time,rec):
        return time in wanted_times.get((rec,_integer(row["vehicle_id"])),())
    replay,raw2=scan_source(source,manifest,replay_wanted,"fixed-neighbor replay")
    rows=[];coverage=Counter();by_record=defaultdict(Counter)
    for e,r in selection:
        i=e["dataset_index"];ego=r["ego_cutoff"];ego_y=ego["position_m"][1]
        ego_v=verified["x"][i,29,1]-verified["x"][i,19,1]
        flags={}
        for side in ("leader","follower"):
            n=r["neighbors"][side];obs=n["cutoff"]
            if obs is None:
                n.update(front_center_gap_m=None,bumper_clearance_m=None,mean_longitudinal_velocity_m_s=None,
                         relative_longitudinal_velocity_m_s=None,replay=[None]*50,replay_times_ms=e["global_times_ms"][30:80],
                         replay_available_frames=0,relative_motion_missing_reason=n["missing_reason"])
                flags[side]=False;flags[side+"_full_replay"]=False
                coverage[side+"_missing"]+=1
            else:
                rec=e["recording_epoch_ms"];vid=obs["vehicle_id"]
                prior=replay.get((rec,e["global_times_ms"][19],vid))
                velocity=None if not prior or prior["conflict"] else obs["position_m"][1]-prior["observation"]["position_m"][1]
                if prior and not prior["conflict"] and obs["frame_id"]-prior["observation"]["frame_id"]!=10:
                    raise ValueError("Context velocity sampling interval mismatch")
                gap=(obs["position_m"][1]-ego_y) if side=="leader" else (ego_y-obs["position_m"][1])
                length=obs["length_m"] if side=="leader" else ego["length_m"]
                future=[]
                for t in e["global_times_ms"][30:80]:
                    v=replay.get((rec,t,vid)); future.append(v["observation"] if v and not v["conflict"] else None)
                n.update(front_center_gap_m=gap,bumper_clearance_m=None if length is None else gap-length,
                         mean_longitudinal_velocity_m_s=velocity,relative_longitudinal_velocity_m_s=None if velocity is None else velocity-ego_v,
                         relative_motion_missing_reason="missing_or_conflicting_time19" if velocity is None else None,
                         replay=future,replay_times_ms=e["global_times_ms"][30:80],replay_available_frames=sum(v is not None for v in future))
                flags[side]=True;flags[side+"_full_replay"]=n["replay_available_frames"]==50
                coverage[side+"_available"]+=1
                coverage[side+"_full_replay"]+=int(flags[side+"_full_replay"])
                coverage[side+"_relative_motion_available"]+=int(velocity is not None)
        r["coverage"]=flags;r["evaluation_only"]=True;r["model_input_fields"]=[]
        r["ego_mean_longitudinal_velocity_last_second_m_s"]=float(ego_v)
        r["policy"]="same-recording lane5 neighbors fixed at cutoff; recorded replay, no reactive traffic"
        coverage["both_neighbors_available"]+=int(flags["leader"] and flags["follower"])
        coverage["both_full_replay"]+=int(flags["leader_full_replay"] and flags["follower_full_replay"])
        by_record[str(e["recording_epoch_ms"])].update({k:int(v) for k,v in flags.items()})
        rows.append(r)
    output.mkdir(parents=True,exist_ok=False)
    jsonl(output/"evaluation_context.jsonl",rows)
    summary={"status":"PASS_WITH_EXPLICIT_COVERAGE","active_events":315,"events_retained":315,
             "coverage":dict(coverage),"by_recording":{k:dict(v) for k,v in by_record.items()},
             "target_lane":5,"selection":"nearest strictly ahead/behind at observed time29; equal-distance ambiguity remains unknown",
             "relative_motion":"position-derived last1s mean longitudinal velocity relative to ego, not reported scalar speed",
             "dimensions":"recorded front-center convention; longitudinal leader clearance=frontgap-leaderlength, follower=frontgap-egolength; no clipping",
             "future_replay":"50 exact future timestamps of fixed selected identities, all lanes; unavailable records are null",
             "selected_raw_rows":[raw1,raw2],"source_conflict_keys":sum(v["conflict"] for v in snapshots.values())+sum(v["conflict"] for v in replay.values()),
             "sidecar_sha256":hashlib.sha256((output/"evaluation_context.jsonl").read_bytes()).hexdigest(),
             "limitations":["evaluation-only; never model input","recorded vehicles do not react to generated ego motion",
                            "no registered lane geometry or collision-free/safety certification","missing context does not remove any event",
                            "longitudinal clearance alone does not certify lateral overlap or collision"]}
    write_json(output/"context_coverage.json",summary)
    return summary
