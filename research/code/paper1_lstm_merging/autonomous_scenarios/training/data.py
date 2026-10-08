"""experiment verified data views. No learner, inference or evaluation metrics."""

import csv

import hashlib

import json

from collections import Counter

from pathlib import Path

import numpy as np

PROTOCOL_SHA = "049cd8404b08b7b8d36d9be987923894f49cabd54ed875f09f08da8e4626e257"

DATASET_SHA = "821c087479141ff9d64fbd35378298c8a115ed7940b606984df80a4cfa91516d"

RECORDINGS = (1118846978900,1118847842000,1118848757000)

ROLE_MAP = {"train":"TRAIN","validation":"VALIDATION","outer_evaluation":"OUTER","embargo":"EMBARGO"}

INPUT_FEATURES = ("local_x_m","local_y_m_minus_local_y29_m","reported_v_vel_m_s","reported_v_acc_m_s2")

AXES = ("local_x_m","local_y_m")

def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def array_hash(value):
    a=np.ascontiguousarray(value)
    return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes()).hexdigest()

def write_json(path,obj):
    with Path(path).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.write("\n")

def jsonl(path,rows):
    with Path(path).open("x",encoding="utf-8",newline="\n") as f:
        for row in rows: f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def observed_prefix(observed):
    x=np.asarray(observed,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(30,4) or not np.isfinite(x).all():
        raise ValueError("Only finite observed prefixes (N,30,4) accepted")
    result=x.copy(); result[:,:,1]-=x[:,29:30,1]
    return result

def derive_targets(trajectory):
    x=np.asarray(trajectory,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(80,4) or not np.isfinite(x).all():
        raise ValueError("Expected finite validated trajectories (N,80,4)")
    p29=x[:,29,:2].copy(); future=x[:,30:80,:2].copy()
    return {"p29":p29,"future_absolute":future,"future_offsets":future-p29[:,None,:],
            "future_increments":np.diff(x[:,29:80,:2],axis=1),
            "factual_goal":(x[:,79,1]-x[:,69,1])/1.0}

def fold_indices(rows,fold,role):
    events=sorted((r for r in rows if int(r["fold"])==fold and ROLE_MAP[r["role"]]==role),key=lambda r:r["event_id"])
    return np.array([int(r["dataset_index"]) for r in events],dtype=np.int64),events

def check_disjoint(entries,rows):
    by_id={e["event_id"]:e for e in entries}; result={}
    for fold in (1,2,3):
        groups={r:[by_id[v["event_id"]] for v in rows if int(v["fold"])==fold and ROLE_MAP[v["role"]]==r] for r in ROLE_MAP.values()}
        checks={}
        for key in ("event_id","track_id","trajectory_sha256"):
            sets=[{e[key] for e in groups[r]} for r in ("TRAIN","VALIDATION","OUTER")]
            checks[key+"_overlap"]=sum(len(sets[a]&sets[b]) for a,b in ((0,1),(0,2),(1,2)))
        sets=[{(e["source_partition"],ref) for e in groups[r] for refs in e["source_row_numbers"] for ref in refs} for r in ("TRAIN","VALIDATION","OUTER")]
        checks["source_row_overlap"]=sum(len(sets[a]&sets[b]) for a,b in ((0,1),(0,2),(1,2)))
        if any(checks.values()): raise ValueError("Forbidden cross-role overlap")
        if any(e["recording_epoch_ms"]==RECORDINGS[fold-1] for r in ("TRAIN","VALIDATION") for e in groups[r]):
            raise ValueError("Outer recording entered development pool")
        result[str(fold)]={"counts":{r:len(v) for r,v in groups.items()},"checks":checks}
    return result

def ensure_new_output(output):
    if Path(output).exists(): raise FileExistsError("Refuse to overwrite any experiment output")