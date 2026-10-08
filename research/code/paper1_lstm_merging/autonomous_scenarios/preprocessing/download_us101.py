"""Fetch a prespecified US-101-only projection of the official NGSIM table.

Complete rows (all source columns) are retained.
A query partition contains whole vehicle IDs from exactly one frame-clock origin.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

DATASET = "8ect-6jqj"
BASE = "https://data.transportation.gov"
API = BASE + "/resource/" + DATASET
SITE = "us-101"
CLOCK_QUERY = (
    "select global_time-frame_id*100 as epoch_ms,count(*) as rows,"
    "count(distinct vehicle_id) as vehicles,min(vehicle_id) as vmin,"
    "max(vehicle_id) as vmax,min(global_time) as tmin,max(global_time) as tmax,"
    "min(frame_id) as fmin,max(frame_id) as fmax "
    "where location='us-101' group by epoch_ms order by epoch_ms limit 100"
)
EXPECTED_EPOCHS = (1118846978900, 1118847842000, 1118848757000)

def fetch(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                return response.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

def query_url(query, extension="json"):
    return API + "." + extension + "?" + urllib.parse.urlencode({"$query": query})

def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def dump_new(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")

def acquire(output, workers=3):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    meta_bytes = fetch(BASE + "/api/views/" + DATASET + ".json")
    metadata = json.loads(meta_bytes)
    (output / "source_metadata.json").write_bytes(meta_bytes)
    profile = json.loads(fetch(query_url(CLOCK_QUERY)))
    if tuple(int(r["epoch_ms"]) for r in profile) != EXPECTED_EPOCHS:
        raise ValueError("Official recording-clock profile changed; review identity before acquisition.")
    dump_new(output / "recording_profile.json", {"query": CLOCK_QUERY, "records": profile})
    columns = [c["fieldName"] for c in metadata["columns"] if not c["fieldName"].startswith(":")]
    required = {"location", "vehicle_id", "frame_id", "global_time", "total_frames",
                "local_x", "local_y", "lane_id", "v_vel", "v_acc"}
    if not required.issubset(columns):
        raise ValueError("Source schema missing required columns.")
    jobs = []
    for r in profile:
        epoch = int(r["epoch_ms"])
        for lower in range(0, int(r["vmax"]) + 1, 500):
            upper = lower + 500
            where = ("location='us-101' and global_time-frame_id*100=" + str(epoch) +
                     " and vehicle_id>=" + str(lower) + " and vehicle_id<" + str(upper))
            # No offset pagination: each partition contains complete source tracks.
            query = ("select " + ",".join(columns) + " where " + where +
                     " order by vehicle_id,frame_id,global_time limit 1000000")
            jobs.append((epoch, lower, upper, query))

    def download(job):
        epoch, lower, upper, query = job
        raw = fetch(query_url(query, "csv"))
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        names = [name.lower() for name in reader.fieldnames]
        if names != columns:
            raise ValueError("CSV header does not match metadata.")
        rows = sum(1 for _ in reader)
        if rows >= 1000000:
            raise ValueError("Partition may be truncated; reduce partition size.")
        name = str(epoch) + "_vehicles_" + str(lower) + "_" + str(upper) + ".csv.gz"
        path = output / name
        with path.open("xb") as handle:
            handle.write(gzip.compress(raw, compresslevel=6, mtime=0))
        print("Fetched", name, rows, "rows", flush=True)
        return {"path": name, "epoch_ms": epoch, "vehicle_id_min_inclusive": lower,
                "vehicle_id_max_exclusive": upper, "query": query, "url": query_url(query, "csv"),
                "rows": rows, "sha256": sha(path), "uncompressed_sha256": hashlib.sha256(raw).hexdigest()}

    parts = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in as_completed([pool.submit(download, job) for job in jobs]):
            parts.append(result.result())
    parts.sort(key=lambda r: r["path"])
    for r in profile:
        actual = sum(p["rows"] for p in parts if p["epoch_ms"] == int(r["epoch_ms"]))
        if actual != int(r["rows"]):
            raise ValueError("Downloaded row count does not reconcile to official recording count.")
    after = json.loads(fetch(BASE + "/api/views/" + DATASET + ".json"))
    if after.get("rowsUpdatedAt") != metadata.get("rowsUpdatedAt"):
        raise ValueError("Source changed during acquisition.")
    manifest = {"dataset_id": DATASET, "site": SITE, "source_url": API,
                "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_rows_updated_at": metadata.get("rowsUpdatedAt"),
                "columns": columns, "raw_row_count": sum(p["rows"] for p in parts),
                "recording_profile": profile, "metadata_sha256": sha(output / "source_metadata.json"),
                "recording_profile_sha256": sha(output / "recording_profile.json"),
                "partitions": parts}
    dump_new(output / "source_manifest.json", manifest)
    print("Complete source snapshot:", manifest["raw_row_count"], "rows", flush=True)
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New, non-existing raw snapshot directory")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    acquire(args.output, args.workers)

if __name__ == "__main__":
    main()
