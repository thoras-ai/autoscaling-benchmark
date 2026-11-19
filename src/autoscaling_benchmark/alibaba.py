"""
Alibaba cluster-trace-v2018 as benchmark input.

    python -m autoscaling_benchmark extract-alibaba \
        --trace-dir ~/alibaba-trace-v2018 --out results/alibaba-data --apps 40

The output directory is then a benchmark source (`--data`).

Selection: a seeded random sample of services (`app_du`) with at least
`--min-replicas` containers that are running from the start of the trace and
never stop. One service is one workload; its containers are its replicas.

Archive layout: one CSV of ~70 consecutive passes over all containers, each
pass ~1000 readings per container spread over the 8 days. Reading only the
first `--max-rows` rows therefore thins every container evenly (6 passes give
readings a median ~70s apart) instead of dropping containers.

Conversion:
- Each container's readings go on a `--slot-min` grid (default 1 minute)
  using the highest reading in each slot, carried forward over empty slots.
  Usage is the mean across the service's containers, as in the savings
  preview contract, held flat across each slot's minutes.
- CPU: cpu_util_percent is read as a percent of the container's CPU request
  (100 = 1 core in the request fields).
- Memory: mem_util_percent is read as a percent of the container's mem_size,
  which the trace normalizes to [0, 100] of a machine. MACHINE_MEMORY_GIB sets
  the scale; only the VPA memory floor and absolute cost depend on it.
- Memory limit = memory request (mem_size). CPU limit from cpu_limit.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

MACHINE_MEMORY_GIB = 512
TRACE_START = pd.Timestamp("2018-01-01T00:00:00Z")  # the trace's t=0 is undated
GIB = 1024**3


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def select_apps(meta_csv: Path, n: int, min_replicas: int, seed: int) -> dict:
    events = defaultdict(list)
    for cid, _mid, ts, app, status, cr, cl, ms in csv.reader(meta_csv.open()):
        events[cid].append((int(ts), app, status, int(cr), int(cl), float(ms)))
    by_app = defaultdict(list)
    for cid, ev in events.items():
        ev.sort()
        if ev[0][0] != 0 or any(e[2] != "started" for e in ev):
            continue
        _, app, _, cr, cl, ms = ev[-1]
        by_app[app].append({"id": cid, "cpu_request": cr, "cpu_limit": cl, "mem_size": ms})
    eligible = sorted(a for a, cs in by_app.items() if len(cs) >= min_replicas)
    picked = random.Random(seed).sample(eligible, min(n, len(eligible)))
    return {
        "eligible": len(eligible),
        "seed": seed,
        "min_replicas": min_replicas,
        "apps": {a: by_app[a] for a in sorted(picked)},
    }


def extract(
    trace_dir: Path, out: Path, n: int, min_replicas: int, seed: int, max_rows: int | None, slot_min: int
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sel = select_apps(trace_dir / "container_meta.csv", n, min_replicas, seed)
    sel["max_rows"], sel["slot_min"] = max_rows, slot_min
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    owner = {c["id"]: a for a, cs in sel["apps"].items() for c in cs}
    print(f"{len(sel['apps'])} of {sel['eligible']} eligible services, {len(owner)} containers")

    files = {a: (out / f"{a}.csv").open("w") for a in sel["apps"]}
    proc = subprocess.Popen(
        ["tar", "-xzOf", str(trace_dir / "container_usage.tar.gz")],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1 << 20,
    )
    kept = 0
    for i, line in enumerate(proc.stdout):
        cid = line[: line.find(",")]
        app = owner.get(cid)
        if app is not None:
            f = line.split(",", 5)  # container, machine, ts, cpu%, mem%, rest
            files[app].write(f"{cid},{f[2]},{f[3]},{f[4]}\n")
            kept += 1
        if i % 50_000_000 == 0:
            print(f"  {i:,} rows read, {kept:,} kept", flush=True)
        if max_rows and i + 1 >= max_rows:
            break
    proc.kill()
    proc.wait()
    for fh in files.values():
        fh.close()
    print(f"done: {kept:,} rows kept")


# ---------------------------------------------------------------------------
# cluster-trace-microservices-v2022: 13 days, one reading a minute per pod,
# CPU and memory utilization normalized to [0, 1], no requests or limits.
# ---------------------------------------------------------------------------

# Assumed per-pod request and limit, since the 2022 trace has none. The `sized`
# scenario rescales CPU to the service's own peak, so only memory depends on it.
V2022_CPU_REQUEST = 100  # 1 core, in the 2018 trace's units
V2022_MEMORY_GIB = 4


def extract_2022(trace_dir: Path, out: Path, n: int, min_replicas: int, seed: int, workers: int) -> None:
    """Pick services from the first file, then pull their rows from every
    MSMetricsUpdate_<i>.tar.gz in order, in the 2018 extract's format."""
    from concurrent.futures import ProcessPoolExecutor

    files = sorted(
        trace_dir.glob("MSMetricsUpdate_*.tar.gz"), key=lambda f: int(f.stem.split("_")[1].split(".")[0])
    )
    pods = defaultdict(set)
    with subprocess.Popen(["tar", "-xzOf", str(files[0])], stdout=subprocess.PIPE, text=True) as proc:
        next(proc.stdout)
        for line in proc.stdout:
            _, ms, pod, _ = line.split(",", 3)
            pods[ms].add(pod)
    eligible = sorted(ms for ms, p in pods.items() if len(p) >= min_replicas)
    picked = sorted(random.Random(seed).sample(eligible, min(n, len(eligible))))
    mem_size = V2022_MEMORY_GIB / MACHINE_MEMORY_GIB * 100
    meta = {"cpu_request": V2022_CPU_REQUEST, "cpu_limit": V2022_CPU_REQUEST, "mem_size": mem_size}
    sel = {
        "trace": "cluster-trace-microservices-v2022",
        "eligible": len(eligible),
        "seed": seed,
        "min_replicas": min_replicas,
        "slot_min": 1,
        "apps": {ms: [{"id": p, **meta} for p in sorted(pods[ms])] for ms in picked},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    print(f"{len(picked)} of {len(eligible)} eligible services, {len(files)} files", flush=True)

    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for k, _ in enumerate(
            pool.map(_extract_2022_file, files, [picked] * len(files), [parts] * len(files)), 1
        ):
            if k % 48 == 0:
                print(f"  {k}/{len(files)} files", flush=True)
    handles = {ms: (out / f"{ms}.csv").open("w") for ms in picked}
    for f in files:
        part = parts / f"{f.stem.split('.')[0]}.csv"
        for line in part.open():
            ms, rest = line.split(",", 1)
            handles[ms].write(rest)
        part.unlink()
    for h in handles.values():
        h.close()
    parts.rmdir()
    print("done", flush=True)


def _extract_2022_file(path: Path, services: list[str], parts: Path) -> None:
    tar = subprocess.Popen(["tar", "-xzOf", str(path)], stdout=subprocess.PIPE)
    grep = subprocess.Popen(
        ["grep", "-F", *[arg for ms in services for arg in ("-e", f",{ms},")]],
        stdin=tar.stdout,
        stdout=subprocess.PIPE,
        text=True,
    )
    tar.stdout.close()
    with (parts / f"{path.stem.split('.')[0]}.csv").open("w") as fh:
        for line in grep.stdout:
            ts, ms, pod, _node, cpu, mem = line.rstrip("\n").split(",")
            if not cpu or not mem:
                continue
            fh.write(f"{ms},{pod},{int(ts) // 1000},{float(cpu) * 100:.3f},{float(mem) * 100:.3f}\n")
    grep.wait()
    tar.wait()


# ---------------------------------------------------------------------------
# Google cluster data 2019 (cell a), pulled from BigQuery (google-trace-2019/
# bq.py, q1-q3.sql): 31 days, 5-minute windows. Usage is the per-instance peak
# in each window averaged across instances; CPU and memory are normalized to
# the largest machine. Written in the same extract format as the Alibaba data.
# ---------------------------------------------------------------------------

GOOGLE_CORES_PER_NCU = 100  # assumed size of the largest machine
GOOGLE_GIB_PER_NMU = 512


def extract_google_2019(trace_dir: Path, out: Path) -> None:
    usage = pd.read_csv(trace_dir / "usage.csv")
    req = pd.read_csv(trace_dir / "requests.csv").dropna()
    picked = [int(x) for x in (trace_dir / "picked.txt").read_text().split(",")]
    usage["t"] = (usage.start_time // 1e6 - 600).astype(int) // 300 * 300  # trace starts at 600 s
    w = usage.instances
    usage["cpu_w"], usage["mem_w"] = usage.cpu_max * w, usage.mem_max * w
    out.mkdir(parents=True, exist_ok=True)
    apps, replicas = {}, {}
    for cid in picked:
        u = usage[usage.collection_id == cid].groupby("t")[["cpu_w", "mem_w", "instances"]].sum()
        r = req[req.collection_id == cid]
        if u.empty or r.empty:
            continue
        cpu_req, mem_req = float(r.cpu_req.median()), float(r.mem_req.median())
        if cpu_req <= 0 or mem_req <= 0:
            continue
        name = f"g_{cid}"
        cpu_pct = u.cpu_w / u.instances / cpu_req * 100
        mem_pct = u.mem_w / u.instances / mem_req * 100
        pd.DataFrame({"cid": "all", "ts": u.index, "cpu": cpu_pct.round(3), "mem": mem_pct.round(3)}).to_csv(
            out / f"{name}.csv", header=False, index=False
        )
        apps[name] = [
            {
                "id": "all",
                "cpu_request": cpu_req * GOOGLE_CORES_PER_NCU * 100,
                "cpu_limit": cpu_req * GOOGLE_CORES_PER_NCU * 100,
                "mem_size": mem_req * GOOGLE_GIB_PER_NMU / MACHINE_MEMORY_GIB * 100,
            }
        ]
        replicas[name] = float(u.instances.median())
    sel = {"trace": "google-cluster-data-2019 cell a", "slot_min": 5, "apps": apps, "replicas": replicas}
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    print(f"{len(apps)} services written", flush=True)


# ---------------------------------------------------------------------------
# Loading (same shape as run._load)
# ---------------------------------------------------------------------------


def is_extract(path: str) -> bool:
    return Path(path).is_dir() and (Path(path) / "selection.json").exists()


def list_apps(data_dir: str) -> list[str]:
    sel = json.loads((Path(data_dir) / "selection.json").read_text())
    return list(sel["apps"])


def _pod_mean(frame: pd.DataFrame, churn: bool) -> pd.Series:
    """Mean across pods, each carried forward over its empty slots. With pod
    churn, a pod counts only until its last reading."""
    filled = frame.ffill()
    if churn:
        filled = filled.where(frame.notna().iloc[::-1].cummax().iloc[::-1])
    return filled.mean(axis=1)


def trace_name(data_dir: str) -> str:
    sel = json.loads((Path(data_dir) / "selection.json").read_text())
    return sel.get("trace", "cluster-trace-v2018")


def load(data_dir: str, app: str) -> tuple[pd.DataFrame, dict]:
    d = Path(data_dir)
    sel = json.loads((d / "selection.json").read_text())
    containers = sel["apps"][app]
    slot_min = sel.get("slot_min", 1)
    meta = {c["id"]: c for c in containers}
    template = containers[0]  # 2022 trace: pods come and go, all share the assumed request
    raw = pd.read_csv(d / f"{app}.csv", names=["cid", "ts", "cpu", "mem"])
    if "trace" in sel:  # 2022 and Google data: usage can exceed the request; drop only bad rows
        raw = raw[(raw.cpu >= 0) & (raw.mem >= 0)]
    else:  # 2018 trace: out-of-range values mark invalid readings
        raw = raw[(raw.cpu.between(0, 100 * 10)) & (raw.mem.between(0, 100))]
    raw["slot"] = (raw.ts // (slot_min * 60)).astype(int)

    cpu_req = np.median([c["cpu_request"] for c in containers]) / 100
    cpu_lim = np.median([c["cpu_limit"] for c in containers]) / 100
    mem_req = np.median([c["mem_size"] for c in containers]) / 100 * MACHINE_MEMORY_GIB * GIB

    cpu_size = raw.cid.map({c: m["cpu_request"] for c, m in meta.items()}).fillna(template["cpu_request"])
    mem_size = raw.cid.map({c: m["mem_size"] for c, m in meta.items()}).fillna(template["mem_size"])
    raw["cpu_cores"] = raw.cpu / 100 * cpu_size / 100
    raw["mem_bytes"] = raw.mem / 100 * mem_size / 100 * MACHINE_MEMORY_GIB * GIB

    slots = range(int(raw.slot.min()), int(raw.slot.max()) + 1)
    per = raw.groupby(["cid", "slot"])[["cpu_cores", "mem_bytes"]].max()
    churn = sel.get("trace") == "cluster-trace-microservices-v2022"
    cpu = _pod_mean(per["cpu_cores"].unstack(0).reindex(slots), churn)
    mem = _pod_mean(per["mem_bytes"].unstack(0).reindex(slots), churn)

    idx = TRACE_START + pd.to_timedelta(np.asarray(slots) * slot_min, unit="min")
    slot_df = pd.DataFrame({"cpu": cpu.to_numpy(), "memory": mem.to_numpy()}, index=idx)
    full = pd.date_range(idx[0], idx[-1] + pd.Timedelta(minutes=slot_min - 1), freq="1min")
    df = slot_df.reindex(full).ffill()
    df.index.name = "timestamp"
    ctx = {
        "cpu_request": cpu_req,
        "memory_request": mem_req,
        "cpu_limit": cpu_lim,
        "memory_limit": mem_req,
        "replicas": float(sel.get("replicas", {}).get(app, len(containers))),
        "slot_min": slot_min,
    }
    return df.dropna(), ctx
