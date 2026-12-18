"""
The GPU inference workload type: an inference service's demand, the Triton
inference rate summed over its pods and models, against the replicas it ran.

`extract-gpu-collector` reads a diagnostics export bundle, as the api-server
wrote it (a zip) or unpacked, with the GPU collector's tables in
gpu/<table>.jsonl (one row per line, keyed by column name), into the dataset
layout `--data` reads:

    OUT/workloads/<name>.parquet   one row per workload, of workload_type "gpu"
    OUT/usage/<name>.parquet       demand and what the cluster ran, per minute
    OUT/skipped/<name>.csv         the workloads left out, and why

It refuses, writing nothing, an export it can't trust: one without
manifest.json (the export stopped before its last file), without gpu/ (GPU
collection off), with gpu/error.txt (the GPU database unreadable), with a
gpu/ file the manifest marks as failed, or exported without include-metrics
over more than an hour, which leaves DCGM and Triton samples for the last
hour only. The last is read from the manifest's options, not from the span of
the samples, so a quiet cluster is not refused.

A workload is the controller of a GPU pod, the `owner` attribute ("Kind/Name")
on each of the pod's rows in gpu_object_transitions. It is read from any row,
since a pod created before the export has no `created` row. A ReplicaSet is
named for its deployment, without the pod-template hash, so a deployment's
pods across rollouts form one workload, named cluster/namespace/kind/name.

Demand is the inference rate (inferences a second) from Triton's cumulative
`inference_count`, summed over the workload's pods and models on a 1-minute
grid. Samples join to pods on (namespace, pod) = (namespace, object_name), and
each sample's rate is held over the interval it ends, so the sample interval
is the workload's `resolution_min`. A decrease in a counter is a reset, after
which the counter holds what it counted since. Triton's failed requests are
kept per minute (`recorded_request_failures`) and in all
(`recorded_failures`).

`inference_count` is served demand, which understates what was asked of an
under-provisioned service. A minute whose queue time per request (the
increase in `queue_duration_us` over that in `request_success`) is above
`--underprovisioned-queue-ms` is flagged `underprovisioned`, and the
workload's count of them is `underprovisioned_min`.

Minutes the collector didn't sample are gaps, not zero demand: demand is
empty in them and `gap_pct` counts them. They are the minutes up to each
collection pass whose `dcgm` or `triton` run in gpu_collection_runs errored or
is missing, or whose `storage` run found the store over its cap (detail
"paused: ..."). Passes are missing only between the first and last recorded.

The usage file also keeps what the cluster ran, per minute:
`recorded_ready_replicas` (pods from Ready=True until Ready turns False or
deletion starts) and `recorded_pending_replicas` (from creation until
PodScheduled=True). A pod without a `created` row was running before the
export, and ready from its start unless its first Ready row turns it ready.

Skipped, with the reason in the skipped file: a workload with no Triton
samples (served by something else), with no `request/nvidia.com/gpu`, with
under `--min-days` of samples, or with over 5% of its window in gaps; and a
pod with Triton samples but no transition rows in the export's range, whose
owner is then unknown.

`compare` scores the `replicas_as_recorded` policy, the replicas the cluster
ran, over the minutes outside gaps. A replica serves up to the per-replica
throughput, by default the 95th percentile of the recorded inference rate
per ready replica; demand above ready replicas times that throughput is
unmet. Scores are shares of demand left unmet over all minutes
(`unmet_demand_pct`) and over the minutes at or above the workload's 95th
percentile of demand (`unmet_demand_at_peak_pct`), and the average ready
replicas.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from . import workloads
from .harness import WorkloadType
from .scoring import table as md_table

# per-minute column -> Triton counter: the inference rate a second, and what
# was counted in the minute
COUNTERS = {
    "demand": "inference_count",
    "queue_us": "queue_duration_us",
    "requests": "request_success",
    "failures": "request_failure",
}
MAX_GAP = 0.05  # share of a workload's window in collection gaps above which it is skipped
QUEUE_MS = 100.0  # queue time per request above which a minute counts as under-provisioned
SERIES = ["namespace", "pod", "instance", "model", "version"]
SAMPLES_WITHOUT_METRICS = pd.Timedelta("1h")  # DCGM and Triton history without include-metrics


class _Bundle:
    """A diagnostics export as the api-server wrote it, a zip, or unpacked."""

    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path) if path.is_file() else None
        self.path = path
        if self.zip:
            self.names = {n for n in self.zip.namelist() if not n.endswith("/")}
        else:
            self.names = {f.relative_to(path).as_posix() for f in path.rglob("*") if f.is_file()}

    def open(self, name: str) -> IO[str]:
        if self.zip:
            return io.TextIOWrapper(self.zip.open(name), encoding="utf-8")
        return open(self.path / name, encoding="utf-8")


def _refusal(bundle: _Bundle) -> str | None:
    """Why the export can't be trusted, or None."""
    if "manifest.json" not in bundle.names:
        return "no manifest.json: the export did not finish"
    if not any(n.startswith("gpu/") for n in bundle.names):
        return "no gpu/ directory: GPU collection was off or never ran"
    if "gpu/error.txt" in bundle.names:
        with bundle.open("gpu/error.txt") as f:
            return f"gpu/error.txt: the GPU database could not be read ({f.read().strip()})"
    with bundle.open("manifest.json") as f:
        manifest = json.load(f)
    for file in manifest.get("files", []):
        if file["name"].startswith("gpu/") and file.get("status") == "error":
            return f"{file['name']} did not export: {file.get('error', '')}"
    o = manifest["options"]
    span = pd.Timestamp(o["end"]) - pd.Timestamp(o["start"])
    if not o.get("includeMetrics") and span > SAMPLES_WITHOUT_METRICS:
        return (
            f"exported without include-metrics over {span}: its DCGM and Triton samples cover only "
            "the last hour; export again with include-metrics"
        )
    return None


def _rows(bundle: _Bundle, table: str) -> pd.DataFrame:
    with bundle.open(f"gpu/{table}.jsonl") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def _controller(owner: str) -> tuple[str, str]:
    kind, _, name = owner.partition("/")
    if kind == "ReplicaSet":
        return "deployment", name.rpartition("-")[0]
    return kind.lower(), name


def _increase(counter: pd.Series) -> pd.Series:
    """A cumulative counter's increase over each interval. A decrease is a
    reset, after which the counter holds what it counted since."""
    d = counter.diff()
    return d.where(d >= 0, counter)


def _demand(samples: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Per minute, summed over the series in `samples`: the inference rate
    (`demand`) and the queue time, successful and failed requests counted in
    the minute; and the series' sample interval in minutes."""
    parts, steps = [], []
    for _, s in samples.groupby(SERIES):
        s = s.sort_values("time")
        minutes = (s.time.diff().dt.total_seconds() / 60).shift(-1).iloc[:-1]
        added = pd.DataFrame({c: _increase(s[c]).shift(-1).iloc[:-1] for c in COUNTERS.values()})
        per_minute = added.div(minutes, axis=0)
        per_minute["inference_count"] /= 60
        steps += list(minutes)
        n = minutes.to_numpy(dtype=int)
        offset = np.arange(n.sum()) - np.repeat(n.cumsum() - n, n)
        index = pd.DatetimeIndex(np.repeat(s.time.iloc[:-1], n)) + pd.to_timedelta(offset, "min")
        parts.append(pd.DataFrame(np.repeat(per_minute.to_numpy(), n, axis=0), index, per_minute.columns))
    counts = pd.concat(parts).groupby(level=0).sum().rename(columns={v: k for k, v in COUNTERS.items()})
    grid = pd.date_range(counts.index.min(), counts.index.max(), freq="1min")
    return counts.reindex(grid, fill_value=0.0), int(np.median(steps))


def _gaps(runs: pd.DataFrame, every_min: float) -> pd.DatetimeIndex:
    """Minutes the collector didn't sample: those up to each pass whose DCGM
    or Triton run errored or is missing, or that found the store over its
    cap. Passes are missing only between the first and last recorded."""
    gaps = pd.DatetimeIndex([], tz="UTC")
    if runs.empty or not every_min > 0:
        return gaps
    every = pd.Timedelta(minutes=round(every_min))
    runs = runs[runs.source.isin(["dcgm", "triton", "storage"])]
    runs = runs.assign(tick=pd.to_datetime(runs.started_at, utc=True).dt.floor(every))
    paused = runs.detail.str.startswith("paused:")
    sampled = [set(runs.tick[(runs.source == s) & (runs.error == "") & ~paused]) for s in ("dcgm", "triton")]
    over_cap = set(runs.tick[paused])
    for t in pd.date_range(runs.tick.min(), runs.tick.max(), freq=every):
        if t in over_cap or not all(t in s for s in sampled):
            gaps = gaps.append(pd.date_range(t - every, t, freq="1min", inclusive="left"))
    return gaps


def _replicas(pods: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Ready and pending pods per minute of `grid`."""
    ready, pending = np.zeros(len(grid), int), np.zeros(len(grid), int)

    def add(counts, since, until):
        a, b = grid.searchsorted(since), grid.searchsorted(until) if until is not None else len(grid)
        counts[a:b] += 1

    for _, rows in pods.sort_values("transitioned_at").groupby("object_uid"):
        ready_since = pending_since = None
        if not (rows.transition == "created").any():  # running before the export
            first = rows[rows.condition_type == "Ready"].status.head(1).tolist()
            ready_since = None if first == ["True"] else grid[0]
        for r in rows.itertuples():
            at, cond = r.transitioned_at, (r.condition_type, r.status)
            if r.transition == "created":
                pending_since = at
            elif cond == ("PodScheduled", "True") and pending_since is not None:
                add(pending, pending_since, at)
                pending_since = None
            elif cond == ("Ready", "True") and ready_since is None:
                ready_since = at
            elif (cond == ("Ready", "False") or r.transition == "deleting") and ready_since is not None:
                add(ready, ready_since, at)
                ready_since = None
        if ready_since is not None:
            add(ready, ready_since, None)
        if pending_since is not None:
            add(pending, pending_since, None)
    return pd.DataFrame({"recorded_ready_replicas": ready, "recorded_pending_replicas": pending}, index=grid)


def extract(
    bundle: Path, out: Path, cluster: str, name: str, min_days: float = 0.0, queue_ms: float = QUEUE_MS
) -> tuple[int, list[tuple[str, str]]]:
    """Write OUT/workloads/<name>.parquet, OUT/usage/<name>.parquet and
    OUT/skipped/<name>.csv, the (workload, reason) pairs also returned.
    Writes nothing when no workload could be read."""
    bundle = _Bundle(bundle)
    if why := _refusal(bundle):
        raise SystemExit(f"{bundle.path}: {why}")
    pods = _rows(bundle, "gpu_object_transitions")
    pods = pods[pods.object_kind == "Pod"].assign(transitioned_at=lambda d: pd.to_datetime(d.transitioned_at))
    samples = _rows(bundle, "gpu_triton_samples")
    if samples.empty:
        samples = pd.DataFrame(columns=[*SERIES, "time", *COUNTERS.values()])
    samples = samples.assign(time=lambda d: pd.to_datetime(d.time))

    def workload(ns: str, owner: str | None) -> str | None:
        if not owner:
            return None
        kind, n = _controller(owner)
        return f"{cluster}/{ns}/{kind}/{n}"

    owners = pods.groupby(["namespace", "object_name", "object_uid"]).attributes.agg(
        lambda a: next((x["owner"] for x in a if x.get("owner")), None)
    )
    by_uid = {uid: workload(ns, o) for (ns, _, uid), o in owners.items()}
    by_pod = {(ns, pod): workload(ns, o) for (ns, pod, _), o in owners.items()}
    pods = pods.assign(workload=pods.object_uid.map(by_uid))
    samples = samples.assign(workload=[by_pod.get(k) for k in zip(samples.namespace, samples.pod)])
    gpus = (
        pods.attributes.map(lambda a: float(a.get("request/nvidia.com/gpu") or 0))
        .groupby(pods.workload)
        .max()
    )

    skipped = [(w, "no Triton samples") for w in sorted(set(gpus.index) - set(samples.workload.dropna()))]
    orphans = samples[samples.workload.isna()][["namespace", "pod"]].drop_duplicates()
    skipped += [(f"{cluster}/{ns}/pod/{pod}", "no owner in export range") for ns, pod in orphans.values]

    every = samples.groupby(SERIES).time.diff().dt.total_seconds().median() / 60
    gaps = _gaps(_rows(bundle, "gpu_collection_runs"), every)

    table, usage = [], []
    for w, s in samples.dropna(subset=["workload"]).groupby("workload"):
        if not gpus.get(w, 0) > 0:
            skipped.append((w, "no GPU request"))
            continue
        counts, resolution = _demand(s)
        gap = counts.index.isin(gaps.tz_convert(counts.index.tz))
        if counts.demand[~gap].size < min_days * 1440:
            skipped.append((w, f"under {min_days:g}d of samples"))
            continue
        if gap.mean() > MAX_GAP:
            skipped.append((w, f"{gap.mean():.0%} of its window in collection gaps"))
            continue
        counts.loc[gap, ["demand", "queue_us", "requests", "failures"]] = np.nan
        underprovisioned = counts.queue_us / counts.requests > queue_ms * 1000
        u = _replicas(pods[pods.workload == w], counts.index).assign(
            demand=counts.demand, underprovisioned=underprovisioned, recorded_request_failures=counts.failures
        )
        usage.append(u.rename_axis("timestamp").reset_index().assign(trace=name, workload=w))
        table.append(
            {
                "workload": w,
                "resolution_min": resolution,
                "gap_pct": gap.mean(),
                "underprovisioned_min": int(underprovisioned.sum()),
                "recorded_failures": counts.failures.sum(),
            }
        )
    skipped.sort()
    if not table:
        return 0, skipped
    table = pd.DataFrame(table).assign(trace=name, workload_type="gpu")
    usage = pd.concat(usage, ignore_index=True)[
        [
            "trace",
            "workload",
            "timestamp",
            "demand",
            "underprovisioned",
            "recorded_ready_replicas",
            "recorded_pending_replicas",
            "recorded_request_failures",
        ]
    ]
    for kind, df in (("workloads", table), ("usage", usage)):
        (out / kind).mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / kind / f"{name}.parquet", index=False)
    (out / "skipped").mkdir(exist_ok=True)
    pd.DataFrame(skipped, columns=["workload", "reason"]).to_csv(out / "skipped" / f"{name}.csv", index=False)
    return len(table), skipped


@dataclass
class Workload:
    name: str
    usage: pd.DataFrame  # 1-minute index; demand in inferences a second
    resolution_min: int
    recorded: pd.DataFrame  # ready_replicas and pending_replicas, per minute

    def series(self, metric: str) -> pd.DataFrame:
        """One metric as the forecaster expects it: a `target` column."""
        return self.usage[[metric]].dropna().rename(columns={metric: "target"})


def load(source: str, name: str) -> Workload | None:
    table, usage = workloads._dataset(source)
    u = usage[usage.workload == name].set_index("timestamp")
    if u.empty:
        return None
    recorded = u.filter(like="recorded_").rename(columns=lambda c: c.removeprefix("recorded_"))
    return Workload(name, u[["demand"]], int(table.loc[name, "resolution_min"]), recorded)


def compare(w: Workload, out: Path, **_) -> list[dict]:
    sampled = w.usage.demand.notna()
    demand = w.usage.demand[sampled].to_numpy(dtype=float)
    ready = w.recorded.ready_replicas[sampled].to_numpy(dtype=float)
    serving = ready > 0
    throughput = float(np.percentile(demand[serving] / ready[serving], 95))
    unmet = np.maximum(demand - ready * throughput, 0.0)
    peak = demand >= np.percentile(demand, 95)
    return [
        {
            "workload": w.name,
            "policy": "replicas_as_recorded",
            "days": len(demand) / 1440,
            "per_replica_throughput": throughput,
            "unmet_demand_pct": unmet.sum() / demand.sum(),
            "unmet_demand_at_peak_pct": unmet[peak].sum() / demand[peak].sum(),
            "avg_replicas": ready.mean(),
        }
    ]


def compare_summary(df: pd.DataFrame, skipped: list, args) -> str:
    g = df.groupby("policy", sort=False)
    summary = pd.DataFrame(
        {
            "workloads": g.workload.nunique(),
            "unmet demand": g.unmet_demand_pct.mean().map("{:.1%}".format),
            "unmet demand at peak": g.unmet_demand_at_peak_pct.mean().map("{:.1%}".format),
            "avg replicas": g.avg_replicas.mean().map("{:.2f}".format),
        }
    ).reset_index()
    text = f"# Benchmark: {workloads.describe(args.data)}, GPU\n\n" + md_table(summary)
    return text + f"\n{df.workload.nunique()} workloads scored (all days), {len(skipped)} skipped.\n"


def cmd_extract_gpu_collector(args):
    n, skipped = extract(
        args.bundle.expanduser(),
        args.out,
        args.cluster,
        args.name,
        args.min_days,
        args.underprovisioned_queue_ms,
    )
    for name, reason in skipped:
        print(f"{name}: skipped ({reason})")
    if not n:
        raise SystemExit(f"{args.bundle}: no workload could be read")
    print(f"{n} workloads; score with --data {args.out / 'usage' / (args.name + '.parquet')}")


def add_commands(sub) -> None:
    e = sub.add_parser(
        "extract-gpu-collector", help="Convert a diagnostics export's GPU collector tables (gpu/*.jsonl)"
    )
    e.add_argument("--bundle", required=True, type=Path, help="The export, as a zip or unpacked")
    e.add_argument("--cluster", required=True, help="Cluster name, the first part of each workload name")
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--name", default="gpu-collector", help="Name of the dataset files")
    e.add_argument(
        "--min-days", type=float, default=0.0, help="Skip workloads with fewer days of samples than this"
    )
    e.add_argument(
        "--underprovisioned-queue-ms",
        type=float,
        default=QUEUE_MS,
        help="Queue time per request above which a minute's demand is served demand only",
    )
    e.set_defaults(fn=cmd_extract_gpu_collector)


TYPE = WorkloadType(
    name="gpu",
    metrics=("demand",),
    load=load,
    unloadable="no Triton samples",
    comparisons={"compare": compare},
    summaries={"compare": compare_summary},
    add_commands=add_commands,
)
