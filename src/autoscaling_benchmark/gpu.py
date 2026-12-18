"""
The GPU inference workload type: an inference service's demand, the Triton
inference rate summed over its pods and models, against the replicas it ran.

`extract-gpu-collector` reads a diagnostics export bundle, unpacked, with the
GPU collector's tables in gpu/<table>.jsonl (one row per line, keyed by column
name), into the dataset layout `--data` reads:

    OUT/workloads/<name>.parquet   one row per workload, of workload_type "gpu"
    OUT/usage/<name>.parquet       demand and what the cluster ran, per minute

A workload is the controller of a GPU pod, the `owner` attribute ("Kind/Name")
on each of the pod's rows in gpu_object_transitions. It is read from any row,
since a pod created before the export has no `created` row. A ReplicaSet is
named for its deployment, without the pod-template hash, so a deployment's
pods across rollouts form one workload, named cluster/namespace/kind/name.

Demand is the inference rate (inferences a second) from Triton's cumulative
`inference_count`, summed over the workload's pods and models on a 1-minute
grid. Samples join to pods on (namespace, pod) = (namespace, object_name), and
each sample's rate is held over the interval it ends, so the sample interval
is the workload's `resolution_min`. The usage file also keeps what the cluster
ran, per minute: `recorded_ready_replicas` (pods from Ready=True until Ready
turns False or deletion starts) and `recorded_pending_replicas` (from
creation until PodScheduled=True). A pod without a `created` row was running
before the export, and ready from its start unless its first Ready row turns
it ready.

`compare` scores the `replicas_as_recorded` policy, the replicas the cluster
ran. A replica serves up to the per-replica throughput, by default the 95th
percentile of the recorded inference rate per ready replica; demand above
ready replicas times that throughput is unmet. Scores are shares of demand
left unmet over all minutes (`unmet_demand_pct`) and over the minutes at or
above the workload's 95th percentile of demand (`unmet_demand_at_peak_pct`),
and the average ready replicas.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import workloads
from .harness import WorkloadType
from .scoring import table as md_table


def _rows(bundle: Path, table: str) -> pd.DataFrame:
    with open(bundle / "gpu" / f"{table}.jsonl") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def _controller(owner: str) -> tuple[str, str]:
    kind, _, name = owner.partition("/")
    if kind == "ReplicaSet":
        return "deployment", name.rpartition("-")[0]
    return kind.lower(), name


def _demand(samples: pd.DataFrame) -> tuple[pd.Series, int]:
    """Inference rate per minute summed over the series in `samples`, and
    their sample interval in minutes."""
    parts, steps = [], []
    for _, s in samples.groupby(["namespace", "pod", "instance", "model", "version"]):
        s = s.sort_values("time")
        step = s.time.diff().dt.total_seconds().shift(-1).iloc[:-1]
        rate = s.inference_count.diff().shift(-1).iloc[:-1] / step
        steps += list(step / 60)
        for t0, n, r in zip(s.time.iloc[:-1], step / 60, rate):
            parts.append(pd.Series(r, index=pd.date_range(t0, periods=int(n), freq="1min")))
    demand = pd.concat(parts).groupby(level=0).sum()
    grid = pd.date_range(demand.index.min(), demand.index.max(), freq="1min")
    return demand.reindex(grid, fill_value=0.0), int(np.median(steps))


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


def extract(bundle: Path, out: Path, cluster: str, name: str) -> int:
    """Write OUT/workloads/<name>.parquet and OUT/usage/<name>.parquet."""
    pods = _rows(bundle, "gpu_object_transitions")
    pods = pods[pods.object_kind == "Pod"].assign(transitioned_at=lambda d: pd.to_datetime(d.transitioned_at))
    samples = _rows(bundle, "gpu_triton_samples").assign(time=lambda d: pd.to_datetime(d.time))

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

    table, usage = [], []
    for w, s in samples.dropna(subset=["workload"]).groupby("workload"):
        demand, resolution = _demand(s)
        u = _replicas(pods[pods.workload == w], demand.index).assign(demand=demand)
        usage.append(u.rename_axis("timestamp").reset_index().assign(trace=name, workload=w))
        table.append({"workload": w, "resolution_min": resolution})
    table = pd.DataFrame(table).assign(trace=name, workload_type="gpu")
    usage = pd.concat(usage, ignore_index=True)[
        ["trace", "workload", "timestamp", "demand", "recorded_ready_replicas", "recorded_pending_replicas"]
    ]
    for kind, df in (("workloads", table), ("usage", usage)):
        (out / kind).mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / kind / f"{name}.parquet", index=False)
    return len(table)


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
    demand = w.usage.demand.to_numpy(dtype=float)
    ready = w.recorded.ready_replicas.to_numpy(dtype=float)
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
    n = extract(args.bundle.expanduser(), args.out, args.cluster, args.name)
    print(f"{n} workloads; score with --data {args.out / 'usage' / (args.name + '.parquet')}")


def add_commands(sub) -> None:
    e = sub.add_parser(
        "extract-gpu-collector", help="Convert a diagnostics export's GPU collector tables (gpu/*.jsonl)"
    )
    e.add_argument("--bundle", required=True, type=Path, help="The unpacked export directory")
    e.add_argument("--cluster", required=True, help="Cluster name, the first part of each workload name")
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--name", default="gpu-collector", help="Name of the dataset files")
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
