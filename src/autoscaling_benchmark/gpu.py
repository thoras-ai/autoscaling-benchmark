"""
The GPU inference workload type: an inference service's demand, the Triton
inference rate summed over its pods and models, against the replicas it ran.

`extract-gpu-collector` reads a diagnostics export bundle, as the api-server
wrote it (a zip) or unpacked, with the GPU collector's tables in
gpu/<table>.jsonl (one row per line, keyed by column name), into the dataset
layout `--data` reads:

    OUT/workloads/<name>.parquet   one row per workload, of workload_type "gpu"
    OUT/usage/<name>.parquet       demand and what the cluster ran, per minute
    OUT/fleet/<name>.json          the GPU fleet facts the cluster recorded
    OUT/nodes/<name>.parquet       each workload's GPU nodes and share, per minute billed or serving
    OUT/skipped/<name>.csv         the workloads left out, and why

It refuses, writing nothing, an export it can't trust: one without
manifest.json (the export stopped before its last file), without gpu/ (GPU
collection off), with gpu/error.txt (the GPU database unreadable), with a
gpu/ file the manifest marks as failed, or exported without include-metrics
over more than an hour, which leaves DCGM and Triton samples for the last
hour only. The last is read from the manifest's options, not from the span of
the samples, so a quiet cluster is not refused. It also refuses Triton samples
not stamped on whole minutes, as a collection interval that isn't whole
minutes leaves them.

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
which the counter holds what it counted since; a null sample leaves the
intervals to and from it unknown.

`inference_count` is served demand, which understates what was asked of an
under-provisioned service. A minute whose queue time per request (the
increase in `queue_duration_us` over that in `request_success`) is above
`--underprovisioned-queue-ms` is flagged `underprovisioned`, and the
workload's count of them is `underprovisioned_min`.

Minutes the collector didn't sample are gaps, not zero demand: demand is
empty in them and `gap_pct` counts them. They are the minutes up to each
collection pass whose `triton` run in gpu_collection_runs errored or is
missing, or whose `storage` run found the store over its cap (detail
"paused: ..."), and the intervals to and from a null `inference_count`.
Passes are missing only between the first and last recorded.

The usage file also keeps what the cluster ran, per minute:
`recorded_ready_replicas` (pods from Ready=True until Ready turns False,
deletion starts or, without a `deleting` row, the pod is deleted) and
`recorded_pending_replicas` (from creation until PodScheduled=True or
deletion). A pod without a `created` row was running before the export, and
ready from its start unless its first Ready row turns it ready.

Skipped, with the reason in the skipped file: a workload with no Triton
samples (served by something else), with no `request/nvidia.com/gpu`, with
under `--min-days` of samples (default one), or with over 5% of its window in gaps; and a
pod with Triton samples but no transition rows in the export's range, whose
owner is then unknown.

GPU nodes follow GPU-DEV.md's stages, Scaled → Launched → Registered →
Initialized → Serving: Launched, Registered and Initialized are the
NodeClaim's conditions turning True (its Ready where Initialized is missing),
and Serving is the first GPU pod on its node turning Ready. A node is billed
from Launched until its NodeClaim is deleted. A pod is on a NodeClaim's node
by name while both exist, so a name a later NodeClaim reuses is another node.
Each minute a node is billed, a workload's share of it is the GPUs its pods
on it hold over those all pods on it hold; a minute with no pod on it goes
to the workloads last on it, or before any, to the first. A NodeClaim's node
pool, instance type and capacity type are read from its transition rows. Per
minute, the usage file also keeps the workload's share of GPU nodes billed,
`recorded_gpu_nodes/<pool>/<instance type>`, and `recorded_node_launches`;
for the node pools the workload's pods ran on,
`recorded_insufficient_capacity/<pool>/<instance type>`, the
InsufficientCapacityError Events on their NodeClaims, the only refusals the
simulated fleet meets; for the workload's pods,
`recorded_failed_scheduling` (FailedScheduling Events mentioning
`nvidia.com/`), `recorded_fallback_replicas` (ready replicas on a node pool
weighted below the preferred one, by the NodePool generation in effect) and
`recorded_failures` (Triton request failures). Events are aggregated, so
each one's count is spread over its first to last sighting. The preferred
pool is the highest-weighted pool that any GPU NodeClaim came from.

The fleet file holds, per source: the GPU request per replica of each
workload; GPU capacity per instance type, from Node rows only, counting
time-sliced slots (a NodeClaim shows 1 before the device plugin registers);
each NodePool generation's weight, allowed instance types and when it was in
effect; each NodeClaim's pool, instance type, capacity type, lead time from
its creation to each stage, node scale-down delay (its last GPU pod deleted
to its deletion, the effect of Karpenter `consolidateAfter`), creation and
deletion; and pod start times, PodScheduled to Ready (created to Ready
without PodScheduled), so that a wait for a node is not counted in them,
with when the pod turned Ready.

`compare` scores the `replicas_as_recorded` policy, the replicas the cluster
ran, over the minutes outside gaps. A replica serves up to the per-replica throughput, by default the 95th
percentile of the recorded inference rate per ready replica; demand above
ready replicas times that throughput is unmet. Scores are shares of demand
left unmet over all minutes (`unmet_demand_pct`) and over the minutes at or
above the workload's 95th percentile of demand (`unmet_demand_at_peak_pct`),
and the average ready replicas. It also scores minutes with replicas pending (`short_of_capacity_min`), those
while a launch was refused for capacity (`insufficient_capacity_min`),
minutes with a replica on fallback (`fallback_min`), `node_launches`,
`avg_gpu_nodes` billed and the `recorded_failures`; the node scores are 0
on a source that recorded no GPU NodeClaims. Recovery time runs from the
first unserved minute at or after a capacity error (a launch refused for
capacity, as recorded or as the policy met it) to the first minute serving
full demand again; `recovery_p50_min` and `recovery_p90_min` are its median
and 90th percentile, empty without such an episode. `underprovisioned_min`,
on `replicas_as_recorded` only, counts the minutes flagged by queue time,
where unmet demand is a lower bound.

Every workload is also costed at GPU node prices on its share of the nodes
(`fleet_scores`), a simulated node being the workload's alone:
`cost_per_year`, `idle_gpu_hours`, the `cloud` its nodes ran on and
`spot_or_reserved_nodes`, all priced on-demand, and 0 on no cloud without
billed GPU nodes. Prices are the
bundled gpu_prices.json (EC2 on-demand, us-east-1, as the Thoras product
prices nodes), with any `--gpu-prices` file's instance types in their place;
a workload on an unpriced instance type is skipped.

`compare` also scores `hpa_inference` (`--policies` picks the policies), an
HPA/KEDA-style scaler on inference rate per replica (`HPA`), on a GPU fleet
simulated minute by minute over the recording's grid (`_Fleet`). It starts
from the nodes billed and the replicas ready in the first minute. Each
minute the scaler sets the replicas, seeing a sample's rate from the minute
it is taken, not over the interval it is held for; a new one goes on a node with a free
slot, running before launching and the highest-weight pool first, and the
rest launch nodes in the highest-weight pool with an instance type that
fits. A launch in a pool is refused in any minute the recording shows a
capacity error on that pool, and tried in the next pool by weight; refused
everywhere, it is retried the next minute. A node is billed from Launched
and takes replicas from Initialized, at the minutes after launch of a
recorded NodeClaim of that instance type (of any type below 5), drawn with
`--seed`; a replica then serves after a drawn recorded pod start time. A
node without replicas is removed after the node scale-down delay, the
recorded median unless `--node-scale-down-delay-min` is given. The fleet is
kept in the recording's shape and scored by the same function; its nodes
per minute, billed or serving, are written to OUT/nodes/<workload>.parquet.
The per-replica throughput comes from `--per-replica-throughput-file`, else
`--per-replica-throughput`, else the estimate, with the recorded queue time
per request (`queue_ms_per_request`) beside it.

The summary gives each policy's scores, and each workload's, against
`replicas_as_recorded`: cost per year as a change from it on the same
workloads, beside unmet demand, minutes short of capacity and on fallback,
idle GPU-hours and recovery times. Policies are taken from the rows, so a new
one needs no change here. compare.json keeps the same figures, unformatted,
under "summary".

`thoras` (`Thoras`) replays Thoras horizontal autoscaling over that HPA on
the same simulated fleet, from the demand forecasts `forecast` stores per
mode and forecast_blocks. It is scored by default when OUT holds forecasts,
and refused without them unless `--baselines-only`.

With `--tune-days`, every policy is scored on the days after the cutoff and
Thoras is tuned per workload and profile on the days before it, from the
fleet facts known by then (`compare`, `candidates`); the summary adds the savings estimate, each tuned profile's
cost per year against replicas_as_recorded beside its unmet demand at peak.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from . import forecasts, tuning, workloads
from .harness import Skip, WorkloadType
from .scoring import HOURS_PER_YEAR
from .scoring import table as md_table

# per-minute column -> Triton counter: the inference rate a second, and what
# was counted in the minute
COUNTERS = {
    "demand": "inference_count",
    "queue_us": "queue_duration_us",
    "requests": "request_success",
    "failures": "request_failure",
}
MIN_DAYS = 1.0  # as savings-preview extraction
MAX_GAP = 0.05  # share of a workload's window in collection gaps above which it is skipped
QUEUE_MS = 100.0  # queue time per request above which a minute counts as under-provisioned
SERIES = ["namespace", "pod", "instance", "model", "version"]
SAMPLES_WITHOUT_METRICS = pd.Timedelta(1, "h")  # DCGM and Triton history without include-metrics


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
    reset, after which the counter holds what it counted since. An interval
    to or from a null sample is unknown."""
    d = counter.diff()
    return d.mask(d < 0, counter)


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
    joined = pd.concat(parts)
    counts = joined.groupby(level=0).sum().mask(joined.isna().groupby(level=0).any())
    counts = counts.rename(columns={v: k for k, v in COUNTERS.items()})
    grid = pd.date_range(counts.index.min(), counts.index.max(), freq="1min")
    return counts.reindex(grid, fill_value=0.0), int(np.median(steps))


def _gaps(runs: pd.DataFrame, every_min: float) -> pd.DatetimeIndex:
    """Minutes the collector didn't sample: those up to each pass whose
    Triton run errored or is missing, or that found the store over its cap.
    Passes are missing only between the first and last recorded."""
    gaps = pd.DatetimeIndex([], tz="UTC")
    if runs.empty or not every_min > 0:
        return gaps
    every = pd.Timedelta(round(every_min), "min")
    runs = runs[runs.source.isin(["triton", "storage"])]
    runs = runs.assign(tick=pd.to_datetime(runs.started_at, utc=True, format="ISO8601").dt.floor(every))
    paused = runs.detail.str.startswith("paused:")
    sampled = set(runs.tick[(runs.source == "triton") & (runs.error == "") & ~paused])
    over_cap = set(runs.tick[paused])
    for t in pd.date_range(runs.tick.min(), runs.tick.max(), freq=every):
        if t in over_cap or t not in sampled:
            gaps = gaps.append(pd.date_range(t - every, t, freq="1min", inclusive="left"))
    return gaps


def _replicas(pods: pd.DataFrame, grid: pd.DatetimeIndex, on_fallback=None) -> pd.DataFrame:
    """Ready and pending pods per minute of `grid`, and the ready ones on a
    node pool below the preferred one: `on_fallback` maps a pod's UID to the
    minutes its node was on one."""
    ready, pending = np.zeros(len(grid), int), np.zeros(len(grid), int)
    fallback = np.zeros(len(grid), int)
    on_fallback = on_fallback or {}

    def add(counts, since, until):
        a, b = grid.searchsorted(since), grid.searchsorted(until) if until is not None else len(grid)
        counts[a:b] += 1

    def add_fallback(uid, since, until):
        if uid in on_fallback:
            span = np.zeros(len(grid), int)
            add(span, since, until)
            fallback[:] += span * on_fallback[uid]

    for uid, rows in pods.sort_values("transitioned_at").groupby("object_uid"):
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
            elif (
                cond == ("Ready", "False") or r.transition in ("deleting", "deleted")
            ) and ready_since is not None:
                add(ready, ready_since, at)
                add_fallback(uid, ready_since, at)
                ready_since = None
            if r.transition in ("deleting", "deleted") and pending_since is not None:
                add(pending, pending_since, at)
                pending_since = None
        if ready_since is not None:
            add(ready, ready_since, None)
            add_fallback(uid, ready_since, None)
        if pending_since is not None:
            add(pending, pending_since, None)
    return pd.DataFrame(
        {
            "recorded_ready_replicas": ready,
            "recorded_pending_replicas": pending,
            "recorded_fallback_replicas": fallback,
        },
        index=grid,
    )


STAGES = ("Launched", "Registered", "Initialized", "Serving")


def _time(rows: pd.DataFrame, transition: str, condition_type: str = "") -> pd.Timestamp | None:
    """When `rows` first show a transition, or a condition turning True."""
    hit = rows[(rows.transition == transition) & (rows.condition_type == condition_type)]
    if condition_type:
        hit = hit[hit.status == "True"]
    return hit.transitioned_at.min() if not hit.empty else None


def _attribute(rows: pd.DataFrame, key: str) -> str:
    """The latest non-empty value of an attribute on `rows`."""
    values = [a.get(key) for a in rows.sort_values("transitioned_at").attributes if a.get(key)]
    return str(values[-1]) if values else ""


def _nodeclaims(transitions: pd.DataFrame) -> pd.DataFrame:
    """One row per NodeClaim: its node pool, instance type, capacity type and
    node, and when it was created, reached each stage and was deleted."""
    claims = []
    for uid, rows in transitions[transitions.object_kind == "NodeClaim"].groupby("object_uid"):
        initialized = _time(rows, "condition", "Initialized")
        claims.append(
            {
                "uid": uid,
                "name": rows.object_name.iloc[0],
                **{
                    k: _attribute(rows, k)
                    for k in ("nodepool", "instance_type", "capacity_type", "node_name")
                },
                "created": _time(rows, "created"),
                "Launched": _time(rows, "condition", "Launched"),
                "Registered": _time(rows, "condition", "Registered"),
                "Initialized": initialized if initialized is not None else _time(rows, "condition", "Ready"),
                "deleted": _time(rows, "deleted") or _time(rows, "deleting"),
            }
        )
    columns = [
        "uid",
        "name",
        "nodepool",
        "instance_type",
        "capacity_type",
        "node_name",
        "created",
        "Launched",
        "Registered",
        "Initialized",
        "deleted",
    ]
    return pd.DataFrame(claims, columns=columns, dtype=object).set_index("uid")


def _nodepools(rows: pd.DataFrame) -> pd.DataFrame:
    """Each NodePool generation, its weight and allowed instance types, and
    the time it was in effect: from its first sighting until the next
    generation's, or the NodePool's deletion."""
    columns = ["name", "generation", "weight", "instance_types", "from", "until"]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    gens = []
    for _, g in rows.assign(
        first_seen_at=lambda d: pd.to_datetime(d.first_seen_at, format="ISO8601")
    ).groupby("object_uid"):
        g = g.sort_values("generation")
        for i, r in enumerate(g.itertuples()):
            until = (
                g.first_seen_at.iloc[i + 1]
                if i + 1 < len(g)
                else pd.to_datetime(r.deleted_at, format="ISO8601")
            )
            types = next(
                (
                    q["values"]
                    for q in r.spec.get("template", {}).get("spec", {}).get("requirements", [])
                    if q.get("key") == "node.kubernetes.io/instance-type" and q.get("operator") == "In"
                ),
                None,
            )
            weight = 0 if r.weight is None or pd.isna(r.weight) else int(r.weight)
            gens.append([r.name, int(r.generation), weight, types, r.first_seen_at, until])
    return pd.DataFrame(gens, columns=columns)


def _weights(pools: pd.DataFrame, names: set[str], grid: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Each named pool's weight per minute of `grid`, from the generation in
    effect: the latest seen by then, or the earliest before it was seen."""
    weights = {}
    for name in names:
        g = pools[pools.name == name].sort_values("from")
        w = np.zeros(len(grid), int)
        if not g.empty:
            w[:] = g.weight.iloc[0]
            for start, weight in zip(g["from"], g.weight):
                w[grid.searchsorted(start) :] = weight
        weights[name] = w
    return weights


def _spread(events: pd.DataFrame, grid: pd.DatetimeIndex) -> np.ndarray:
    """Each aggregated Event's count spread evenly over the minutes from its
    first to its last sighting."""
    out = pd.Series(0.0, index=grid)
    for first, last, count in zip(events.first_seen_at, events.last_seen_at, events["count"]):
        span = pd.date_range(first.floor("min"), last.floor("min"), freq="1min")
        out = out.add(pd.Series(count / len(span), index=span), fill_value=0.0).reindex(grid)
    return out.to_numpy()


def _on_node(pods: pd.DataFrame) -> pd.DataFrame:
    """Each pod's node, workload and GPUs held, and when it was on the node:
    from PodScheduled (its creation without one) until its deletion starts,
    None where that is outside the export; and when it first turned Ready and
    was deleted."""
    rows = []
    for uid, r in pods.groupby("object_uid"):
        since = _time(r, "condition", "PodScheduled")
        rows.append(
            {
                "uid": uid,
                "node": _attribute(r, "node_name"),
                "workload": r.workload.dropna().iloc[0] if r.workload.notna().any() else None,
                "gpus": float(_attribute(r, "request/nvidia.com/gpu") or 0),
                "since": _time(r, "created") if since is None else since,
                "until": _time(r, "deleting") or _time(r, "deleted"),
                "ready": _time(r, "condition", "Ready"),
                "deleted": _time(r, "deleted") or _time(r, "deleting"),
            }
        )
    columns = ["uid", "node", "workload", "gpus", "since", "until", "ready", "deleted"]
    return pd.DataFrame(rows, columns=columns, dtype=object)


def _life(claim) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """A NodeClaim's time under its node name: from its creation (Launched
    without one) until it is deleted, None where that is outside the export."""
    return (claim.created if claim.created is not None else claim.Launched), claim.deleted


def _span(grid: pd.DatetimeIndex, since, until) -> slice:
    return slice(
        grid.searchsorted(since) if since is not None else 0,
        grid.searchsorted(until) if until is not None else len(grid),
    )


def _later(a, b):
    return b if a is None else a if b is None else max(a, b)


def _earlier(a, b):
    return b if a is None else a if b is None else min(a, b)


def _shares(claims: pd.DataFrame, on_node: pd.DataFrame, grid: pd.DatetimeIndex) -> dict[str, dict]:
    """Per NodeClaim, each workload's share of it per minute of `grid` it is
    billed: the GPUs its pods on the node hold over those all pods on it hold.
    A pod is on a NodeClaim's node by name while both exist, so a name reused
    by a later NodeClaim is another node. A minute with no pod on the node
    goes to the workloads last on it, or before any, to the first."""
    out = {}
    for uid, c in zip(claims.index, claims.itertuples()):
        if not c.node_name or (minutes := _billed_minutes(c, grid)) is None:
            continue
        born, gone = _life(c)
        held = {}
        for p in on_node[on_node.node == c.node_name].itertuples():
            tenant = p.workload if p.workload is not None else p.uid
            span = _span(grid, _later(p.since, born), _earlier(p.until, gone))
            held.setdefault(tenant, np.zeros(len(grid)))[span] += p.gpus
        if not held:
            continue
        total = sum(held.values())
        billed = np.zeros(len(grid), bool)
        billed[minutes] = True
        shares = {}
        for tenant, gpus in held.items():
            share = pd.Series(np.where(total > 0, gpus / np.where(total > 0, total, 1), np.nan))
            share = share[billed].ffill().bfill().reindex(range(len(grid)), fill_value=0.0)
            shares[tenant] = share.fillna(0.0).to_numpy()
        out[uid] = shares
    return out


def _billed(claims: pd.DataFrame, shares: dict, workload: str, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """A workload's share of GPU nodes billed per minute of `grid`, from
    Launched until the NodeClaim is deleted (`_shares`), by node pool and
    instance type, and the nodes it shared launched in each minute."""
    launches = np.zeros(len(grid), int)
    columns = {"recorded_node_launches": launches}
    for uid, by in shares.items():
        if not by.get(workload, np.zeros(1)).any():
            continue
        c = claims.loc[uid]
        if c.Launched is not None and grid[0] <= c.Launched < grid[-1] + pd.Timedelta(1, "min"):
            launches[grid.searchsorted(c.Launched, side="right") - 1] += 1
        key = f"recorded_gpu_nodes/{c.nodepool}/{c.instance_type}"
        columns[key] = columns.get(key, 0.0) + by[workload]
    return pd.DataFrame(columns, index=grid)


def _billed_minutes(claim, grid: pd.DatetimeIndex) -> slice | None:
    """The minutes of `grid` a NodeClaim is billed, from Launched until it is
    deleted. One without a created row was launched before the export."""
    since = claim.Launched if claim.Launched is not None else (grid[0] if claim.created is None else None)
    if since is None:
        return None
    until = grid.searchsorted(claim.deleted) if claim.deleted is not None else len(grid)
    return slice(grid.searchsorted(since), until)


NODE_COLUMNS = [
    "timestamp",
    "node",
    "nodepool",
    "instance_type",
    "capacity_type",
    "billed",
    "serving",
    "share",
]


def _nodes(
    claims: pd.DataFrame, shares: dict, workload: str, pods: pd.DataFrame, grid: pd.DatetimeIndex
) -> pd.DataFrame:
    """A row per GPU node and minute of `grid` billed to the workload or
    serving it: billed with its share of the node (`_shares`), serving while
    one of its `pods` on the node (by the `node` column) is Ready."""
    parts = []
    for uid, by in shares.items():
        share = by.get(workload)
        if share is None or not share.any():
            continue
        c = claims.loc[uid]
        serving = np.zeros(len(grid), bool)
        life = _span(grid, *_life(c))
        serving[life] = (_replicas(pods[pods.node == c.node_name], grid).recorded_ready_replicas > 0)[life]
        keep = (share > 0) | serving
        parts.append(
            pd.DataFrame(
                {
                    "timestamp": grid[keep],
                    "node": c["name"],
                    "nodepool": c.nodepool,
                    "instance_type": c.instance_type,
                    "capacity_type": c.capacity_type,
                    "billed": share[keep] > 0,
                    "serving": serving[keep],
                    "share": share[keep],
                }
            )
        )
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=NODE_COLUMNS)


def _fleet(claims, pools, nodes, pods, on_node, workload_of) -> dict:
    """The recorded fleet facts of a source."""
    starts, requests = [], {}
    for uid, rows in pods.groupby("object_uid"):
        w = workload_of.get(uid)
        created, ready = _time(rows, "created"), _time(rows, "condition", "Ready")
        since = _time(rows, "condition", "PodScheduled")
        since = created if since is None else since
        if since is not None and ready is not None and ready >= since:
            starts.append(
                {
                    "workload": w,
                    "pod": rows.object_name.iloc[0],
                    "seconds": (ready - since).total_seconds(),
                    "ready": ready.isoformat(),
                }
            )
        if w and (n := _attribute(rows, "request/nvidia.com/gpu")):
            requests[w] = max(requests.get(w, 0), int(n))

    def seconds(a, b):
        return None if a is None or b is None or b < a else (b - a).total_seconds()

    def iso(t):
        return None if t is None or pd.isna(t) else t.isoformat()

    def within(times, born, gone):
        return [
            t for t in times if t is not None and (born is None or t >= born) and (gone is None or t <= gone)
        ]

    nodeclaims = []
    for c in claims.itertuples():
        born, gone = _life(c)
        on = on_node[on_node.node == c.node_name] if c.node_name else on_node.iloc[:0]
        ready = within(on.ready, born, gone)
        deleted = within(on.deleted, born, gone)
        at = {
            "Launched": c.Launched,
            "Registered": c.Registered,
            "Initialized": c.Initialized,
            "Serving": min(ready) if ready else None,
        }
        nodeclaims.append(
            {
                "name": c.name,
                "nodepool": c.nodepool,
                "instance_type": c.instance_type,
                "capacity_type": c.capacity_type,
                "node_name": c.node_name,
                "lead_time_s": {stage: seconds(c.created, at[stage]) for stage in STAGES},
                "scale_down_delay_s": seconds(max(deleted) if deleted else None, c.deleted),
                "created": iso(c.created),
                "deleted": iso(c.deleted),
            }
        )
    capacity = {}
    if not nodes.empty:
        for r in nodes[(nodes.object_kind == "Node") & (nodes.instance_type != "")].itertuples():
            capacity[r.instance_type] = max(capacity.get(r.instance_type, 0), int(r.gpu_capacity))

    return {
        "gpu_request": requests,
        "gpu_capacity": capacity,
        "nodepools": [
            {**r, "from": iso(r["from"]), "until": iso(r["until"])} for r in pools.to_dict("records")
        ],
        "nodeclaims": nodeclaims,
        "pod_start_s": starts,
    }


def extract(
    bundle: Path, out: Path, cluster: str, name: str, min_days: float = MIN_DAYS, queue_ms: float = QUEUE_MS
) -> tuple[int, list[tuple[str, str]]]:
    """Write OUT/workloads/<name>.parquet, OUT/usage/<name>.parquet, the
    recorded fleet facts, OUT/fleet/<name>.json, the GPU nodes per minute,
    OUT/nodes/<name>.parquet, and OUT/skipped/<name>.csv,
    the (workload, reason) pairs also returned. Writes nothing when no
    workload could be read."""
    bundle = _Bundle(bundle)
    if why := _refusal(bundle):
        raise SystemExit(f"{bundle.path}: {why}")
    transitions = _rows(bundle, "gpu_object_transitions").assign(
        transitioned_at=lambda d: pd.to_datetime(d.transitioned_at, format="ISO8601")
    )
    pods = transitions[transitions.object_kind == "Pod"]
    samples = _rows(bundle, "gpu_triton_samples")
    if samples.empty:
        samples = pd.DataFrame(columns=[*SERIES, "time", *COUNTERS.values()])
    samples = samples.assign(time=lambda d: pd.to_datetime(d.time, format="ISO8601"))
    if not samples.time.eq(samples.time.dt.floor("1min")).all():
        raise SystemExit(
            f"{bundle.path}: Triton samples are not on whole minutes; "
            "collect at an interval of whole minutes to extract them"
        )
    events = _rows(bundle, "gpu_k8s_events")
    if not events.empty:
        events = events.assign(
            first_seen_at=pd.to_datetime(events.first_seen_at, format="ISO8601"),
            last_seen_at=pd.to_datetime(events.last_seen_at, format="ISO8601"),
        )
    claims = _nodeclaims(transitions)
    pools = _nodepools(_rows(bundle, "gpu_nodepools"))
    gpu_pools = set(claims.nodepool) - {""}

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
    node_of = {uid: _attribute(rows, "node_name") for uid, rows in pods.groupby("object_uid")}
    on_node = _on_node(pods)
    pool_of = {c.node_name: c.nodepool for c in claims.itertuples() if c.node_name}
    is_ice = events.reason.eq("InsufficientCapacityError") if not events.empty else None

    table, usage, fleet_minutes = [], [], []
    for w, s in samples.dropna(subset=["workload"]).groupby("workload"):
        if not gpus.get(w, 0) > 0:
            skipped.append((w, "no GPU request"))
            continue
        counts, resolution = _demand(s)
        grid = counts.index
        gap = grid.isin(gaps.tz_convert(grid.tz)) | counts.demand.isna().to_numpy()
        if counts.demand[~gap].size < min_days * 1440:
            skipped.append((w, f"under {min_days:g}d of samples"))
            continue
        if gap.mean() > MAX_GAP:
            skipped.append((w, f"{gap.mean():.0%} of its window in collection gaps"))
            continue
        counts.loc[gap, ["demand", "queue_us", "requests", "failures"]] = np.nan
        underprovisioned = counts.queue_us / counts.requests > queue_ms * 1000
        weights = _weights(pools, gpu_pools, grid)
        preferred = np.max(list(weights.values()), axis=0) if weights else np.zeros(len(grid), int)
        mine = pods[pods.workload == w]
        on_fallback = {
            uid: weights[pool_of[node]] < preferred
            for uid in mine.object_uid.unique()
            if (node := node_of[uid]) in pool_of and pool_of[node] in weights
        }
        u = _replicas(mine, grid, on_fallback).assign(demand=counts.demand, underprovisioned=underprovisioned)
        shares = _shares(claims, on_node, grid)
        u = u.join(_billed(claims, shares, w, grid))
        mine = mine.assign(node=mine.object_uid.map(node_of))
        fleet_minutes.append(_nodes(claims, shares, w, mine, grid).assign(workload=w))
        if is_ice is not None:
            used = {claims.nodepool[uid] for uid, by in shares.items() if by.get(w, np.zeros(1)).any()}
            ice = events[is_ice & (events.involved_kind == "NodeClaim")]
            ice = ice[ice.involved_uid.map(claims.nodepool).isin(used - {""})]
            for (pool, itype), e in ice.groupby(
                [ice.involved_uid.map(claims.nodepool), ice.involved_uid.map(claims.instance_type)]
            ):
                u[f"recorded_insufficient_capacity/{pool}/{itype}"] = _spread(e, grid)
            failed = events[
                events.reason.eq("FailedScheduling")
                & events.message.str.contains("nvidia.com/", regex=False)
                & events.involved_uid.isin(mine.object_uid)
            ]
            u["recorded_failed_scheduling"] = _spread(failed, grid)
        u["recorded_failures"] = counts.failures
        u["recorded_queue_us"], u["recorded_requests"] = counts.queue_us, counts.requests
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
    usage = pd.concat(usage, ignore_index=True)
    counts = [c for c in usage.columns if c.startswith(("recorded_gpu_nodes/", "recorded_insufficient"))]
    usage[counts] = usage[counts].fillna(0)
    head = [
        "trace",
        "workload",
        "timestamp",
        "demand",
        "underprovisioned",
        "recorded_ready_replicas",
        "recorded_pending_replicas",
    ]
    usage = usage[head + [c for c in usage.columns if c.startswith("recorded_") and c not in head]]
    kept = set(table.workload)
    fleet = _fleet(
        claims,
        pools,
        _rows(bundle, "gpu_nodes"),
        pods,
        on_node,
        {u: w for u, w in by_uid.items() if w in kept},
    )
    for kind, df in (("workloads", table), ("usage", usage)):
        (out / kind).mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / kind / f"{name}.parquet", index=False)
    (out / "fleet").mkdir(parents=True, exist_ok=True)
    (out / "fleet" / f"{name}.json").write_text(json.dumps(fleet, indent=2) + "\n")
    (out / "nodes").mkdir(exist_ok=True)
    nodes = pd.concat(fleet_minutes, ignore_index=True)[["workload", *NODE_COLUMNS]]
    nodes.to_parquet(out / "nodes" / f"{name}.parquet", index=False)
    (out / "skipped").mkdir(exist_ok=True)
    pd.DataFrame(skipped, columns=["workload", "reason"]).to_csv(out / "skipped" / f"{name}.csv", index=False)
    return len(table), skipped


@dataclass
class Workload:
    name: str
    usage: pd.DataFrame  # 1-minute index; demand in inferences a second
    resolution_min: int
    recorded: pd.DataFrame  # ready_replicas and pending_replicas, per minute
    fleet: dict | None = None  # the source's recorded fleet facts
    nodes: pd.DataFrame | None = None  # GPU nodes per minute, NODE_COLUMNS

    def series(self, metric: str) -> pd.DataFrame:
        """One metric as the forecaster expects it: a `target` column."""
        return self.usage[[metric]].dropna().rename(columns={metric: "target"})


def load(source: str, name: str) -> Workload | None:
    table, usage = workloads._dataset(source)
    u = usage[usage.workload == name].set_index("timestamp")
    if u.empty:
        return None
    recorded = u.filter(like="recorded_").rename(columns=lambda c: c.removeprefix("recorded_"))
    if "underprovisioned" in u:
        recorded["underprovisioned"] = u.underprovisioned.fillna(False).astype(bool)
    p = Path(source)
    fleet = p.parent.parent / "fleet" / f"{p.stem}.json"
    fleet = json.loads(fleet.read_text()) if fleet.exists() else None
    nodes = p.parent.parent / "nodes" / p.name
    nodes = pd.read_parquet(nodes, filters=[("workload", "==", name)]) if nodes.exists() else None
    return Workload(name, u[["demand"]], int(table.loc[name, "resolution_min"]), recorded, fleet, nodes)


PRICES = Path(__file__).with_name("gpu_prices.json")
SPOT_OR_RESERVED = {"spot", "reserved"}


def prices(override: str | None = None) -> dict[str, dict[str, float]]:
    """Cloud -> instance type -> on-demand $ an hour: the bundled table, with
    the types in `override`, a file of the same layout, in place of its own."""

    def types(path) -> dict[str, dict[str, float]]:
        return {c: t["types"] for c, t in json.loads(Path(path).read_text()).items() if isinstance(t, dict)}

    table = types(PRICES)
    for cloud, t in (types(override) if override else {}).items():
        table[cloud] = table.get(cloud, {}) | t
    return table


def fleet_scores(nodes: pd.DataFrame, held_gpus: pd.Series, gpu_capacity: dict, prices: dict) -> dict:
    """Cost and idle GPU-hours of a workload's GPU fleet over the minutes of
    `held_gpus`, the GPUs its serving replicas hold in each, whether the
    fleet was recorded or simulated. `nodes` has a row per node and minute
    it was billed or serving, with the workload's share of the node
    (NODE_COLUMNS); a simulated node is the workload's alone, share 1.

    `cost_per_year` is the billed share of node-hours at the instance type's
    on-demand price, scaled to a year, on the one cloud whose prices list the
    fleet's instance types; spot and reserved nodes are priced on-demand too
    and counted in `spot_or_reserved_nodes`. `idle_gpu_hours` are the billed
    share of GPU-hours, at `gpu_capacity` GPUs a node (time-sliced slots),
    not held by a serving replica; empty when a type's capacity or the GPUs
    held are unknown. A fleet with an unpriced instance type raises Skip; one
    with no billed nodes scores 0 on no cloud."""
    nodes = nodes[nodes.timestamp.isin(held_gpus.index)]
    billed = nodes[nodes.billed]
    if billed.empty:
        return {"cloud": "", "cost_per_year": 0.0, "idle_gpu_hours": 0.0, "spot_or_reserved_nodes": 0}
    cloud_of = {t: cloud for cloud, types in prices.items() for t in types}
    types = sorted(set(billed.instance_type))
    if unpriced := [t for t in types if t not in cloud_of]:
        raise Skip(f"no GPU price for instance type {', '.join(unpriced)}")
    if len(clouds := sorted({cloud_of[t] for t in types})) > 1:
        raise Skip(f"GPU nodes on more than one cloud ({', '.join(clouds)})")
    share = billed.share.astype(float) if "share" in billed else 1.0
    hourly = billed.instance_type.map(lambda t: prices[cloud_of[t]][t]) * share
    idle = np.nan
    if all(t in gpu_capacity for t in set(nodes.instance_type)) and held_gpus.notna().all():

        def gpus(rows, share=1.0):
            per_node = rows.instance_type.map(gpu_capacity) * share
            return per_node.groupby(rows.timestamp).sum().reindex(held_gpus.index, fill_value=0)

        held = np.minimum(held_gpus, gpus(nodes[nodes.serving]))
        idle = float((gpus(billed, share) - held).clip(lower=0).sum() / 60)
    return {
        "cloud": clouds[0],
        "cost_per_year": float(hourly.sum() / len(held_gpus) * HOURS_PER_YEAR),
        "idle_gpu_hours": idle,
        "spot_or_reserved_nodes": billed[billed.capacity_type.isin(SPOT_OR_RESERVED)].node.nunique(),
    }


def _recoveries(minutes: pd.DatetimeIndex, unmet: np.ndarray, refused: np.ndarray) -> np.ndarray:
    """Minutes from the first unserved minute at or after a capacity error to
    the first minute serving full demand again, per episode. One still
    unserved at the end runs to the end of the minutes."""
    out, error, start = [], False, None
    end = minutes[-1] + pd.Timedelta(1, "min") if len(minutes) else None
    for at, short, refusal in zip(minutes, unmet > 1e-9, refused):
        error |= refusal
        if start is None and short and error:
            start = at
        elif start is not None and not short:
            out.append((at - start) / pd.Timedelta(1, "min"))
            start, error = None, refusal
    if start is not None:
        out.append((end - start) / pd.Timedelta(1, "min"))
    return np.array(out)


def _scores(
    w: Workload, policy: str, ran: pd.DataFrame, nodes: pd.DataFrame, throughput: float, price: dict, **extra
) -> dict:
    """A policy's scores from the fleet it ran: per minute in the shape the
    recording keeps (`recorded_` dropped), and its nodes per minute
    (NODE_COLUMNS), over the minutes outside gaps."""
    sampled = w.usage.demand.notna().to_numpy()
    r = ran[sampled]
    demand = w.usage.demand.to_numpy(dtype=float)[sampled]
    ready = r.ready_replicas.to_numpy(dtype=float)
    unmet = np.maximum(demand - ready * throughput, 0.0)
    peak = demand >= np.percentile(demand, 95)
    refused = r.filter(like="insufficient_capacity/").sum(axis=1).to_numpy() > 0
    recoveries = _recoveries(r.index, unmet, refused)
    row = {
        "workload": w.name,
        "policy": policy,
        "days": len(demand) / 1440,
        "per_replica_throughput": throughput,
        **extra,
        "unmet_demand_pct": unmet.sum() / demand.sum(),
        "unmet_demand_at_peak_pct": unmet[peak].sum() / demand[peak].sum(),
        "underprovisioned_min": int(r.underprovisioned.sum()) if "underprovisioned" in r else np.nan,
        "recovery_p50_min": np.percentile(recoveries, 50) if recoveries.size else np.nan,
        "recovery_p90_min": np.percentile(recoveries, 90) if recoveries.size else np.nan,
        "avg_replicas": ready.mean(),
    }
    request = (w.fleet or {}).get("gpu_request", {}).get(w.name, np.nan)
    capacity = (w.fleet or {}).get("gpu_capacity", {})
    row |= fleet_scores(nodes, r.ready_replicas * request, capacity, price)
    pending = r.pending_replicas.to_numpy() > 0
    return row | {
        "short_of_capacity_min": int(pending.sum()),
        "insufficient_capacity_min": int((pending & refused).sum()),
        "fallback_min": int((r.fallback_replicas.to_numpy() > 0).sum()),
        "node_launches": int(r.node_launches.sum()),
        "avg_gpu_nodes": r.filter(like="gpu_nodes/").sum(axis=1).mean(),
        "recorded_failures": r.failures.sum() if "failures" in r else np.nan,
    }


def _throughput(w: Workload, per_replica_throughput: float | None, per_replica_throughput_file) -> float:
    """Inferences a second one replica serves: the workload's line in the
    file, else the run's value, else the 95th percentile of the recorded rate
    per ready replica."""
    if per_replica_throughput_file:
        given = pd.read_csv(per_replica_throughput_file).set_index("workload").per_replica_throughput
        if w.name in given:
            return float(given[w.name])
    if per_replica_throughput:
        return float(per_replica_throughput)
    sampled = w.usage.demand.notna().to_numpy()
    demand = w.usage.demand.to_numpy(dtype=float)[sampled]
    ready = w.recorded.ready_replicas.to_numpy(dtype=float)[sampled]
    serving = ready > 0
    return float(np.percentile(demand[serving] / ready[serving], 95))


@dataclass(frozen=True)
class HPA:
    """An HPA or KEDA scaler on inference rate per replica."""

    target_utilization: float = 0.7  # of the per-replica throughput, as hpa_cpu's 70%
    lag_min: int = 1
    scale_down_stabilization_min: int = 5
    tolerance: float = 0.1
    min_replicas: int = 1
    max_replicas: int | None = None

    def replicas(self, demand: np.ndarray, throughput: float, initial: int) -> np.ndarray:
        """Desired replicas per minute. Each minute reads demand as it was
        seen `lag_min` before (`_seen`); a scale-down takes the highest
        recommendation of the last `scale_down_stabilization_min` minutes; a
        gap, or no sample yet, holds the last one."""
        target = throughput * self.target_utilization
        current = recommended = max(initial, self.min_replicas)
        history, desired = [], np.zeros(len(demand), int)
        for t in range(len(demand)):
            seen = demand[max(t - self.lag_min, 0)]
            if not np.isnan(seen):
                if current and abs(seen / (target * current) - 1) <= self.tolerance:
                    recommended = current
                else:
                    recommended = math.ceil(seen / target)
                recommended = max(recommended, self.min_replicas)
                if self.max_replicas is not None:
                    recommended = min(recommended, self.max_replicas)
            history.append(recommended)
            if recommended >= current:
                current = recommended
            else:
                current = min(current, max(history[max(t - self.scale_down_stabilization_min, 0) :]))
            desired[t] = current
        return desired


# scaling_behavior when the AST sets none: (scale_up, scale_down) percent by mode
MODE_THRESHOLDS = {"balanced": (5, 5), "assurance_optimized": (5, 10)}


@dataclass(frozen=True)
class Thoras:
    """Thoras horizontal autoscaling (`spec.horizontal`) as the operator
    applies it, over the workload's HPA (`HPA`, read from the same flags as
    hpa_inference).

    A forecast of peak demand over `forecast_blocks` is made every
    `forecast_interval` and applies a resolution after it is made, until the
    next. Its suggestion is the HPA formula on the forecast raised by
    `forecast_buffer_percentage`: ceil(forecast / the HPA's target per
    replica). Each new suggestion is checked once against the replicas
    running: if the change passes `scaling_behavior` and the replicas are
    below the bounded max(suggestion, replicas), they are raised to it. Thoras
    never scales down itself; when the HPA writes a new count, the scale is
    mutated to the bounded max(suggestion, HPA's count), or to the bounded
    suggestion when `minReplicas` is set and the HPA is at its own minimum.
    Bounding clamps to `minReplicas` and `maxReplicas` (the HPA's when unset)
    and rounds up to `multipleOf`, as the operator's AdjustReplicas does.
    `scaling_behavior` defaults by mode when neither threshold is set. `group`
    picks the forecasting engine in the product, here the forecaster that
    made the stored forecasts, so it is recorded and changes nothing."""

    forecast_blocks: int = 15  # minutes
    forecast_interval: int | None = None  # minutes; None: as often as the forecasts were made
    forecast_buffer_percentage: float = 0.0  # 0.1 for "10%"
    mode: str = "balanced"
    group: str | None = None
    min_replicas: int | None = None
    max_replicas: int | None = None
    multiple_of: int | None = None
    scale_up_percent: int | None = None
    scale_down_percent: int | None = None

    def _thresholds(self) -> tuple[float, float]:
        if self.scale_up_percent is None and self.scale_down_percent is None:
            return MODE_THRESHOLDS[self.mode]
        return self.scale_up_percent or 0, self.scale_down_percent or 0

    def _triggers(self, current: int, suggested: int) -> bool:
        if current == suggested:
            return False
        up, down = self._thresholds()
        threshold = up if suggested > current else down
        return not threshold or current == 0 or abs(suggested - current) / current * 100 >= threshold

    def _bounded(self, n: int, hpa: HPA) -> int:
        low = self.min_replicas if self.min_replicas is not None else hpa.min_replicas
        high = self.max_replicas if self.max_replicas is not None else hpa.max_replicas
        n = max(min(n, high) if high is not None else n, low)
        if self.multiple_of:
            m = self.multiple_of
            rounded = math.ceil(n / m) * m
            if high is not None and rounded > high:
                rounded = max(high // m, 1) * m
                if rounded < low:
                    rounded = math.ceil(low / m) * m
            n = rounded
        return n

    def suggestions(
        self, predictions: pd.DataFrame, every_min: int, lag_min: int, target: float, grid: pd.DatetimeIndex
    ) -> np.ndarray:
        """Suggested replicas per minute, -1 before the first; a new one
        starts where it changes or repeats (`starts`)."""
        interval = self.forecast_interval or every_min
        if interval % every_min or interval > self.forecast_blocks:
            raise Skip(
                f"forecast_interval {interval}m is not a multiple of the stored forecasts' {every_min}m "
                f"at most forecast_blocks {self.forecast_blocks}m"
            )
        p = predictions.iloc[:: interval // every_min]
        at = grid.get_indexer(pd.DatetimeIndex(p.timestamp) + pd.Timedelta(lag_min, "min"))
        buffered = p.prediction.to_numpy(dtype=float) * (1 + self.forecast_buffer_percentage)
        suggested = np.full(len(grid), -1)
        starts = np.zeros(len(grid), bool)
        for i, value in zip(at, buffered):
            if i >= 0 and not np.isnan(value):
                suggested[i:] = math.ceil(value / target)
                starts[i] = True
        return suggested, starts

    def replicas(
        self,
        demand: np.ndarray,
        suggested: np.ndarray,
        starts: np.ndarray,
        hpa: HPA,
        throughput: float,
        initial: int,
    ) -> np.ndarray:
        target = throughput * hpa.target_utilization
        current = max(initial, hpa.min_replicas)
        recommended, history = current, []
        desired = np.zeros(len(demand), int)
        for t in range(len(demand)):
            seen = demand[max(t - hpa.lag_min, 0)]
            if not np.isnan(seen):
                if current and abs(seen / (target * current) - 1) <= hpa.tolerance:
                    recommended = current
                else:
                    recommended = math.ceil(seen / target)
                recommended = max(recommended, hpa.min_replicas)
                if hpa.max_replicas is not None:
                    recommended = min(recommended, hpa.max_replicas)
            history.append(recommended)
            wanted = (
                recommended
                if recommended >= current
                else min(current, max(history[max(t - hpa.scale_down_stabilization_min, 0) :]))
            )
            s = suggested[t]
            if wanted != current:  # the HPA writes; the scale is mutated
                if s < 0:
                    current = wanted
                elif self.min_replicas is not None and wanted == hpa.min_replicas:
                    current = self._bounded(s, hpa)
                else:
                    current = self._bounded(max(s, wanted), hpa)
            if starts[t] and self._triggers(current, s) and current < self._bounded(max(s, current), hpa):
                current = self._bounded(max(s, current), hpa)
            desired[t] = current
        return desired


def _seen(demand: np.ndarray, every_min: int) -> np.ndarray:
    """Demand per minute as a scaler sees it: a sample's rate, held over the
    interval it ends, is seen from the sample on, until the next. Samples are
    taken every `every_min` from the first minute; empty before the first."""
    last = np.arange(len(demand)) // every_min * every_min - 1
    return np.where(last >= 0, demand[np.maximum(last, 0)], np.nan)


def _minutes(seconds: float | None) -> int:
    return 0 if seconds is None else math.ceil(seconds / 60)


class _Fleet:
    """GPU nodes for one workload's replicas, minute by minute on the
    recording's grid, from the recorded fleet facts."""

    def __init__(self, w: Workload, seed: int, scale_down_delay_min: int | None):
        f = w.fleet or {}
        self.request = (f.get("gpu_request") or {}).get(w.name)
        self.capacity = f.get("gpu_capacity") or {}
        claims = [c for c in f.get("nodeclaims", []) if c["lead_time_s"]["Initialized"] is not None]
        self.leads = [(c["instance_type"], c["lead_time_s"]) for c in claims]
        starts = f.get("pod_start_s", [])
        self.starts = [s["seconds"] for s in starts if s["workload"] == w.name] or [
            s["seconds"] for s in starts
        ]
        delays = [
            c["scale_down_delay_s"] for c in f.get("nodeclaims", []) if c["scale_down_delay_s"] is not None
        ]
        self.delay = (
            scale_down_delay_min
            if scale_down_delay_min is not None
            else (_minutes(float(np.median(delays))) if delays else None)
        )
        self.missing = [
            what
            for what, have in (
                ("a GPU request", self.request),
                ("GPU capacity from Node rows", self.capacity),
                ("NodeClaim lead times", self.leads),
                ("pod start times", self.starts),
                ("a node scale-down delay", self.delay is not None),
            )
            if not have
        ]
        if self.missing:
            return
        grid = w.usage.index
        pools = pd.DataFrame(
            f.get("nodepools", []),
            columns=["name", "generation", "weight", "instance_types", "from", "until"],
        )
        pools["from"] = pd.to_datetime(pools["from"])
        self.generations = {n: g.sort_values("from") for n, g in pools.groupby("name")}
        self.weights = _weights(pools, set(pools.name), grid)
        gpu_pools = {c["nodepool"] for c in f["nodeclaims"]} - {""}
        self.preferred = (
            np.max([self.weights[p] for p in gpu_pools if p in self.weights], axis=0)
            if gpu_pools & set(self.weights)
            else np.zeros(len(grid), int)
        )
        self.launched_types = {}
        for c in f["nodeclaims"]:
            self.launched_types.setdefault(c["nodepool"], set()).add(c["instance_type"])
        self.refused = {
            p: w.recorded.filter(like=f"insufficient_capacity/{p}/").sum(axis=1).to_numpy() > 0
            for p in self.weights
        }
        self.rng = np.random.default_rng([seed, zlib.crc32(w.name.encode())])
        self.grid = grid
        first = w.nodes[(w.nodes.timestamp == grid[0]) & w.nodes.billed] if w.nodes is not None else None
        self.initial = [] if first is None else list(first.itertuples())

    def _instance_type(self, pool: str, t: int) -> str | None:
        """The pool's instance type for a launch: of those the generation in
        effect allows (or, allowing any, those the pool launched) with room
        for a replica, the one with the fewest GPUs."""
        g = self.generations[pool]
        effect = g[g["from"] <= self.grid[t]]
        types = (effect.iloc[-1] if not effect.empty else g.iloc[0]).instance_types
        if types is None:
            types = sorted(self.launched_types.get(pool, set()) - {""})
        fits = [(self.capacity[i], i) for i in types if self.capacity.get(i, 0) >= self.request]
        return min(fits)[1] if fits else None

    def _lead(self, instance_type: str) -> tuple[int, int]:
        """Minutes from launch to Launched and Initialized, drawn from the
        recorded NodeClaims of the instance type, or all of them below 5."""
        mine = [lead for i, lead in self.leads if i == instance_type]
        pick = mine if len(mine) >= 5 else [lead for _, lead in self.leads]
        lead = pick[self.rng.integers(len(pick))]
        return _minutes(lead["Launched"]), _minutes(lead["Initialized"])

    def run(self, desired: np.ndarray, ready0: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The fleet's minutes in the recording's shape, and its nodes by pool,
        instance type and minute, billed and serving."""
        n = len(self.grid)
        nodes, replicas = [], []
        for x in self.initial:
            nodes.append(
                {
                    "node": x.node,
                    "pool": x.nodepool,
                    "type": x.instance_type,
                    "capacity_type": x.capacity_type,
                    "launched": -1,
                    "ready": 0,
                    "removed": None,
                    "used": 0,
                }
            )
        for i in range(ready0):
            replicas.append({"node": None, "bound": False, "serving": None, "order": i})
        ready, pending, fallback, launches = (np.zeros(n, int) for _ in range(4))
        refused, billed = {}, {}
        order = len(replicas)

        def weight(node, t):
            return self.weights[node["pool"]][t] if node["pool"] in self.weights else 0

        def place(r, node):
            r["node"] = node
            node["used"] += self.request

        def bind(t):
            for r in replicas:
                if r["node"] is not None and not r["bound"] and r["node"]["ready"] <= t:
                    r["bound"], r["serving"] = (
                        True,
                        t + _minutes(self.starts[self.rng.integers(len(self.starts))]),
                    )

        bind(0)  # the recorded replicas start on the recorded nodes
        for r in replicas:
            free = [x for x in nodes if self.capacity.get(x["type"], 0) - x["used"] >= self.request]
            if free:
                place(r, max(free, key=lambda x: weight(x, 0)))
                r["bound"], r["serving"] = True, 0
        for t in range(n):
            surplus = len(replicas) - desired[t]
            if surplus > 0:

                def stage(r):
                    state = 0 if r["node"] is None else 1 if not r["bound"] else 2 if r["serving"] > t else 3
                    return state, weight(r["node"], t) if r["node"] else 0, -r["order"]

                for r in sorted(replicas, key=stage)[:surplus]:
                    if r["node"] is not None:
                        r["node"]["used"] -= self.request
                    replicas.remove(r)
            for _ in range(-surplus):
                replicas.append({"node": None, "bound": False, "serving": None, "order": order})
                order += 1
            for r in (r for r in replicas if r["node"] is None):
                free = [
                    x
                    for x in nodes
                    if x["removed"] is None and self.capacity.get(x["type"], 0) - x["used"] >= self.request
                ]
                if free:
                    place(r, min(free, key=lambda x: (x["ready"] > t, -weight(x, t))))
            unplaced = [r for r in replicas if r["node"] is None]
            pools = sorted(self.weights, key=lambda p: (-self.weights[p][t], p))
            for pool in pools if unplaced else ():
                itype = self._instance_type(pool, t)
                if itype is None:
                    continue
                if self.refused[pool][t]:
                    refused.setdefault(f"insufficient_capacity/{pool}/{itype}", np.zeros(n, int))[t] = 1
                    continue
                per_node = self.capacity[itype] // self.request
                for k in range(0, len(unplaced), per_node):
                    launched, initialized = self._lead(itype)
                    node = {
                        "node": f"simulated-{len(nodes) - len(self.initial) + 1}",
                        "capacity_type": "on-demand",
                        "pool": pool,
                        "type": itype,
                        "launched": t + launched,
                        "ready": t + initialized,
                        "removed": None,
                        "used": 0,
                    }
                    nodes.append(node)
                    for r in unplaced[k : k + per_node]:
                        place(r, node)
                break
            bind(t)
            for x in nodes:
                if x["removed"] is not None:
                    continue
                if x["used"]:
                    x.pop("empty", None)
                    continue
                x.setdefault("empty", t)
                if t >= x["empty"] + self.delay:
                    x["removed"] = t
            for r in replicas:
                if r["serving"] is not None and r["serving"] <= t:
                    ready[t] += 1
                    fallback[t] += weight(r["node"], t) < self.preferred[t]
                    r["node"].setdefault("serving", set()).add(t)
                pending[t] += not r["bound"]
            for x in nodes:
                if x["launched"] <= t and (x["removed"] is None or t < x["removed"]):
                    billed.setdefault((x["pool"], x["type"]), np.zeros(n, int))[t] += 1
                    x.setdefault("billed", set()).add(t)
                launches[t] += x["launched"] == t
        ran = pd.DataFrame(
            {
                "ready_replicas": ready,
                "pending_replicas": pending,
                "fallback_replicas": fallback,
                "node_launches": launches,
                **{f"gpu_nodes/{p}/{i}": v for (p, i), v in billed.items()},
                **refused,
            },
            index=self.grid,
        )
        table = []
        for x in nodes:
            billed_at, serving_at = x.get("billed", set()), x.get("serving", set())
            minutes = sorted(billed_at | serving_at)
            table.append(
                pd.DataFrame(
                    {
                        "timestamp": self.grid[minutes],
                        "node": x["node"],
                        "nodepool": x["pool"],
                        "instance_type": x["type"],
                        "capacity_type": x["capacity_type"],
                        "billed": [m in billed_at for m in minutes],
                        "serving": [m in serving_at for m in minutes],
                        "share": [float(m in billed_at) for m in minutes],
                    }
                )
            )
        table = pd.concat(table, ignore_index=True) if table else pd.DataFrame(columns=NODE_COLUMNS)
        return ran, table[NODE_COLUMNS]


POLICIES = ("replicas_as_recorded", "hpa_inference", "thoras")
BASELINES = ("replicas_as_recorded", "hpa_inference")
MINUTES_PER_DAY = 1440
BUFFERS = (0.0, 0.1, 0.2, 0.3, 0.5)  # forecast_buffer_percentage candidates
TARGETS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)  # HPA target per replica candidates, of the per-replica throughput


@dataclass(frozen=True)
class Tuning:
    """One candidate of `--tune-days`: Thoras's settings and the HPA's target under it."""

    mode: str
    forecast_blocks: int  # minutes
    forecast_interval: int  # minutes
    forecast_buffer_percentage: float
    min_replicas: int
    target_utilization: float

    def apply(self, thoras: Thoras, hpa: HPA) -> tuple[Thoras, HPA]:
        model = replace(
            thoras,
            mode=self.mode,
            forecast_blocks=self.forecast_blocks,
            forecast_interval=self.forecast_interval,
            forecast_buffer_percentage=self.forecast_buffer_percentage,
            min_replicas=self.min_replicas,
        )
        return model, replace(hpa, target_utilization=self.target_utilization)


def _window(w: Workload, start: int, end: int | None = None) -> Workload:
    """The workload over minutes start to end of its grid."""
    grid = w.usage.index[start:end]
    nodes = None if w.nodes is None else w.nodes[w.nodes.timestamp.isin(grid)]
    return replace(w, usage=w.usage.iloc[start:end], recorded=w.recorded.iloc[start:end], nodes=nodes)


def _before(fleet: dict | None, cutoff: pd.Timestamp) -> dict | None:
    """The fleet facts known before `cutoff`: each NodeClaim's lead times to
    the stages it reached by then, and its scale-down delay if it was deleted
    by then, and the start times of pods Ready by then."""
    if not fleet:
        return fleet

    def by(t) -> bool:
        return t is not None and pd.Timestamp(t) < cutoff

    claims = []
    for c in fleet.get("nodeclaims", []):
        created = c.get("created")
        lead = {
            stage: s
            if s is not None and created and by(pd.Timestamp(created) + pd.Timedelta(s, "s"))
            else None
            for stage, s in c["lead_time_s"].items()
        }
        delay = c["scale_down_delay_s"] if by(c.get("deleted")) else None
        claims.append(c | {"lead_time_s": lead, "scale_down_delay_s": delay})
    starts = [s for s in fleet.get("pod_start_s", []) if by(s.get("ready"))]
    return fleet | {"nodeclaims": claims, "pod_start_s": starts}


def _lead_time_min(w: Workload) -> int:
    """The recorded time to serving capacity: the median, over NodeClaims, of
    minutes from creation to the first pod on the node turning Ready
    (Serving), or where that pod is missing, to Initialized plus the median
    recorded pod start time."""
    f = w.fleet or {}
    starts = [s["seconds"] for s in f.get("pod_start_s", []) if s["workload"] == w.name] or [
        s["seconds"] for s in f.get("pod_start_s", [])
    ]
    start = float(np.median(starts)) if starts else 0.0
    leads = []
    for c in f.get("nodeclaims", []):
        lead = c["lead_time_s"]
        if lead.get("Serving") is not None:
            leads.append(lead["Serving"])
        elif lead["Initialized"] is not None:
            leads.append(lead["Initialized"] + start)
    return _minutes(float(np.median(leads))) if leads else 0


def candidates(w: Workload, out: Path, hpa: HPA, thoras: Thoras, observed: Workload) -> list[Tuning]:
    """The settings `--tune-days` replays, cheapest-looking first: per stored
    mode, each stored forecast_blocks at or above the recorded time to
    serving capacity (`_lead_time_min`; the longest stored when none is),
    each forecast_interval the stored forecasts allow up to it, each buffer
    of BUFFERS, minReplicas at the HPA's
    and at the median and most replicas ready over the observed minutes, and
    each HPA target of TARGETS. scaling_behavior.scale_down is not one:
    Thoras never scales down, so it changes no replicas."""
    ready = observed.recorded.ready_replicas[observed.usage.demand.notna().to_numpy()].dropna()
    high = thoras.max_replicas if thoras.max_replicas is not None else hpa.max_replicas
    seen = (math.ceil(ready.median()), int(ready.max())) if len(ready) else ()
    least = [
        m for m in sorted({hpa.min_replicas, *seen}) if m >= hpa.min_replicas and (high is None or m <= high)
    ]
    lead = _lead_time_min(w)
    found = []
    for mode in forecasts.MODES:
        stored = forecasts.stored_blocks(out, w.name, mode)
        for blocks in [b for b in stored if b >= lead] or stored[-1:]:
            every = forecasts.settings(out, w.name, mode, blocks).get("every_min", 15)
            for interval in range(every, blocks + 1, every):
                for buffer in BUFFERS:
                    for m in least:
                        for target in TARGETS:
                            found.append(Tuning(mode, blocks, interval, buffer, m, target))
    return found


def _duration(minutes: int) -> str:
    return f"{minutes}m"


def _buffer(share: float) -> str:
    return f"{round(share * 100, 6):g}%"


def _picks(c: Tuning, throughput: float) -> dict:
    """A tuned profile's settings as compare.csv keeps them."""
    return {
        "mode": c.mode,
        "forecast_blocks": _duration(c.forecast_blocks),
        "forecast_interval": _duration(c.forecast_interval),
        "forecast_buffer_percentage": _buffer(c.forecast_buffer_percentage),
        "min_replicas": c.min_replicas,
        "hpa_target_per_replica": throughput * c.target_utilization,
    }


def _tuning_config(profile: str, c: Tuning, thoras: Thoras, throughput: float, meta: dict) -> dict:
    """One profile's settings at the AiScaleTarget's spec.horizontal paths, the
    HPA target under it apart, and where they came from."""
    model = {
        "mode": c.mode,
        "forecast_blocks": _duration(c.forecast_blocks),
        "forecast_interval": _duration(c.forecast_interval),
        "forecast_buffer_percentage": _buffer(c.forecast_buffer_percentage),
    }
    if thoras.group:
        model["group"] = thoras.group
    horizontal = {"mode": "autonomous", "minReplicas": c.min_replicas}
    if thoras.max_replicas is not None:
        horizontal["maxReplicas"] = thoras.max_replicas
    if thoras.multiple_of:
        horizontal["multipleOf"] = thoras.multiple_of
    behavior = {
        name: {"type": "percent", "percent": percent}
        for name, percent in (
            ("scale_up", thoras.scale_up_percent),
            ("scale_down", thoras.scale_down_percent),
        )
        if percent is not None
    }
    if behavior:
        horizontal["scaling_behavior"] = behavior
    horizontal["model"] = model
    target = throughput * c.target_utilization
    return {
        "profile": profile,
        "forecaster": meta.get("forecaster"),
        "forecaster_version": meta.get("forecaster_version"),
        "spec": {"horizontal": horizontal},
        "hpa": {
            "metric": "inference rate per replica",
            "target": {"type": "AverageValue", "averageValue": f"{round(target, 6):g}"},
            "target_utilization": c.target_utilization,
            "per_replica_throughput": throughput,
        },
    }


def compare(
    w: Workload,
    out: Path,
    gpu_prices: str | None = None,
    policies: list[str] = POLICIES,
    seed: int = 0,
    per_replica_throughput: float | None = None,
    per_replica_throughput_file: str | None = None,
    node_scale_down_delay_min: int | None = None,
    hpa: dict | None = None,
    thoras: dict | None = None,
    tune_days: float = 0.0,
    observe_days: float = 0.0,
    **_,
) -> list[dict]:
    """The GPU policies in `policies`. hpa_inference and thoras run on a fleet
    simulated from the recording, when the recording has what the simulator
    needs, and their nodes are written to OUT/nodes/<workload>.parquet, a row
    per policy, node and minute billed or serving, as extraction writes the
    recorded ones. thoras reads the stored forecasts of its mode and
    forecast_blocks; a workload without them is skipped.

    With `tune_days`, every policy is scored on the minutes after the first
    `tune_days` days, the per-replica throughput is estimated from the
    observed days before them (the last `observe_days` of them, if given),
    and Thoras is tuned per profile on those observed days (`candidates`,
    `tuning.tune`): each candidate is simulated from the start of the
    recording to the cutoff, from the fleet facts known by then (`_before`;
    a workload without them is skipped), and scored on the observed minutes, its miss the
    share of demand left unmet, its cost the cost per year. The picks are
    scored as thoras_<profile>, kept as columns, and written as a tuning
    config to OUT/tuning/<workload>.json."""
    price = prices(gpu_prices)
    start = int(tune_days * MINUTES_PER_DAY)
    if start and not w.usage.demand.iloc[start:].notna().any():
        raise Skip(f"no samples after the first {tune_days:g} days")
    since = max(start - int(observe_days * MINUTES_PER_DAY), 0) if observe_days else 0
    observed = _window(w, since, start)
    throughput = _throughput(observed if start else w, per_replica_throughput, per_replica_throughput_file)
    scored = _window(w, start)
    sampled = w.usage.demand.notna().to_numpy()
    requests = w.recorded.requests[sampled].sum()
    queue = w.recorded.queue_us[sampled].sum() / requests / 1000 if requests else np.nan

    def score(policy, ran, nodes, **extra):
        return _scores(
            scored, policy, ran.iloc[start:], nodes, throughput, price, queue_ms_per_request=queue, **extra
        )

    rows = []
    if "replicas_as_recorded" in policies:
        recorded_nodes = w.nodes if w.nodes is not None else pd.DataFrame(columns=NODE_COLUMNS)
        rows.append(score("replicas_as_recorded", w.recorded, recorded_nodes))
    fleet = _Fleet(w, seed, node_scale_down_delay_min)
    if fleet.missing:
        return rows
    hpa_model = HPA(**(hpa or {}))
    first = w.recorded.iloc[0]
    ready0 = int(first.ready_replicas)
    initial = ready0 + int(first.pending_replicas)
    demand = w.usage.demand.to_numpy(dtype=float)
    stored: dict[tuple[str, int], tuple[pd.DataFrame, int]] = {}

    def forecast(mode: str, blocks: int) -> tuple[pd.DataFrame, int]:
        if (mode, blocks) not in stored:
            fc = forecasts.cached(out, w.name, mode, ("demand",), blocks)
            if fc is None:
                raise Skip(f"no {mode} forecast at forecast_blocks {blocks}m")
            if fc["demand"] is None:
                raise Skip("too little data to forecast")
            forecasts.check(out, w, mode, blocks)
            every = forecasts.settings(out, w.name, mode, blocks).get("every_min", 15)
            stored[mode, blocks] = fc["demand"].predictions, every
        return stored[mode, blocks]

    def thoras_replicas(model: Thoras, h: HPA, on: Workload) -> np.ndarray:
        predictions, every = forecast(model.mode, model.forecast_blocks)
        target = throughput * h.target_utilization
        suggested, starts = model.suggestions(predictions, every, w.resolution_min, target, on.usage.index)
        seen = _seen(on.usage.demand.to_numpy(dtype=float), w.resolution_min)
        return model.replicas(seen, suggested, starts, h, throughput, initial)

    desired, extra = {}, {}
    if "hpa_inference" in policies:
        desired["hpa_inference"] = hpa_model.replicas(_seen(demand, w.resolution_min), throughput, initial)
    if "thoras" in policies:
        model = Thoras(**(thoras or {}))
        desired["thoras"] = thoras_replicas(model, hpa_model, w)
        if start:
            head, replayed = _window(w, 0, start), {}
            head = replace(head, fleet=_before(w.fleet, w.usage.index[start]))
            if missing := _Fleet(head, seed, node_scale_down_delay_min).missing:
                raise Skip(f"no {', '.join(missing)} recorded in the first {tune_days:g} days")

            def replay(c: Tuning) -> tuple[float, float]:
                d = thoras_replicas(*c.apply(model, hpa_model), head)
                if d.tobytes() not in replayed:
                    ran, nodes = _Fleet(head, seed, node_scale_down_delay_min).run(d, ready0)
                    row = _scores(observed, "", ran.iloc[since:], nodes, throughput, price)
                    replayed[d.tobytes()] = row["unmet_demand_pct"], row["cost_per_year"]
                return replayed[d.tobytes()]

            cands = TYPE.candidates(head, out, hpa=hpa_model, thoras=model, observed=observed)
            if not cands:
                raise Skip("no stored forecasts to tune on")
            configs = {}
            for profile, c in tuning.tune(cands, replay, TYPE.limits).items():
                desired[f"thoras_{profile}"] = thoras_replicas(*c.apply(model, hpa_model), w)
                extra[f"thoras_{profile}"] = _picks(c, throughput)
                meta = forecasts.settings(out, w.name, c.mode, c.forecast_blocks)
                configs[profile] = _tuning_config(profile, c, model, throughput, meta)
            (out / "tuning").mkdir(exist_ok=True)
            config = {"workload": w.name, "profiles": configs}
            (out / "tuning" / f"{w.name.replace('/', '__')}.json").write_text(json.dumps(config, indent=1))
    tables = []
    for policy, replicas in desired.items():
        ran, nodes = _Fleet(w, seed, node_scale_down_delay_min).run(replicas, ready0)
        tables.append(nodes.assign(workload=w.name, policy=policy)[["workload", "policy", *NODE_COLUMNS]])
        rows.append(score(policy, ran, nodes, **extra.get(policy, {})))
    if tables:
        (out / "nodes").mkdir(exist_ok=True)
        pd.concat(tables, ignore_index=True).to_parquet(
            out / "nodes" / f"{w.name.replace('/', '__')}.parquet", index=False
        )
    return rows


def _num(fmt: str, missing: str = ""):
    return lambda v: missing if pd.isna(v) else fmt.format(v)


def _vs_recorded(df: pd.DataFrame, by: list[str]) -> pd.Series:
    """Each group's cost per year against replicas_as_recorded's on the same workloads."""
    recorded = df[df.policy == "replicas_as_recorded"].set_index("workload").cost_per_year
    cost = df.assign(recorded=df.workload.map(recorded)).groupby(by, sort=False)
    return cost.cost_per_year.sum() / cost.recorded.sum(min_count=1).replace(0, np.nan) - 1


def _figures(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The summary's figures, per policy and per workload and policy."""
    g = df.groupby("policy", sort=False)
    policies = pd.DataFrame(
        {
            "workloads": g.workload.nunique(),
            "unmet_demand_pct": g.unmet_demand_pct.mean(),
            "unmet_demand_at_peak_pct": g.unmet_demand_at_peak_pct.mean(),
            "avg_replicas": g.avg_replicas.mean(),
            "cost_per_year": g.cost_per_year.sum(),
            "idle_gpu_hours": g.idle_gpu_hours.sum(min_count=1),
            "cost_vs_replicas_as_recorded": _vs_recorded(df, ["policy"]),
            "short_of_capacity_min": g.short_of_capacity_min.sum(),
            "fallback_min": g.fallback_min.sum(),
            "recovery_p50_min": g.recovery_p50_min.median(),
            "recovery_p90_min": g.recovery_p90_min.median(),
        }
    ).reset_index()
    per = df[
        [
            "workload",
            "policy",
            "unmet_demand_pct",
            "unmet_demand_at_peak_pct",
            "underprovisioned_min",
            "per_replica_throughput",
            "queue_ms_per_request",
            "short_of_capacity_min",
            "fallback_min",
            "idle_gpu_hours",
            "cost_per_year",
        ]
    ].reset_index(drop=True)
    per["cost_vs_replicas_as_recorded"] = (
        _vs_recorded(df, ["workload", "policy"])
        .reindex(pd.MultiIndex.from_frame(df[["workload", "policy"]]))
        .to_numpy()
    )
    per[["recovery_p50_min", "recovery_p90_min"]] = df[["recovery_p50_min", "recovery_p90_min"]].to_numpy()
    return policies, per


def _savings(df: pd.DataFrame) -> pd.DataFrame:
    """The savings estimate: each tuned profile's cost per year against
    replicas_as_recorded's on the same workloads, beside both their unmet
    demand at peak (the mean over those workloads)."""
    recorded = df[df.policy == "replicas_as_recorded"].set_index("workload")
    tuned = df[df.policy.str.startswith("thoras_") & df.workload.isin(recorded.index)]
    out = []
    for policy, g in tuned.groupby("policy", sort=False):
        base = recorded.loc[g.workload]
        cost, was = g.cost_per_year.sum(), base.cost_per_year.sum()
        out.append(
            {
                "policy": policy,
                "cost_per_year": cost,
                "replicas_as_recorded_cost_per_year": was,
                "savings_per_year": was - cost,
                "savings_pct": 1 - cost / was if was else np.nan,
                "unmet_demand_at_peak_pct": g.unmet_demand_at_peak_pct.mean(),
                "replicas_as_recorded_unmet_demand_at_peak_pct": base.unmet_demand_at_peak_pct.mean(),
            }
        )
    return pd.DataFrame(out)


def figures(df: pd.DataFrame) -> dict:
    """The summary's figures as compare.json keeps them, unformatted."""

    def records(t: pd.DataFrame) -> list[dict]:
        return [{k: None if pd.isna(v) else v for k, v in r.items()} for r in t.to_dict("records")]

    policies, per = _figures(df)
    kept = {"policies": records(policies), "workloads": records(per)}
    if not (savings := _savings(df)).empty:
        kept["savings"] = records(savings)
    return kept


def compare_summary(df: pd.DataFrame, skipped: list, args) -> str:
    policies, per = _figures(df)
    pct, whole, recovery = _num("{:.1%}"), _num("{:.0f}"), _num("{:.0f}", "none")
    summary = pd.DataFrame(
        {
            "policy": policies.policy,
            "workloads": policies.workloads,
            "unmet demand": policies.unmet_demand_pct.map(pct),
            "unmet demand at peak": policies.unmet_demand_at_peak_pct.map(pct),
            "avg replicas": policies.avg_replicas.map("{:.2f}".format),
            "cost per year": policies.cost_per_year.map("${:,.0f}".format),
            "idle GPU-hours": policies.idle_gpu_hours.map("{:,.1f}".format),
            "cost vs replicas_as_recorded": policies.cost_vs_replicas_as_recorded.map(_num("{:+.1%}")),
            "short of capacity min": policies.short_of_capacity_min.map(whole),
            "fallback min": policies.fallback_min.map(whole),
            "recovery p50 min": policies.recovery_p50_min.map(recovery),
            "recovery p90 min": policies.recovery_p90_min.map(recovery),
        }
    )
    text = f"# Benchmark: {workloads.describe(args.data)}, GPU\n\n" + md_table(summary)
    per = pd.DataFrame(
        {
            "workload": per.workload,
            "policy": per.policy,
            "unmet demand": per.unmet_demand_pct.map(pct),
            "unmet demand at peak": per.unmet_demand_at_peak_pct.map(pct),
            "underprovisioned min": per.underprovisioned_min.map(whole),
            "per-replica throughput": per.per_replica_throughput.map("{:.1f}".format),
            "queue ms per request": per.queue_ms_per_request.map(_num("{:.1f}")),
            "short of capacity min": per.short_of_capacity_min.map(whole),
            "fallback min": per.fallback_min.map(whole),
            "idle GPU-hours": per.idle_gpu_hours.map(_num("{:,.1f}")),
            "cost per year": per.cost_per_year.map("${:,.0f}".format),
            "cost vs replicas_as_recorded": per.cost_vs_replicas_as_recorded.map(_num("{:+.1%}")),
            "recovery p50 min": per.recovery_p50_min.map(recovery),
            "recovery p90 min": per.recovery_p90_min.map(recovery),
        }
    )
    text += "\n## Per workload\n\n" + md_table(per)
    text += (
        "\nPer-replica throughput is the inference rate one replica is taken to serve; queue ms per request, "
        "as recorded, checks that replicas were saturated at it. Underprovisioned minutes are those whose "
        "recorded queue time per request was above the threshold: inference_count is served demand, so in "
        "those minutes demand and unmet demand are understated.\n"
    )
    savings = _savings(df)
    if not savings.empty:
        dollars = "${:,.0f}".format
        text += "\n## Savings estimate\n\n" + md_table(
            pd.DataFrame(
                {
                    "policy": savings.policy,
                    "cost per year": savings.cost_per_year.map(dollars),
                    "replicas_as_recorded cost per year": savings.replicas_as_recorded_cost_per_year.map(
                        dollars
                    ),
                    "savings per year": savings.savings_per_year.map(dollars),
                    "savings": savings.savings_pct.map(_num("{:.1%}")),
                    "unmet demand at peak": savings.unmet_demand_at_peak_pct.map(pct),
                    "replicas_as_recorded unmet demand at peak": savings[
                        "replicas_as_recorded_unmet_demand_at_peak_pct"
                    ].map(pct),
                }
            )
        )
        text += (
            "\nTuning costs a tuned minReplicas from the first minute Thoras or the HPA changes the replicas, "
            "as the operator applies it, so over the observed days its cost is a lower bound.\n"
        )
    tune_days = getattr(args, "tune_days", 0)
    window = f"days {tune_days:g} on" if tune_days else "all days"
    text += f"\n{df.workload.nunique()} workloads scored ({window}), {len(skipped)} skipped.\n"
    nodes = int(df.drop_duplicates("workload").spot_or_reserved_nodes.sum())
    text += f"{nodes} spot or reserved GPU nodes priced on-demand.\n"
    asked = getattr(args, "policies", ())  # as typed, or as compare.json keeps it
    asked = [p.strip() for p in asked.split(",")] if isinstance(asked, str) else asked
    simulated = [p for p in asked if p != "replicas_as_recorded"]
    for p in simulated:
        missing = df.workload.nunique() - df[df.policy == p].workload.nunique()
        if missing:
            text += (
                f"{p} not simulated for {missing} workloads without a recorded GPU fleet (GPU request, "
                "Node capacity, NodeClaim lead times, pod start times and node scale-down delay).\n"
            )
    return text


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
        "--min-days", type=float, default=MIN_DAYS, help="Skip workloads with fewer days of samples than this"
    )
    e.add_argument(
        "--underprovisioned-queue-ms",
        type=float,
        default=QUEUE_MS,
        help="Queue time per request above which a minute's demand is served demand only",
    )
    e.set_defaults(fn=cmd_extract_gpu_collector)


HPA_FLAGS = {
    "target_utilization": (float, "Target inference rate per replica, a share of the per-replica throughput"),
    "lag_min": (int, "Minutes between demand and the metric the scaler reads"),
    "scale_down_stabilization_min": (int, "Minutes of recommendations a scale-down takes the highest of"),
    "tolerance": (float, "Ratio to target within which replicas don't change"),
    "min_replicas": (int, "Fewest replicas"),
    "max_replicas": (int, "Most replicas (default: no limit)"),
}


def add_arguments(command: str, p) -> None:
    if command != "compare":
        return
    g = p.add_argument_group("GPU sources")
    g.add_argument(
        "--policies",
        help="Comma-separated GPU policies to score; simulated ones need the recorded GPU fleet, "
        "thoras needs forecasts (default: all of them, thoras when OUT holds forecasts)",
    )
    g.add_argument("--seed", type=int, default=0, help="Seed of the simulated lead-time and pod-start draws")
    g.add_argument(
        "--per-replica-throughput",
        type=float,
        help="Inferences a second one replica serves (default: estimated per workload from the recording)",
    )
    g.add_argument(
        "--per-replica-throughput-file",
        type=Path,
        help="CSV of workload,per_replica_throughput; a workload in it takes its value over the others",
    )
    g.add_argument(
        "--node-scale-down-delay-min",
        type=int,
        help="Minutes an empty GPU node is kept (Karpenter consolidateAfter; default: the recorded median)",
    )
    for knob, (kind, text) in HPA_FLAGS.items():
        default = getattr(HPA, knob)
        g.add_argument(
            f"--hpa-{knob.replace('_', '-')}",
            type=kind,
            default=default,
            help=f"hpa_inference: {text}" + (f" (default {default:g})" if default is not None else ""),
        )
    t = p.add_argument_group("thoras (spec.horizontal of the AST; the HPA under it takes the --hpa-* flags)")
    t.add_argument(
        "--thoras-forecast-blocks",
        default="15m",
        help="model.forecast_blocks: the stored forecasts' horizon to read (default 15m)",
    )
    t.add_argument(
        "--thoras-forecast-interval",
        help="model.forecast_interval, at most forecast_blocks (default: as often as forecasts were made)",
    )
    t.add_argument(
        "--thoras-forecast-buffer-percentage",
        default="0%",
        help="model.forecast_buffer_percentage (default 0%%)",
    )
    t.add_argument("--thoras-mode", choices=sorted(MODE_THRESHOLDS), default="balanced", help="model.mode")
    t.add_argument("--thoras-group", help="model.group, recorded only: the forecaster stands for the engine")
    t.add_argument("--thoras-min-replicas", type=int, help="minReplicas (default: the HPA's)")
    t.add_argument("--thoras-max-replicas", type=int, help="maxReplicas (default: the HPA's)")
    t.add_argument("--thoras-multiple-of", type=int, help="multipleOf")
    t.add_argument(
        "--thoras-scale-up-percent",
        type=int,
        help="scaling_behavior.scale_up percent (default: the mode's, when neither threshold is given)",
    )
    t.add_argument(
        "--thoras-scale-down-percent",
        type=int,
        help="scaling_behavior.scale_down percent (default: the mode's, when neither threshold is given)",
    )


def _duration_min(text: str) -> int:
    """Whole minutes of an AST duration ("15m", "1.5h", "1h30m"), or of bare minutes."""

    if text.strip().isdigit():
        return int(text)
    parts = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:0s)?", text.strip())
    if not parts or not any(parts.groups()):
        raise ValueError(f"{text!r} is not a duration in minutes or hours, e.g. 15m or 1.5h")
    minutes = float(parts[1] or 0) * 60 + float(parts[2] or 0)
    if minutes <= 0 or minutes != int(minutes):
        raise ValueError(f"{text!r} is not a positive number of whole minutes")
    return int(minutes)


def _percentage(text: str) -> float:
    """forecast_buffer_percentage as a fraction: "10%" or 10 is 0.1."""
    return float(str(text).strip().removesuffix("%")) / 100


def options(command: str, args) -> dict:
    if command != "compare":
        return {}
    if args.tune_days and args.tuning != "replay":
        raise SystemExit(f"--tuning {args.tuning} is for cpu workloads; gpu tunes by replay")
    given = args.per_replica_throughput_file
    versions = forecasts.stored_versions(Path(args.out))
    forecast = bool(versions)
    if args.policies is None:
        policies = list(POLICIES if forecast and not args.baselines_only else BASELINES)
    else:
        policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    if unknown := sorted(set(policies) - set(POLICIES)):
        raise SystemExit(f"unknown GPU policy {', '.join(unknown)}; one of {', '.join(POLICIES)}")
    if args.baselines_only:
        policies = [p for p in policies if p != "thoras"]
    if "thoras" in policies and not forecast:
        raise SystemExit(
            f"thoras needs forecasts in {args.out}; run forecast first, or pass --baselines-only"
        )
    args.policies = ",".join(policies)  # as the summary reads them
    return {
        "policies": policies,
        "seed": args.seed,
        "per_replica_throughput": args.per_replica_throughput,
        "per_replica_throughput_file": str(given.expanduser().resolve()) if given else None,
        "node_scale_down_delay_min": args.node_scale_down_delay_min,
        "hpa": {knob: getattr(args, f"hpa_{knob}") for knob in HPA_FLAGS},
        "thoras": _thoras_options(args),
        "forecaster_version": next(iter(versions)) if "thoras" in policies and len(versions) == 1 else None,
    }


def _thoras_options(args) -> dict:
    try:
        blocks = _duration_min(args.thoras_forecast_blocks)
        interval = _duration_min(args.thoras_forecast_interval) if args.thoras_forecast_interval else None
        buffer = _percentage(args.thoras_forecast_buffer_percentage)
    except ValueError as e:
        raise SystemExit(f"thoras: {e}")
    if interval is not None and interval > blocks:
        raise SystemExit("thoras: forecast_interval must be less than or equal to forecast_blocks")
    return {
        "forecast_blocks": blocks,
        "forecast_interval": interval,
        "forecast_buffer_percentage": buffer,
        "mode": args.thoras_mode,
        "group": args.thoras_group,
        "min_replicas": args.thoras_min_replicas,
        "max_replicas": args.thoras_max_replicas,
        "multiple_of": args.thoras_multiple_of,
        "scale_up_percent": args.thoras_scale_up_percent,
        "scale_down_percent": args.thoras_scale_down_percent,
    }


TYPE = WorkloadType(
    name="gpu",
    metrics=("demand",),
    load=load,
    unloadable="no Triton samples",
    comparisons={"compare": compare},
    summaries={"compare": compare_summary},
    figures={"compare": figures},
    add_commands=add_commands,
    add_arguments=add_arguments,
    options=options,
    per_blocks=True,
    candidates=candidates,
    limits=dict(tuning.PROFILES),
)
