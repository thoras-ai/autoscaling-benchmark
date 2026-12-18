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
    OUT/nodes/<name>.parquet       each workload's GPU nodes, per minute billed or serving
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
which the counter holds what it counted since.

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
under `--min-days` of samples (default one), or with over 5% of its window in gaps; and a
pod with Triton samples but no transition rows in the export's range, whose
owner is then unknown.

GPU nodes follow GPU-DEV.md's stages, Scaled → Launched → Registered →
Initialized → Serving: Launched, Registered and Initialized are the
NodeClaim's conditions turning True (its Ready where Initialized is missing),
and Serving is the first GPU pod on its node turning Ready. A node is billed
from Launched until its NodeClaim is deleted. A NodeClaim's node pool,
instance type and capacity type are read from its transition rows. Per
minute, the usage file also keeps, for the nodes the workload's pods ran on,
`recorded_gpu_nodes/<pool>/<instance type>` billed and `recorded_node_launches`;
for the cluster, `recorded_insufficient_capacity/<pool>/<instance type>`, the
InsufficientCapacityError Events on NodeClaims; for the workload's pods,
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
its creation to each stage, and node scale-down delay (its last GPU pod
deleted to its deletion, the effect of Karpenter `consolidateAfter`); and pod
start times, created to Ready.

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
on a source that recorded no GPU NodeClaims.

Every workload is also costed at GPU node prices (`fleet_scores`):
`cost_per_year`, `idle_gpu_hours`, the `cloud` its nodes ran on and
`spot_or_reserved_nodes`, all priced on-demand, and 0 on no cloud without
billed GPU nodes. Prices are the
bundled gpu_prices.json (EC2 on-demand, us-east-1, as the Thoras product
prices nodes), with any `--gpu-prices` file's instance types in their place;
a workload on an unpriced instance type is skipped.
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
            elif (cond == ("Ready", "False") or r.transition == "deleting") and ready_since is not None:
                add(ready, ready_since, at)
                add_fallback(uid, ready_since, at)
                ready_since = None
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
    for _, g in rows.assign(first_seen_at=lambda d: pd.to_datetime(d.first_seen_at)).groupby("object_uid"):
        g = g.sort_values("generation")
        for i, r in enumerate(g.itertuples()):
            until = g.first_seen_at.iloc[i + 1] if i + 1 < len(g) else pd.to_datetime(r.deleted_at)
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


def _billed(claims: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """GPU nodes billed per minute of `grid`, from Launched until the NodeClaim
    is deleted, by node pool and instance type, and the nodes launched in each
    minute. A NodeClaim without a created row was launched before the export."""
    launches = np.zeros(len(grid), int)
    columns = {"recorded_node_launches": launches}
    for c in claims.itertuples():
        billed = _billed_minutes(c, grid)
        if billed is None:
            continue
        if c.Launched is not None and grid[0] <= c.Launched < grid[-1] + pd.Timedelta(1, "min"):
            launches[grid.searchsorted(c.Launched, side="right") - 1] += 1
        key = f"recorded_gpu_nodes/{c.nodepool}/{c.instance_type}"
        columns.setdefault(key, np.zeros(len(grid), int))[billed] += 1
    return pd.DataFrame(columns, index=grid)


def _billed_minutes(claim, grid: pd.DatetimeIndex) -> slice | None:
    """The minutes of `grid` a NodeClaim is billed, from Launched until it is
    deleted. One without a created row was launched before the export."""
    since = claim.Launched if claim.Launched is not None else (grid[0] if claim.created is None else None)
    if since is None:
        return None
    until = grid.searchsorted(claim.deleted) if claim.deleted is not None else len(grid)
    return slice(grid.searchsorted(since), until)


NODE_COLUMNS = ["timestamp", "node", "nodepool", "instance_type", "capacity_type", "billed", "serving"]


def _nodes(claims: pd.DataFrame, pods: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """A row per GPU node and minute of `grid` it was billed or serving: billed
    from Launched until its NodeClaim is deleted, serving while one of `pods`
    on it (by its `node` column) is Ready."""
    parts = []
    for c in claims.itertuples():
        billed = np.zeros(len(grid), bool)
        if (minutes := _billed_minutes(c, grid)) is not None:
            billed[minutes] = True
        on_node = pods[pods.node == c.node_name]
        serving = _replicas(on_node, grid).recorded_ready_replicas.to_numpy() > 0
        keep = billed | serving
        parts.append(
            pd.DataFrame(
                {
                    "timestamp": grid[keep],
                    "node": c.name,
                    "nodepool": c.nodepool,
                    "instance_type": c.instance_type,
                    "capacity_type": c.capacity_type,
                    "billed": billed[keep],
                    "serving": serving[keep],
                }
            )
        )
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=NODE_COLUMNS)


def _fleet(claims, pools, nodes, pods, workload_of) -> dict:
    """The recorded fleet facts of a source."""
    serving, last_pod_deleted = {}, {}  # node -> first pod Ready, last pod deleted
    starts, requests = [], {}
    for uid, rows in pods.groupby("object_uid"):
        node, w = _attribute(rows, "node_name"), workload_of.get(uid)
        created, ready = _time(rows, "created"), _time(rows, "condition", "Ready")
        gone = _time(rows, "deleted") or _time(rows, "deleting")
        if node and ready is not None:
            serving[node] = min(serving.get(node, ready), ready)
        if node and gone is not None:
            last_pod_deleted[node] = max(last_pod_deleted.get(node, gone), gone)
        if created is not None and ready is not None:
            starts.append(
                {"workload": w, "pod": rows.object_name.iloc[0], "seconds": (ready - created).total_seconds()}
            )
        if w and (n := _attribute(rows, "request/nvidia.com/gpu")):
            requests[w] = max(requests.get(w, 0), int(n))

    def seconds(a, b):
        return None if a is None or b is None or b < a else (b - a).total_seconds()

    nodeclaims = []
    for c in claims.itertuples():
        at = {
            "Launched": c.Launched,
            "Registered": c.Registered,
            "Initialized": c.Initialized,
            "Serving": serving.get(c.node_name) if c.node_name else None,
        }
        if at["Serving"] is not None and c.created is not None and at["Serving"] < c.created:
            at["Serving"] = None
        nodeclaims.append(
            {
                "name": c.name,
                "nodepool": c.nodepool,
                "instance_type": c.instance_type,
                "capacity_type": c.capacity_type,
                "node_name": c.node_name,
                "lead_time_s": {stage: seconds(c.created, at[stage]) for stage in STAGES},
                "scale_down_delay_s": seconds(last_pod_deleted.get(c.node_name), c.deleted),
            }
        )
    capacity = {}
    if not nodes.empty:
        for r in nodes[(nodes.object_kind == "Node") & (nodes.instance_type != "")].itertuples():
            capacity[r.instance_type] = max(capacity.get(r.instance_type, 0), int(r.gpu_capacity))

    def iso(t):
        return None if t is None or pd.isna(t) else t.isoformat()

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
        transitioned_at=lambda d: pd.to_datetime(d.transitioned_at)
    )
    pods = transitions[transitions.object_kind == "Pod"]
    samples = _rows(bundle, "gpu_triton_samples")
    if samples.empty:
        samples = pd.DataFrame(columns=[*SERIES, "time", *COUNTERS.values()])
    samples = samples.assign(time=lambda d: pd.to_datetime(d.time))
    events = _rows(bundle, "gpu_k8s_events")
    if not events.empty:
        events = events.assign(
            first_seen_at=pd.to_datetime(events.first_seen_at),
            last_seen_at=pd.to_datetime(events.last_seen_at),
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
    pool_of = {c.node_name: c.nodepool for c in claims.itertuples() if c.node_name}
    is_ice = events.reason.eq("InsufficientCapacityError") if not events.empty else None

    table, usage, fleet_minutes = [], [], []
    for w, s in samples.dropna(subset=["workload"]).groupby("workload"):
        if not gpus.get(w, 0) > 0:
            skipped.append((w, "no GPU request"))
            continue
        counts, resolution = _demand(s)
        grid = counts.index
        gap = grid.isin(gaps.tz_convert(grid.tz))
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
        nodes = {node_of[uid] for uid in mine.object_uid.unique()} - {""}
        u = u.join(_billed(claims[claims.node_name.isin(nodes)], grid))
        mine = mine.assign(node=mine.object_uid.map(node_of))
        fleet_minutes.append(_nodes(claims[claims.node_name.isin(nodes)], mine, grid).assign(workload=w))
        if is_ice is not None:
            ice = events[is_ice & (events.involved_kind == "NodeClaim")]
            for (pool, itype), e in ice.groupby(
                [
                    ice.involved_uid.map(claims.nodepool).fillna(""),
                    ice.involved_uid.map(claims.instance_type).fillna(""),
                ]
            ):
                u[f"recorded_insufficient_capacity/{pool}/{itype}"] = _spread(e, grid)
            failed = events[
                events.reason.eq("FailedScheduling")
                & events.message.str.contains("nvidia.com/", regex=False)
                & events.involved_uid.isin(mine.object_uid)
            ]
            u["recorded_failed_scheduling"] = _spread(failed, grid)
        u["recorded_failures"] = counts.failures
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
        claims, pools, _rows(bundle, "gpu_nodes"), pods, {u: w for u, w in by_uid.items() if w in kept}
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
    """Cost and idle GPU-hours of a GPU fleet over the minutes of `held_gpus`,
    the GPUs its serving replicas hold in each, whether the fleet was recorded
    or simulated. `nodes` has a row per node and minute it was billed or
    serving (NODE_COLUMNS).

    `cost_per_year` is billed node-hours at the instance type's on-demand
    price, scaled to a year, on the one cloud whose prices list the fleet's
    instance types; spot and reserved nodes are priced on-demand too and
    counted in `spot_or_reserved_nodes`. `idle_gpu_hours` are GPU-hours on
    billed nodes not held by a serving replica, at `gpu_capacity` GPUs a node
    (time-sliced slots); empty when a type's capacity or the GPUs held are
    unknown. A fleet with an unpriced instance type raises Skip; one with no
    billed nodes scores 0 on no cloud."""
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
    hourly = billed.instance_type.map(lambda t: prices[cloud_of[t]][t])
    idle = np.nan
    if all(t in gpu_capacity for t in set(nodes.instance_type)) and held_gpus.notna().all():

        def gpus(rows):
            per_node = rows.instance_type.map(gpu_capacity)
            return per_node.groupby(rows.timestamp).sum().reindex(held_gpus.index, fill_value=0)

        held = np.minimum(held_gpus, gpus(nodes[nodes.serving]))
        idle = float((gpus(billed) - held).clip(lower=0).sum() / 60)
    return {
        "cloud": clouds[0],
        "cost_per_year": float(hourly.sum() / len(held_gpus) * HOURS_PER_YEAR),
        "idle_gpu_hours": idle,
        "spot_or_reserved_nodes": billed[billed.capacity_type.isin(SPOT_OR_RESERVED)].node.nunique(),
    }


def compare(w: Workload, out: Path, gpu_prices: str | None = None, **_) -> list[dict]:
    sampled = w.usage.demand.notna()
    r = w.recorded[sampled]
    demand = w.usage.demand[sampled].to_numpy(dtype=float)
    ready = r.ready_replicas.to_numpy(dtype=float)
    serving = ready > 0
    throughput = float(np.percentile(demand[serving] / ready[serving], 95))
    unmet = np.maximum(demand - ready * throughput, 0.0)
    peak = demand >= np.percentile(demand, 95)
    row = {
        "workload": w.name,
        "policy": "replicas_as_recorded",
        "days": len(demand) / 1440,
        "per_replica_throughput": throughput,
        "unmet_demand_pct": unmet.sum() / demand.sum(),
        "unmet_demand_at_peak_pct": unmet[peak].sum() / demand[peak].sum(),
        "avg_replicas": ready.mean(),
    }
    nodes = w.nodes if w.nodes is not None else pd.DataFrame(columns=NODE_COLUMNS)
    request = (w.fleet or {}).get("gpu_request", {}).get(w.name, np.nan)
    capacity = (w.fleet or {}).get("gpu_capacity", {})
    row |= fleet_scores(nodes, r.ready_replicas * request, capacity, prices(gpu_prices))
    pending = r.pending_replicas.to_numpy() > 0
    refused = r.filter(like="insufficient_capacity/").sum(axis=1).to_numpy() > 0
    row |= {
        "short_of_capacity_min": int(pending.sum()),
        "insufficient_capacity_min": int((pending & refused).sum()),
        "fallback_min": int((r.fallback_replicas.to_numpy() > 0).sum()),
        "node_launches": int(r.node_launches.sum()),
        "avg_gpu_nodes": r.filter(like="gpu_nodes/").sum(axis=1).mean(),
        "recorded_failures": r.failures.sum(),
    }
    return [row]


def compare_summary(df: pd.DataFrame, skipped: list, args) -> str:
    g = df.groupby("policy", sort=False)
    summary = pd.DataFrame(
        {
            "workloads": g.workload.nunique(),
            "unmet demand": g.unmet_demand_pct.mean().map("{:.1%}".format),
            "unmet demand at peak": g.unmet_demand_at_peak_pct.mean().map("{:.1%}".format),
            "avg replicas": g.avg_replicas.mean().map("{:.2f}".format),
        }
    )
    summary["cost per year"] = g.cost_per_year.sum().map("${:,.0f}".format)
    summary["idle GPU-hours"] = g.idle_gpu_hours.sum(min_count=1).map("{:,.1f}".format)
    text = f"# Benchmark: {workloads.describe(args.data)}, GPU\n\n" + md_table(summary.reset_index())
    text += f"\n{df.workload.nunique()} workloads scored (all days), {len(skipped)} skipped.\n"
    nodes = int(df.drop_duplicates("workload").spot_or_reserved_nodes.sum())
    text += f"{nodes} spot or reserved GPU nodes priced on-demand.\n"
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


TYPE = WorkloadType(
    name="gpu",
    metrics=("demand",),
    load=load,
    unloadable="no Triton samples",
    comparisons={"compare": compare},
    summaries={"compare": compare_summary},
    add_commands=add_commands,
)
