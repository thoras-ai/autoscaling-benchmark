"""
Savings Preview exports (github.com/thoras-ai/savings-preview) as a source.

`savings-preview` reads a cluster's usage history and writes it as OTLP-JSON
(contract 1.0.0, or 1.4.0 for several clusters). `extract` turns the
full-resolution file, `savings-preview.otlp.json`, into the dataset layout
`--data` reads:

    OUT/workloads/<name>.parquet   one row per workload, of workload_type "cpu"
    OUT/usage/<name>.parquet       per-pod usage per minute

A workload here is one container of a deployment or statefulset, named
cluster/namespace/kind/name/container, since requests are set per container.
Usage is the mean across the workload's pods, as the contract defines it and
as the traces are read; over steps longer than a minute, the step's peak
where the export has one. Requests and limits are the values held longest
while the container ran (a limit set for under half that time counts as none);
replica counts are the median. A step without both CPU and memory usage means
the container was not running: it stays empty, and `gap_pct` counts it.
Containers with under `min_days` of usage (default one), or not running for over 5% of their
window, are skipped, since every policy is charged for every minute. Readings
more often than once a minute, as from polling metrics-server, are averaged
per minute.

The usage file also keeps what the cluster actually ran, minute by minute:
`recorded_cpu_request`, `recorded_memory_request`, `recorded_cpu_limit`,
`recorded_memory_limit`, `recorded_replicas` and `recorded_oom_kills`. When
another autoscaler manages the requests, these are its decisions, which the
`requests_as_recorded` policy replays.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

VERSIONS = ("1.0.0", "1.4.0")
MAX_GAP = 0.05
LIMIT_COVER = 0.5
USAGE = {"cpu": "container.cpu.usage", "memory": "container.memory.working_set"}
PEAKS = {"cpu": "thoras.container.cpu.usage.max", "memory": "thoras.container.memory.working_set.max"}
LEVELS = {
    "cpu_request": "k8s.container.cpu.request.desired",
    "memory_request": "k8s.container.memory.request.desired",
    "cpu_limit": "k8s.container.cpu.limit.desired",
    "memory_limit": "k8s.container.memory.limit.desired",
}
OOM_KILLS = "thoras.container.oom_kills"
RECORDED = [*LEVELS, "replicas", "oom_kills"]  # usage columns `recorded_<name>`, per minute
REPLICAS = {"deployment": "k8s.deployment.pod.desired", "statefulset": "k8s.statefulset.pod.desired"}


def _value(v: dict):
    if "arrayValue" in v:
        return [_value(x) for x in v["arrayValue"].get("values", [])]
    ((kind, x),) = v.items()
    return int(x) if kind == "intValue" else x


def _attrs(resource: dict) -> dict:
    return {a["key"]: _value(a["value"]) for a in resource.get("attributes", [])}


def _points(metric: dict) -> pd.Series:
    body = metric.get("gauge") or metric.get("sum") or {}
    pts = body.get("dataPoints", [])
    t = pd.to_datetime([int(p["timeUnixNano"]) for p in pts], unit="ns", utc=True)
    v = [float(p["asDouble"]) if "asDouble" in p else float(p["asInt"]) for p in pts]
    return pd.Series(v, index=t, dtype=float).sort_index()


def _workload_key(a: dict) -> tuple[str, str, str, str] | None:
    for kind in REPLICAS:
        if f"k8s.{kind}.name" in a:
            return a.get("k8s.cluster.name", ""), a["k8s.namespace.name"], kind, a[f"k8s.{kind}.name"]
    return None


def _on_grid(s: pd.Series, grid: pd.DatetimeIndex, step: pd.Timedelta, held: bool) -> pd.Series:
    """A level series at every grid time. A held series keeps each value until
    the next point, and its last point for one step; a dense one has a value
    only where it has a point."""
    if s.empty:
        return pd.Series(np.nan, index=grid)
    if not held:
        return s.reindex(grid)
    out = s.reindex(grid, method="ffill")
    out[grid >= s.index[-1] + step] = np.nan
    out[grid < s.index[0]] = np.nan
    return out


def read(path: Path, min_days: float = 1.0) -> tuple[list[dict], list[tuple[str, str]]]:
    """Workloads of one export, each a dict with `usage` (1-minute DataFrame)
    and the workload table's columns, and the (workload, reason) pairs skipped."""
    data = json.loads(Path(path).read_text())
    resources = data.get("resourceMetrics", [])
    for r in resources:
        for sm in r.get("scopeMetrics", []):
            version = sm.get("scope", {}).get("version")
            if version not in VERSIONS:
                raise ValueError(f"{path}: contract version {version!r}, expected one of {VERSIONS}")

    replicas: dict[tuple, pd.Series] = {}
    containers, cluster_errors = [], []
    for r in resources:
        a = _attrs(r.get("resource", {}))
        if "thoras.cluster.error" in a:
            cluster_errors.append(
                (a.get("k8s.cluster.name", ""), f"cluster not read: {a['thoras.cluster.error']}")
            )
            continue
        if "thoras.source_step_seconds" in a:
            raise ValueError(
                f"{path} is a compact file (15-minute steps); extract savings-preview.otlp.json, "
                "the full-resolution file savings-preview writes beside it"
            )
        key = _workload_key(a)
        if key is None:  # node resource
            continue
        metrics = {m["name"]: m for sm in r.get("scopeMetrics", []) for m in sm.get("metrics", [])}
        if "k8s.container.name" in a:
            containers.append((key, a, metrics))
        elif REPLICAS[key[2]] in metrics:
            replicas[key] = _points(metrics[REPLICAS[key[2]]])
            replicas[key].attrs["held"] = REPLICAS[key[2]] in a.get("thoras.held_metrics", [])

    rows, skipped = [], cluster_errors
    kills_recorded = any(OOM_KILLS in m for _, _, m in containers)  # else the export has no kill counts
    for key, a, metrics in containers:
        name = "/".join([*key, a["k8s.container.name"]])
        step_s = int(a.get("thoras.step_seconds", 0))
        if a.get("thoras.step_spans"):
            skipped.append((name, "mixed steps (thoras.step_spans) are not read yet"))
            continue
        if step_s <= 0 or (step_s % 60 and 60 % step_s):
            skipped.append((name, f"step of {step_s}s neither divides nor is whole minutes"))
            continue
        roll = step_s < 60  # polled metrics-server: readings within a minute become one

        def points(m: str, how: str = "last") -> pd.Series:
            s = _points(metrics[m])
            return s.resample("1min").agg(how).dropna() if roll else s

        missing = [m for m in (*USAGE.values(), *list(LEVELS.values())[:2]) if m not in metrics]
        if missing:
            skipped.append((name, f"missing {', '.join(missing)}"))
            continue
        source_step = pd.Timedelta(seconds=step_s)
        step_s = max(step_s, 60)
        step = pd.Timedelta(seconds=step_s)
        # Over steps longer than a minute, the step's peak where the export has it, as the
        # Google trace is read: a mean over 5 minutes understates the minute that throttles.
        use = {k: PEAKS[k] if step_s > 60 and PEAKS[k] in metrics else m for k, m in USAGE.items()}
        usage = pd.DataFrame({k: points(m, "max" if m in PEAKS.values() else "mean") for k, m in use.items()})
        usage = usage.dropna()
        if usage.empty:
            skipped.append((name, "no minute with both CPU and memory usage"))
            continue
        grid = pd.date_range(usage.index[0], usage.index[-1], freq=step)
        gap_pct = 1 - len(usage) / len(grid)
        if len(usage) * max(step_s, 60) < min_days * 86_400:
            skipped.append((name, f"under {min_days:g}d of usage"))
            continue
        if gap_pct > MAX_GAP:
            skipped.append((name, f"not running for {gap_pct:.0%} of its window"))
            continue
        held = set(a.get("thoras.held_metrics", []))
        levels = {
            k: _on_grid(points(m), grid, step, m in held) if m in metrics else None for k, m in LEVELS.items()
        }
        reps = replicas.get(key)
        rep = None
        if reps is not None:
            rep = _on_grid(
                reps.resample("1min").last().dropna() if roll else reps, grid, step, reps.attrs["held"]
            )
        on = usage.reindex(grid).notna().all(axis=1)
        if rep is None or rep[on].dropna().empty:
            skipped.append((name, f"no replica count ({REPLICAS[key[2]]})"))
            continue

        def held_most(s: pd.Series | None, cover: float = 0.0) -> float | None:
            """The value held for the most running steps; None when set for
            under `cover` of them."""
            if s is None or s[on].dropna().empty or s[on].notna().mean() < cover:
                return None
            ran = s[on].dropna()
            counts = ran.value_counts()
            tied = counts.index[counts == counts.max()]
            return float(ran[ran.isin(tied)].iloc[-1])  # a tie goes to the later value

        cpu_request, memory_request = held_most(levels["cpu_request"]), held_most(levels["memory_request"])
        if not cpu_request or not memory_request:
            skipped.append((name, "no CPU or memory request set"))
            continue
        replica_count = float(rep[on].median())
        if not replica_count:
            skipped.append((name, "zero replicas"))
            continue
        step_min = step_s // 60
        minute = pd.date_range(grid[0], grid[-1] + step - pd.Timedelta(minutes=1), freq="1min")
        u = usage.reindex(grid).reindex(minute, method="ffill", limit=step_min - 1)  # gaps: not running
        u.index.name = "timestamp"
        for k, s in (levels | {"replicas": rep}).items():
            u[f"recorded_{k}"] = (
                np.nan if s is None else s.reindex(minute, method="ffill", limit=step_min - 1)
            )
        u["recorded_oom_kills"] = 0.0 if kills_recorded else np.nan
        if OOM_KILLS in metrics:  # a point counts the kills in the step that ends at it
            kills = _points(metrics[OOM_KILLS])
            at = kills.index - source_step
            at = minute[0] + (at - minute[0]).floor("1min")  # onto the usage minutes, whatever their second
            kills = kills.groupby(at).sum()  # kills in steps outside the usage are dropped
            u["recorded_oom_kills"] = kills.reindex(minute).fillna(0.0)
        rows.append(
            {
                "workload": name,
                "usage": u,
                "cpu_request": cpu_request,
                "memory_request": memory_request,
                "cpu_limit": held_most(levels["cpu_limit"], LIMIT_COVER) or None,
                "memory_limit": held_most(levels["memory_limit"], LIMIT_COVER) or None,
                "replicas": replica_count,
                "resolution_min": step_min,
                "gap_pct": gap_pct,
                "source": a.get("thoras.source"),
            }
        )
    return rows, skipped


def extract(path: Path, out: Path, name: str, min_days: float = 1.0) -> tuple[int, list[tuple[str, str]]]:
    """Write OUT/workloads/<name>.parquet and OUT/usage/<name>.parquet. Writes
    nothing when no container could be read."""
    rows, skipped = read(path, min_days=min_days)
    if not rows:
        return 0, skipped
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "usage"} for r in rows])
    table = table.assign(trace=name, workload_type="cpu")
    usage = pd.concat(
        [r["usage"].reset_index().assign(trace=name, workload=r["workload"]) for r in rows], ignore_index=True
    )[["trace", "workload", "timestamp", "cpu", "memory", *(f"recorded_{k}" for k in RECORDED)]]
    for kind, df in (("workloads", table), ("usage", usage)):
        (out / kind).mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / kind / f"{name}.parquet", index=False)
    return len(rows), skipped
