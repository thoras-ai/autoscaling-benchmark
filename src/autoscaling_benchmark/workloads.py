"""
Workloads to replay: per-pod usage on a 1-minute grid plus the requests,
limits and replica count they were running with.

A source is a directory written by one of the `extract-*` commands, or a
dataset usage file (usage/<trace>.parquet, beside workloads/<trace>.parquet).
`workload_type(source)` names the type of its workloads, `names(source)`
lists them, `load(source, name)` returns one, or None when it has no CPU or
memory request to compare against.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import alibaba


@dataclass
class Workload:
    name: str
    usage: pd.DataFrame  # 1-minute index; cpu in cores, memory in bytes, per pod
    cpu_request: float
    memory_request: float
    cpu_limit: float | None
    memory_limit: float | None
    replicas: float
    # A reading at minute t summarizes [t, t + resolution_min), so a decision
    # that uses it can apply no earlier than t + resolution_min.
    resolution_min: int = 1
    # What the cluster ran, per minute on the usage index (savings-preview
    # exports only): cpu_request, memory_request, cpu_limit, memory_limit,
    # replicas, oom_kills. NaN where not known.
    recorded: pd.DataFrame | None = None

    @property
    def n(self) -> int:
        return len(self.usage)

    @property
    def cpu(self) -> np.ndarray:
        return self.usage["cpu"].to_numpy(dtype=float)

    @property
    def memory(self) -> np.ndarray:
        return self.usage["memory"].to_numpy(dtype=float)

    @property
    def replica_series(self) -> np.ndarray:
        return np.full(self.n, max(self.replicas, 1.0))

    @property
    def cpu_limit_ratio(self) -> float | None:
        return self.cpu_limit / self.cpu_request if self.cpu_limit else None

    @property
    def memory_limit_ratio(self) -> float | None:
        return self.memory_limit / self.memory_request if self.memory_limit else None

    def series(self, metric: str) -> pd.DataFrame:
        """One metric as the forecaster expects it: a `target` column."""
        return self.usage[[metric]].dropna().rename(columns={metric: "target"})


def _is_dataset(source: str) -> bool:
    return source.endswith(".parquet")


def _check(source: str) -> None:
    if not _is_dataset(source) and not alibaba.is_extract(source):
        raise ValueError(f"{source} is neither an extract-* directory nor a dataset usage file")


@cache
def _dataset(source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = Path(source)
    table = pd.read_parquet(p.parent.parent / "workloads" / p.name).set_index("workload")
    return table, pd.read_parquet(source)


def describe(source: str) -> str:
    _check(source)
    return Path(source).stem if _is_dataset(source) else alibaba.trace_name(source)


def workload_type(source: str) -> str:
    """The type of the source's workloads, from its workloads table; a source
    written without one, and every extract-* directory, is "cpu"."""
    _check(source)
    table = _dataset(source)[0] if _is_dataset(source) else None
    if table is None or "workload_type" not in table:
        return "cpu"
    found = sorted(set(table["workload_type"].fillna("cpu")))
    if len(found) > 1:
        raise ValueError(
            f"{source} mixes workload types {', '.join(found)}; extract each type to its own source"
        )
    return found[0] if found else "cpu"


def names(source: str) -> list[str]:
    _check(source)
    return list(_dataset(source)[0].index) if _is_dataset(source) else alibaba.list_apps(source)


def _load_dataset(source: str, name: str) -> tuple[pd.DataFrame, dict]:
    table, usage = _dataset(source)
    u = usage[usage.workload == name].set_index("timestamp")
    rec = [c for c in u.columns if c.startswith("recorded_")]
    recorded = u[rec].rename(columns=lambda c: c.removeprefix("recorded_")) if rec else None
    row = table.loc[name]
    ctx = {k: (None if pd.isna(v) else v) for k, v in row.items()}
    return u[["cpu", "memory"]], ctx | {"slot_min": row["resolution_min"], "recorded": recorded}


def load(source: str, name: str) -> Workload | None:
    usage, ctx = (_load_dataset if _is_dataset(source) else alibaba.load)(source, name)
    if not ctx.get("cpu_request") or not ctx.get("memory_request"):
        return None
    return Workload(
        name=name,
        usage=usage,
        cpu_request=float(ctx["cpu_request"]),
        memory_request=float(ctx["memory_request"]),
        cpu_limit=float(ctx["cpu_limit"]) if ctx.get("cpu_limit") else None,
        memory_limit=float(ctx["memory_limit"]) if ctx.get("memory_limit") else None,
        replicas=float(ctx.get("replicas") or 1.0),
        resolution_min=int(ctx.get("slot_min") or 1),
        recorded=ctx.get("recorded"),
    )
