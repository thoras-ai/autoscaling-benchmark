"""
Workloads to replay: per-pod usage on a 1-minute grid plus the requests,
limits and replica count they were running with.

A source is a directory written by one of the `extract-*` commands. `names(source)` lists workloads, `load(source,
name)` returns one, or None when it has no CPU or memory request to compare
against.
"""

from __future__ import annotations

from dataclasses import dataclass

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


def _check(source: str) -> None:
    if not alibaba.is_extract(source):
        raise ValueError(f"{source} is not a directory written by an extract-* command")


def describe(source: str) -> str:
    _check(source)
    return alibaba.trace_name(source)


def names(source: str) -> list[str]:
    _check(source)
    return alibaba.list_apps(source)


def load(source: str, name: str) -> Workload | None:
    usage, ctx = alibaba.load(source, name)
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
    )
