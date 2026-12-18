"""
Workload types and the per-workload runner every type shares.

A workload type is what differs between kinds of workload: how its sources
are extracted and loaded, the metrics it forecasts, its policies, scores and
tuning (inside its comparisons), and its section of each summary. The
command line, the worker pool, the settings and skipped files, stored
forecasts and forecaster versions, the observation window and writing the
results are the same for every type.

A source names its type in its workloads table (`workload_type`); see
`workloads.workload_type`. A loaded workload has at least `name`, `usage` (a
1-minute DataFrame, which stored forecasts are fingerprinted from) and
`series(metric)` (the `target` series the forecaster reads).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

from . import forecasts, scenarios, tuning, workloads


class Skip(Exception):
    """This workload can't be scored by this comparison."""


@dataclass(frozen=True)
class WorkloadType:
    name: str
    metrics: tuple[str, ...]  # forecast per workload and mode
    load: Callable  # (source, name) -> workload, or None when it can't be scored
    unloadable: str  # the skip reason when `load` returns None
    # command -> fn(workload, out, **opts) -> rows; raises Skip
    comparisons: dict[str, Callable] = field(default_factory=dict)
    # command -> fn(rows, skipped, args) -> Markdown summary
    summaries: dict[str, Callable] = field(default_factory=dict)
    # command -> fn(rows) -> the summary's figures, kept in <command>.json as "summary"
    figures: dict[str, Callable] = field(default_factory=dict)
    add_commands: Callable = lambda subparsers: None  # its extract-* commands
    # (command, parser) -> None: that command's options for this type's sources
    add_arguments: Callable = lambda command, parser: None
    # (command, args) -> the options it passes to that command's comparison
    options: Callable = lambda command, args: {}
    scenarios: bool = False  # whether --scenario applies
    per_blocks: bool = False  # forecasts stored per forecast_blocks, so --horizon-min takes several
    # (w, out, **opts) -> the settings `--tune-days` replays for Thoras
    candidates: Callable = lambda w, out, **opts: []
    # profile -> the share of observed minutes (CPU) or demand (GPU) a candidate may miss
    limits: dict = field(default_factory=lambda: dict(tuning.PROFILES))


# name -> "module:attribute" of its WorkloadType, imported when first used
TYPES = {"cpu": f"{__package__}.cpu:TYPE", "gpu": f"{__package__}.gpu:TYPE"}


def get(name: str) -> WorkloadType:
    if name not in TYPES:
        raise ValueError(f"unknown workload type {name!r}; one of {', '.join(sorted(TYPES))}")
    module, _, attr = TYPES[name].partition(":")
    return getattr(import_module(module), attr)


def of(source: str) -> WorkloadType:
    return get(workloads.workload_type(source))


def run_one(command: str, source: str, name: str, out: str, opts: dict, scenario: str | None = None) -> dict:
    """One workload for one CLI command. Lives here, not in __main__, so
    worker processes started with `spawn` (macOS) can import it."""
    t0 = time.time()
    kind = of(source)
    w = kind.load(source, name)
    if w is None:
        return {"workload": name, "skipped": kind.unloadable}
    if kind.scenarios:
        w = scenarios.apply(scenario, w)
    try:
        if command == "forecast":
            horizons = opts["horizon_min"]
            for mode in opts["modes"]:
                for horizon in horizons if isinstance(horizons, list) else [horizons]:
                    forecasts.compute(
                        w,
                        Path(out),
                        mode,
                        opts["forecaster"],
                        opts["schedule"],
                        horizon,
                        opts["every_min"],
                        opts.get("version"),
                        metrics=kind.metrics,
                        per_blocks=kind.per_blocks,
                    )
            rows = []
        else:
            rows = kind.comparisons[command](w, Path(out), **opts)
    except Skip as e:
        return {"workload": name, "skipped": str(e)}
    return {"workload": name, "rows": rows, "elapsed": time.time() - t0}
