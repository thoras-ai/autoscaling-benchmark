"""
Thoras forecasts per workload, stored under <out>/forecasts/ as one Parquet
file per workload and mode, with a JSON sidecar recording the usage and
settings they were made from. A workload type that stores them per
`forecast_blocks` (GPU) keeps one file per workload, mode and horizon,
<name>.<mode>.<horizon>m.parquet.

Each file has one row per forecast and metric:

    metric      one of the workload type's metrics: "cpu" or "memory" for CPU
    timestamp   the minute whose reading the forecast was made from
    prediction  forecast peak usage over the horizon (for CPU: cores or bytes, per pod)
    buffered    the request Thoras would set from it
    actual      observed peak usage over the horizon

Thoras's forecasting models are not part of this repository. The published
dataset ships the forecasts the results were scored with; `forecast` writes
new ones with a forecaster passed as `--forecaster module:function`, called
as `fn(series, metric, mode, schedule=..., horizon_min=..., every_min=...)`
with `series` a 1-minute DataFrame with a `target` column. It returns a
DataFrame with the columns above except `metric`, or None when the series is
too short to forecast.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from .workloads import Workload

MODES = ("balanced", "assurance_optimized")
METRICS = ("cpu", "memory")  # the CPU workload type's
COLUMNS = ("timestamp", "prediction", "buffered", "actual")


@dataclass
class Forecast:
    predictions: pd.DataFrame  # COLUMNS


def cache_path(out: Path, name: str, mode: str, blocks: int | None = None) -> Path:
    """The forecasts of a workload and mode, and with `blocks`, of that horizon in minutes."""
    horizon = "" if blocks is None else f".{blocks}m"
    return Path(out) / "forecasts" / f"{name.replace('/', '__')}.{mode}{horizon}.parquet"


def fingerprint(w: Workload) -> str:
    """Identifies the usage a forecast was made from (data and scenario):
    length, then per column the readings present, sum, sum of squares,
    time-weighted sums (so order counts) and max. Compared with `same_usage`,
    so last-bit differences between numpy builds still match."""
    x = w.usage.to_numpy(dtype=float)
    t = np.arange(len(x)) / max(len(x), 1)
    stats = [len(x)]
    for col in x.T:
        present = ~np.isnan(col)
        v = np.where(present, col, 0.0)
        top = float(v[present].max()) if present.any() else float("nan")
        stats += [present.sum(), v.sum(), (v * v).sum(), (t * v).sum(), (t * t * v).sum(), top]
    return " ".join(repr(float(s)) for s in stats)


def same_usage(a: str | None, b: str | None, rtol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a == b
    va, vb = [float(x) for x in a.split()], [float(x) for x in b.split()]
    return len(va) == len(vb) and all(
        (math.isnan(x) and math.isnan(y)) or math.isclose(x, y, rel_tol=rtol, abs_tol=1e-12)
        for x, y in zip(va, vb)
    )


def check(out: Path, w: Workload, mode: str, blocks: int | None = None, **settings) -> None:
    """Raise if the stored forecast was made from other usage or settings."""
    meta = cache_path(out, w.name, mode, blocks).with_suffix(".json")
    if not meta.exists():  # nothing recorded: reusable only by a run without a version
        if settings.get("forecaster_version") is not None:
            raise ValueError(
                f"{w.name} ({mode}): stored forecasts record no forecaster_version, "
                f"this run is {settings['forecaster_version']}; use another --out"
            )
        return
    recorded = json.loads(meta.read_text())
    want = {"usage": fingerprint(w), **settings}
    diff = {
        k: (recorded.get(k), v)
        for k, v in want.items()
        if not (same_usage(recorded.get(k), v) if k == "usage" else recorded.get(k) == v)
    }
    if diff:
        raise ValueError(
            f"{w.name} ({mode}): stored forecasts differ from this run {diff}; use another --out"
        )


def cached(
    out: Path, name: str, mode: str, metrics: tuple[str, ...] = METRICS, blocks: int | None = None
) -> dict | None:
    """Forecasts per metric (None for a metric with too little data), or None
    when this workload and mode were never forecast."""
    path = cache_path(out, name, mode, blocks)
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if "actual" not in df:  # shipped without usage; see fill_actual
        df["actual"] = float("nan")
    return {
        m: Forecast(g[list(COLUMNS)].reset_index(drop=True)) if len(g) else None
        for m in metrics
        for g in [df[df.metric == m]]
    }


def write(out: Path, w: Workload, mode: str, result: dict, blocks: int | None = None, **settings) -> None:
    frames = [fc.predictions[list(COLUMNS)].assign(metric=m) for m, fc in result.items() if fc is not None]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["metric", *COLUMNS])
    df = df[["metric", *COLUMNS]]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    path = cache_path(out, w.name, mode, blocks)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The sidecar goes first: a forecast is reused only once its Parquet exists, so an
    # interrupted write never leaves forecasts without the settings they were made with.
    meta, tmp = path.with_suffix(".json"), path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"usage": fingerprint(w), **settings}))
    os.replace(tmp, meta)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)  # an interrupted write never leaves a truncated file


def unpack(file: Path, out: Path) -> int:
    """Split a dataset forecasts file (one scenario) into <out>/forecasts/."""
    df = pd.read_parquet(file)
    n = 0
    for (name, mode), g in df.groupby(["workload", "mode"], sort=False):
        path = cache_path(out, name, mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        first = g.iloc[0]
        keys = ("schedule", "horizon_min", "every_min", "forecaster_version")
        settings = {k: first[k] for k in keys if pd.notna(first.get(k))}
        settings = {k: (int(v) if k in ("horizon_min", "every_min") else v) for k, v in settings.items()}
        # Drop the old forecast, then write the sidecar, then the new forecast: an
        # interrupted unpack never leaves a forecast beside another one's sidecar.
        path.unlink(missing_ok=True)
        meta, tmp = path.with_suffix(".json"), path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"usage": first["usage_fingerprint"], **settings}))
        os.replace(tmp, meta)
        g[["metric", *[c for c in COLUMNS if c in g]]].to_parquet(tmp, index=False)
        os.replace(tmp, path)
        n += 1
    return n


def forecaster_version(spec: str, version: str | None = None) -> str | None:
    """`version`, or else the forecaster module's `VERSION`: recorded with
    every forecast so results name the model version they came from."""
    if version is None or version == "":
        version = getattr(import_module(spec.partition(":")[0]), "VERSION", None)
    return None if version is None or version == "" else str(version)


def stored_versions(out: Path) -> set:
    """The forecaster versions of the forecasts stored under `out` (None for
    ones recorded without a version)."""
    found = set()
    for path in (Path(out) / "forecasts").glob("*.parquet"):
        meta = path.with_suffix(".json")
        found.add(json.loads(meta.read_text()).get("forecaster_version") if meta.exists() else None)
    return found


def load_forecaster(spec: str) -> Callable:
    module, _, fn = spec.partition(":")
    if not fn:
        raise ValueError(f"--forecaster must be module:function, got {spec!r}")
    return getattr(import_module(module), fn)


def compute(
    w: Workload,
    out: Path,
    mode: str,
    forecaster: str,
    schedule: str,
    horizon_min: int = 15,
    every_min: int = 15,
    version: str | None = None,
    metrics: tuple[str, ...] = METRICS,
    per_blocks: bool = False,
) -> dict:
    """Forecast each of `metrics`, store them, and return them. Reuses stored ones,
    and refuses ones recorded with another forecaster version (a forecast
    stored without one counts as version None). `version` defaults to the
    forecaster module's `VERSION`. With `per_blocks`, they are stored per
    horizon, and the forecaster is recorded beside them."""
    settings = {"schedule": schedule, "horizon_min": horizon_min, "every_min": every_min}
    settings["forecaster_version"] = forecaster_version(forecaster, version)
    blocks = horizon_min if per_blocks else None
    hit = cached(out, w.name, mode, metrics, blocks)
    if hit is not None:
        check(out, w, mode, blocks, **settings)
        return hit
    fn = load_forecaster(forecaster)
    result = {}
    for m in metrics:
        pred = fn(w.series(m), m, mode, schedule=schedule, horizon_min=horizon_min, every_min=every_min)
        result[m] = None if pred is None else Forecast(pred.reset_index(drop=True))
    if per_blocks:
        settings["forecaster"] = forecaster
    write(out, w, mode, result, blocks, **settings)
    return result


def fill_actual(pred: pd.DataFrame, series: pd.DataFrame, horizon_min: int = 15) -> pd.DataFrame:
    """Recompute `actual` from the series the forecasts were made from: the
    peak from each forecast's row up to the next forecast's row, and over
    `horizon_min` rows after the last one."""
    target = series["target"].to_numpy()
    pos = series.index.get_indexer(pd.DatetimeIndex(pred["timestamp"]))
    if (pos < 0).any():
        raise ValueError("forecast timestamps missing from the series")
    ends = list(pos[1:]) + [min(pos[-1] + horizon_min, len(target))] if len(pos) else []
    actual = [float(target[a:b].max()) for a, b in zip(pos, ends)]
    return pred.assign(actual=actual)


def stored_blocks(out: Path, name: str, mode: str) -> list[int]:
    """The horizons, in minutes, of a workload's forecasts stored per forecast_blocks in `mode`."""
    stem = f"{name.replace('/', '__')}.{mode}."
    found = (
        p.name[len(stem) :].removesuffix("m.parquet")
        for p in (Path(out) / "forecasts").glob(f"{stem}*m.parquet")
    )
    return sorted(int(b) for b in found if b.isdigit())


def settings(out: Path, name: str, mode: str, blocks: int | None = None) -> dict:
    meta = cache_path(out, name, mode, blocks).with_suffix(".json")
    return json.loads(meta.read_text()) if meta.exists() else {}


def complete(fc: dict | None, metrics: tuple[str, ...] = METRICS) -> bool:
    return fc is not None and all(fc.get(m) is not None for m in metrics)
