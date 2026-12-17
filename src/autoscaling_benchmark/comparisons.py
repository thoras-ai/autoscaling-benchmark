"""
The comparisons, each as rows for one workload. All read Thoras forecasts
from the cache; none compute them.

compare     every policy as configured, optionally with per-workload tuning
cost_curve  Thoras at uniform buffers 0-300%, with and without VPA's minimum
            requests, against the fixed baselines (equal-cost comparison)
matched     Thoras and a flat cut, each scaled to a baseline's average cores
            and GiB (equal-size comparison)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecasts, scenarios, tuning, workloads
from . import policies as P
from .scoring import AUTOPILOT, CLOUDS, EC2, Prices, as_row, score
from .tuning import VERTICAL_BUFFER
from .workloads import Workload

CURVE_BUFFERS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
MINUTES_PER_DAY = 1440


class Skip(Exception):
    """This workload can't be scored by this comparison."""


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def baselines(w: Workload) -> list[P.Allocation]:
    rep = w.replica_series
    return [
        P.requests_as_set(w.n, w.cpu_request, w.memory_request, rep),
        P.native_vpa(w.cpu, w.memory, w.cpu_request, w.memory_request, rep, w.memory_limit_ratio),
        P.eks_resource_optimization(
            w.cpu, w.memory, w.cpu_request, w.memory_request, w.cpu_limit, w.memory_limit, rep
        ),
        P.hpa_cpu(w.cpu, w.cpu_request, w.memory_request, rep),
        P.gke_autopilot(w.n, w.cpu_request, w.memory_request, rep),
    ]


def thoras(
    w: Workload,
    cpu_pred: pd.DataFrame,
    mem_pred: pd.DataFrame,
    policy: str = "thoras",
    oom_remediation: bool = False,
    keep_memory_limit: bool = False,
    **thresholds: float,
) -> P.Allocation:
    """Thoras as the operator runs it: forecasts past the scaling thresholds,
    the opt-in OOM remediation, and a restart for every memory limit decrease.
    With `keep_memory_limit` (no limit ratio on the AST) the deployment's
    memory limit stays as set and only the request follows the forecast."""
    a = P.thoras_from_predictions(
        w.usage.index, cpu_pred, mem_pred, w.cpu_request, w.memory_request, w.replica_series, **thresholds
    )
    a.policy = policy
    if keep_memory_limit and w.memory_limit:
        a.memory_limit = np.full(w.n, w.memory_limit)
        a.memory = np.minimum(a.memory, a.memory_limit)  # an existing limit caps the request
    if oom_remediation:
        a = P.thoras_oom_remediation(a, w.memory, w.memory_limit_ratio)
    return P.thoras_memory_restarts(a, bool(w.memory_limit))


def scored(w: Workload, alloc: P.Allocation, start: int = 0, prices: Prices | None = None, **extra) -> dict:
    """Score from minute `start` on, at `prices` (default: EC2, or Autopilot's for GKE Autopilot)."""
    if prices is None:
        prices = AUTOPILOT if alloc.policy == "gke_autopilot" else EC2
    s = score(
        _slice(alloc, start),
        w.cpu[start:],
        w.memory[start:],
        w.cpu_limit_ratio,
        w.memory_limit_ratio,
        prices,
    )
    row = as_row(s, workload=w.name, days=(w.n - start) / MINUTES_PER_DAY, **extra)
    if alloc.policy == "requests_as_recorded" and w.recorded is not None:
        # Recorded usage never exceeds the limit it ran under, so the replay cannot show
        # its own kills or throttling: take them from the recording.
        ctx = recorded_context(w, start)
        kills = ctx["recorded_oom_kills"]  # NaN when the export has no kill counts
        row |= {
            "oom_kills": kills,
            "restarts": kills + s.evictions,
            "cpu_throttled_pct": ctx["cpu_capped_pct"],
            "oom_minutes": float("nan"),  # not recorded
        }
    return row


def _slice(a: P.Allocation, start: int) -> P.Allocation:
    if start == 0:
        return a
    return P.Allocation(
        policy=a.policy,
        cpu=a.cpu[start:],
        memory=a.memory[start:],
        replicas=a.replicas[start:],
        evictions=[t - start for t in a.evictions if t >= start],
        resizes=[t - start for t in a.resizes if t >= start],
        cpu_per_pod_usage=None if a.cpu_per_pod_usage is None else a.cpu_per_pod_usage[start:],
        memory_limit=None if a.memory_limit is None else a.memory_limit[start:],
        cpu_limit=None if a.cpu_limit is None else a.cpu_limit[start:],
    )


def _forecasts(w: Workload, out: Path, mode: str, required: bool = True) -> dict | None:
    """Cached forecasts, each re-stamped to the first minute it could apply:
    the forecaster reads the row at its forecast time, which covers the next
    `w.resolution_min` minutes."""
    fc = forecasts.cached(out, w.name, mode)
    if forecasts.complete(fc):
        forecasts.check(out, w, mode)
        lag = pd.Timedelta(minutes=w.resolution_min)
        horizon = forecasts.settings(out, w.name, mode).get("horizon_min", 15)
        for m in forecasts.METRICS:
            if fc[m].predictions["actual"].isna().all():
                fc[m].predictions = forecasts.fill_actual(fc[m].predictions, w.series(m), horizon)
            fc[m].predictions = fc[m].predictions.assign(
                timestamp=pd.DatetimeIndex(fc[m].predictions["timestamp"]) + lag
            )
        return fc
    if required:
        raise Skip("no forecast" if fc is None else "too little data to forecast")
    return None


CAPPED_SHARE = 0.95  # CPU at this share of the recorded limit counts as capped


def recorded_context(w: Workload, start: int = 0) -> dict:
    """What the recording itself says over the scored minutes: OOM kills the
    cluster had, and the share of minutes with CPU at its recorded limit. In
    those minutes the recorded usage is what the limit allowed, so demand may
    have been higher than any policy here is scored against."""
    rec = w.recorded.iloc[start:]
    cpu = w.cpu[start:]
    limit = w.recorded["cpu_limit"].ffill().iloc[start:].to_numpy(dtype=float)  # as the replay holds it
    valid = ~np.isnan(cpu) & ~np.isnan(limit)
    capped = valid & (cpu >= CAPPED_SHARE * np.where(valid, limit, np.inf))
    return {
        "recorded_oom_kills": float(rec["oom_kills"].sum(min_count=1)),
        "cpu_capped_pct": float(capped.sum() / max((~np.isnan(cpu)).sum(), 1)),
    }


def _rebuffer(pred: pd.DataFrame, buffer: float, floor: float = 0.0) -> pd.DataFrame:
    out = pred[["timestamp"]].copy()
    out["buffered"] = np.maximum(pred["prediction"].to_numpy() * (1 + buffer) * VERTICAL_BUFFER, floor)
    return out


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def compare(
    w: Workload,
    out: Path,
    tune_days: float = 0.0,
    baselines_only: bool = False,
    tuning_rule: str = "replay",
    observe_days: float = 0.0,
) -> list[dict]:
    """Every policy as configured. With `tune_days`, Thoras is also tuned per
    workload on those days and every policy is scored on the rest."""
    start = int(tune_days * MINUTES_PER_DAY)
    if start and start > w.n - MINUTES_PER_DAY:
        raise Skip(f"under {tune_days + 1:g} days of data")
    base = {a.policy: a for a in baselines(w)}
    portable = [base["native_vpa"], base["hpa_cpu"], base["requests_as_set"]]
    extra: dict = {}
    if w.recorded is not None:
        portable.append(P.requests_as_recorded(w.recorded, w.cpu_request, w.memory_request, w.replica_series))
        extra |= recorded_context(w, start)
    if not baselines_only:
        fc = _forecasts(w, out, "balanced")
        versions = {
            forecasts.settings(out, w.name, m).get("forecaster_version")
            for m in forecasts.MODES
            if forecasts.cache_path(out, w.name, m).exists()
        }
        if len(versions) > 1:
            raise ValueError(f"{w.name}: modes forecast by different forecaster versions {versions}")
        extra["forecaster_version"] = versions.pop()
        portable.insert(0, thoras(w, fc["cpu"].predictions, fc["memory"].predictions))
        if start:
            profiles = tuning.PROFILES if tuning_rule == "replay" else {"tuned": None}
            for name, max_above in reversed(profiles.items()):
                tuned, picks = _tuned(w, out, fc, w.usage.index[start], tuning_rule, observe_days, max_above)
                tuned.policy = f"thoras_{name}"
                portable.insert(0, tuned)
                extra |= {k if name == "tuned" else f"{k}_{name}": v for k, v in picks.items()}
    # Thoras, VPA, HPA and requests as set run the same on either cloud; only prices differ.
    # Each cloud adds its own managed option.
    clouds = {
        "aws": portable + [base["eks_resource_optimization"]],
        "gcp": portable + [base["gke_autopilot"]],
    }
    return [
        scored(
            w,
            a,
            start,
            prices=AUTOPILOT if a.policy == "gke_autopilot" else CLOUDS[cloud],
            cloud=cloud,
            **extra,
        )
        for cloud, allocs in clouds.items()
        for a in allocs
    ]


def _tuned(
    w: Workload,
    out: Path,
    fc: dict,
    cutoff: pd.Timestamp,
    rule: str = "replay",
    observe_days: float = 0.0,
    max_above: float | None = None,
) -> tuple[P.Allocation, dict]:
    """Observation mode until `cutoff`, then the settings `rule` picks from it.
    With `observe_days`, only that many days before the cutoff are used."""
    since = cutoff - pd.Timedelta(days=observe_days) if observe_days else None
    afc = _forecasts(w, out, "assurance_optimized", required=False) or {}
    preds, picks = {}, {}
    thresholds = {}
    if rule == "playbook":
        up, down = tuning.PLAYBOOK_SCALE_UP, tuning.PLAYBOOK_SCALE_DOWN
        thresholds = dict(cpu_scale_up=up, memory_scale_up=up, cpu_scale_down=down, memory_scale_down=down)
    for m in forecasts.METRICS:
        a = afc.get(m)
        a_pred = a.predictions if a else None
        if rule == "coverage":
            chosen, _ = tuning.select(tuning.candidates(fc[m].predictions, a_pred, w.usage[m]), cutoff, since)
        elif rule == "playbook":
            cands = tuning.playbook_candidates(fc[m].predictions, a_pred)
            chosen = tuning.select_replay(
                cands, w.usage[m], cutoff, tuning.PLAYBOOK_SCALE_DOWN, tuning.PLAYBOOK_SCALE_UP, since
            )
        else:
            chosen = tuning.select_replay(
                tuning.candidates(fc[m].predictions, a_pred, w.usage[m]),
                w.usage[m],
                cutoff,
                since=since,
                max_above=tuning.CPU_MAX_ABOVE if max_above is None else max_above,
            )
        picks[f"{m}_tuned_config"] = chosen.label
        preds[m] = tuning.tuned_predictions(fc[m].predictions, chosen, cutoff)
    tuned = thoras(
        w,
        preds["cpu"],
        preds["memory"],
        "thoras_tuned",
        oom_remediation=True,
        keep_memory_limit=rule != "coverage",
        **thresholds,
    )
    return tuned, picks


def cost_curve(w: Workload, out: Path) -> list[dict]:
    """Thoras at uniform buffers (no per-workload tuning) against fixed baselines."""
    rows = [scored(w, a) for a in baselines(w)]
    for mode in forecasts.MODES:
        fc = _forecasts(w, out, mode)
        for floors in (False, True):
            fcpu = P.VPA_MIN_CPU if floors else 0.0
            fmem = P.VPA_MIN_MEMORY if floors else 0.0
            for b in CURVE_BUFFERS:
                a = thoras(
                    w,
                    _rebuffer(fc["cpu"].predictions, b, fcpu),
                    _rebuffer(fc["memory"].predictions, b, fmem),
                )
                rows.append(scored(w, a, mode=mode, floors=floors, buffer=b))
    return rows


def matched(w: Workload, out: Path) -> list[dict]:
    """Thoras and a flat cut at the same average size as each baseline."""
    rows = []
    fcs = {mode: _forecasts(w, out, mode) for mode in forecasts.MODES}
    for base in baselines(w)[:3]:  # requests as set, VPA, EKS resource optimization
        target_cpu, target_mem = float(base.cpu.mean()), float(base.memory.mean())
        rows.append(scored(w, base, matched_to=base.policy))
        flat = P.requests_as_set(w.n, target_cpu, target_mem, w.replica_series)
        flat.policy = "flat_cut"
        rows.append(scored(w, flat, matched_to=base.policy))
        for mode, fc in fcs.items():
            t = thoras(w, fc["cpu"].predictions, fc["memory"].predictions, f"thoras_{mode}")
            first = t.resizes[0] if t.resizes else w.n
            t.cpu = _scale_to_mean(t.cpu, first, target_cpu)
            t.memory = _scale_to_mean(t.memory, first, target_mem)
            rows.append(scored(w, t, matched_to=base.policy))
    return rows


def _scale_to_mean(series: np.ndarray, forecast_from: int, target_mean: float) -> np.ndarray:
    """Scale the forecast part so the whole series averages `target_mean`.
    The factor uses the whole window: a normalization, not a live policy."""
    head, tail = series[:forecast_from], series[forecast_from:]
    if tail.sum() <= 0:
        return series.copy()
    k = (target_mean * len(series) - head.sum()) / tail.sum()
    if k <= 0:
        raise Skip("baseline averages below the requests before Thoras's first forecast")
    return np.concatenate([head, tail * k])


COMPARISONS = {"compare": compare, "cost-curve": cost_curve, "matched": matched}


def run_one(command: str, source: str, name: str, out: str, opts: dict, scenario: str | None = None) -> dict:
    """One workload for one CLI command. Lives here, not in __main__, so
    worker processes started with `spawn` (macOS) can import it."""
    t0 = time.time()
    w = workloads.load(source, name)
    if w is None:
        return {"workload": name, "skipped": "no CPU or memory request set"}
    w = scenarios.apply(scenario, w)
    try:
        if command == "forecast":
            for mode in opts["modes"]:
                forecasts.compute(
                    w,
                    Path(out),
                    mode,
                    opts["forecaster"],
                    opts["schedule"],
                    opts["horizon_min"],
                    opts["every_min"],
                    opts.get("version"),
                )
            rows = []
        else:
            rows = COMPARISONS[command](w, Path(out), **opts)
    except Skip as e:
        return {"workload": name, "skipped": str(e)}
    return {"workload": name, "rows": rows, "elapsed": time.time() - t0}
