"""
Per-workload tuning for Thoras, using only data before the tuning cutoff.

Onboarding as with a real customer: Thoras runs in observation mode until the
cutoff (it recommends, the service keeps its requests as set), then switches
to the settings chosen from what it observed.

Candidates, per metric:
    balanced forecasts x buffer 0-100%
    assurance_optimized forecasts x buffer 0-50%
    historical percentile p90/p95/p99
Selection (`replay`, default): replay each candidate against the observed
minutes and take the cheapest one whose request stays above usage in all but
CPU_MAX_ABOVE of them, for CPU and for memory. As in the configurations our
team applies after customer OOMs, the deployment's memory limit stays as set
(so memory above the request is not a kill) and OOM remediation is on; see
comparisons._tuned. With no candidate meeting the target, the one that misses
least.
`playbook` applies those customer configurations as written: a 20% minimum buffer, 4h-ahead forecasts every hour,
scale up on increases over 10%, scale down only on drops over 30%.
`coverage` is a peak-coverage rule: among candidates covering the 15-minute
peak in >= 95% of forecast periods, the lowest mean overshoot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Thoras raises every forecast by this before setting it as a request.
VERTICAL_BUFFER = 1.1
BALANCED_BUFFERS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
ASSURANCE_BUFFERS = (0.0, 0.1, 0.2, 0.3, 0.5)
PERCENTILES = (0.90, 0.95, 0.99)
COVERAGE_TARGET = 0.95
# Share of observed minutes usage may sit above the request, per tuning profile.
PROFILES = {"reliability": 0.001, "balanced": 0.005, "savings": 0.02}
CPU_MAX_ABOVE = PROFILES["reliability"]
PLAYBOOK_BUFFERS = (0.2, 0.3, 0.5, 0.8, 1.0)
PLAYBOOK_SCALE_UP, PLAYBOOK_SCALE_DOWN = 0.10, 0.30
RULES = ("replay", "playbook", "coverage")


@dataclass
class Candidate:
    label: str
    predictions: pd.DataFrame  # timestamp, buffered, actual
    scale_down: float = 0.0


def _rebuffer(pred: pd.DataFrame, buffer: float) -> pd.DataFrame:
    out = pred[["timestamp", "actual"]].copy()
    out["buffered"] = pred["prediction"].to_numpy() * (1 + buffer) * VERTICAL_BUFFER
    return out


def percentile_predictions(usage: pd.Series, template: pd.DataFrame, pct: float) -> pd.DataFrame:
    """Historical percentile at each forecast time of `template`, same windows."""
    values = usage.to_numpy()
    pos = usage.index.get_indexer(pd.DatetimeIndex(template["timestamp"]))
    preds = []
    for p in pos:
        hist = values[:p]
        hist = hist[~np.isnan(hist)]
        preds.append(np.percentile(hist, pct * 100) if hist.size else np.nan)
    out = template[["timestamp", "actual"]].copy()
    out["buffered"] = np.asarray(preds) * VERTICAL_BUFFER
    return out.dropna()


def candidates(balanced: pd.DataFrame, assurance: pd.DataFrame | None, usage: pd.Series) -> list[Candidate]:
    out = [Candidate(f"balanced+{int(b * 100)}%", _rebuffer(balanced, b)) for b in BALANCED_BUFFERS]
    if assurance is not None and not assurance.empty:
        out += [Candidate(f"assurance+{int(b * 100)}%", _rebuffer(assurance, b)) for b in ASSURANCE_BUFFERS]
    out += [Candidate(f"p{int(p * 100)}", percentile_predictions(usage, balanced, p)) for p in PERCENTILES]
    return out


def _coverage_overshoot(pred: pd.DataFrame) -> tuple[float, float]:
    if pred.empty:
        return 0.0, np.inf
    b, a = pred["buffered"].to_numpy(), pred["actual"].to_numpy()
    hit = b >= a
    cov = float(hit.mean())
    over = (b[hit] - a[hit]) / np.where(a[hit] > 0, a[hit], np.nan)
    over = over[~np.isnan(over)]
    return cov, float(over.mean()) if over.size else 0.0


def select(
    cands: list[Candidate], cutoff: pd.Timestamp, since: pd.Timestamp | None = None
) -> tuple[Candidate, list[dict]]:
    """Pick by the peak-coverage rule using forecasts made in [`since`, `cutoff`)."""
    table = []
    for c in cands:
        ts = pd.DatetimeIndex(c.predictions["timestamp"])
        tune = c.predictions[(ts < cutoff) & (ts >= since if since is not None else True)]
        cov, over = _coverage_overshoot(tune)
        table.append({"label": c.label, "coverage": cov, "overshoot": over, "cand": c})
    meeting = [r for r in table if r["coverage"] >= COVERAGE_TARGET]
    best = min(meeting, key=lambda r: r["overshoot"]) if meeting else max(table, key=lambda r: r["coverage"])
    return best["cand"], [{k: v for k, v in r.items() if k != "cand"} for r in table]


def playbook_candidates(balanced: pd.DataFrame, assurance: pd.DataFrame | None) -> list[Candidate]:
    out = [
        Candidate(f"balanced+{int(b * 100)}%", _rebuffer(balanced, b), PLAYBOOK_SCALE_DOWN)
        for b in PLAYBOOK_BUFFERS
    ]
    if assurance is not None and not assurance.empty:
        out += [
            Candidate(f"assurance+{int(b * 100)}%", _rebuffer(assurance, b), PLAYBOOK_SCALE_DOWN)
            for b in PLAYBOOK_BUFFERS
        ]
    return out


def select_replay(
    cands: list[Candidate],
    usage: pd.Series,
    cutoff: pd.Timestamp,
    scale_down: float = 0.0,
    scale_up: float = 0.0,
    since: pd.Timestamp | None = None,
    max_above: float = CPU_MAX_ABOVE,
) -> Candidate:
    """Cheapest candidate whose request stays above usage in all but
    `max_above` of the minutes observed before `cutoff` (from `since`, if
    given), applied under the given scaling thresholds."""
    rows = []
    for c in cands:
        alloc, used = _replay(c.predictions, usage, cutoff, scale_down, scale_up, since)
        if alloc.size:
            rows.append((float(np.mean(used > alloc)), float(alloc.mean()), c))
    return cheapest(rows, max_above)


def cheapest(scored: list[tuple], limit: float):
    """Of (miss, cost, candidate) rows, the candidate of the cheapest row
    whose miss is within `limit`, or with none, the cheapest of those that
    miss least. Ties go to the earliest row."""
    ok = [r for r in scored if r[0] <= limit]
    pool = ok or [r for r in scored if r[0] == min(x[0] for x in scored)]
    return min(pool, key=lambda r: r[1])[2]


def tune(cands: list, replay, limits: dict[str, float] = PROFILES) -> dict:
    """Profile -> the candidate `cheapest` picks at its limit, each
    candidate replayed once: `replay(candidate)` gives its (miss, cost)."""
    scored = [(*replay(c), c) for c in cands]
    return {name: cheapest(scored, limit) for name, limit in limits.items()}


def _replay(
    pred: pd.DataFrame,
    usage: pd.Series,
    cutoff: pd.Timestamp,
    scale_down: float = 0.0,
    scale_up: float = 0.0,
    since: pd.Timestamp | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The candidate's request at each observed minute before `cutoff`, each
    applied forecast held until the next, beside the usage at that minute. A
    forecast lower by no more than `scale_down` is not applied."""
    end = usage.index.searchsorted(cutoff)
    pos = usage.index.get_indexer(pd.DatetimeIndex(pred["timestamp"]))
    keep = (pos >= 0) & (pos < end)
    pos, vals = pos[keep], pred["buffered"].to_numpy()[keep]
    if pos.size == 0:
        return np.empty(0), np.empty(0)
    order = np.argsort(pos)
    pos, vals = pos[order], vals[order].copy()
    for i in range(1, len(vals)):
        if not (vals[i] > vals[i - 1] * (1 + scale_up) or vals[i] < vals[i - 1] * (1 - scale_down)):
            vals[i] = vals[i - 1]
    alloc = np.repeat(vals, np.diff(np.append(pos, end)))
    used = usage.to_numpy()[pos[0] : end]
    if since is not None:
        skip = max(int(usage.index.searchsorted(since)) - int(pos[0]), 0)
        alloc, used = alloc[skip:], used[skip:]
    valid = ~np.isnan(used)
    return alloc[valid], used[valid]


def tuned_predictions(default: pd.DataFrame, chosen: Candidate, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Observation mode before the cutoff (no forecasts applied, so requests
    as set), the chosen settings after."""
    ts_c = pd.DatetimeIndex(chosen.predictions["timestamp"])
    return chosen.predictions[ts_c >= cutoff][["timestamp", "buffered", "actual"]].reset_index(drop=True)
