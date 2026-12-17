"""
Load scenarios on top of recorded usage, applied identically for every policy.

Every scenario starts from `sized`: the recorded CPU load is scaled so the
busiest minute of the first SIZED_DAYS days uses SIZED_PEAK of the request,
which is how requests are sized by hand (observed peak plus headroom). The
requests, limits and replicas stay as set. Scenarios then change CPU only;
memory in the Alibaba trace sits flat near the request and does not follow
traffic.

    sized          no change: the control
    growth         load rises linearly from day 3 to GROWTH_TO x by the end
    seasonal       a daily busy period at the same hours, up to SEASON_PEAK x
    spikes         a SPIKE_MIN-minute SPIKE_X x spike at the same time daily
    random-spikes  SPIKES_PER_DAY spikes a day at random times (seeded)

Recurring scenarios run from day 0, so the history a policy learns from
contains them. Score from day SIZED_DAYS on (`compare --tune-days 3`).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .workloads import Workload

DAY = 1440
SIZED_DAYS = 3
SIZED_PEAK = 0.7
GROWTH_TO = 1.5
SEASON_PEAK = 1.6
SEASON_START_H, SEASON_HOURS = 9, 8
SPIKE_X, SPIKE_MIN, SPIKE_RAMP_MIN = 2.0, 30, 2
SPIKE_AT_H = 14
SPIKES_PER_DAY = 3


def sized(w: Workload) -> Workload:
    cpu = w.cpu
    peak = np.nanmax(cpu[: SIZED_DAYS * DAY])
    k = SIZED_PEAK * w.cpu_request / peak if peak > 0 else 1.0
    return _with_cpu(w, cpu * k)


def growth(w: Workload) -> Workload:
    base = sized(w)
    t = np.arange(base.n)
    start = SIZED_DAYS * DAY
    factor = 1 + (GROWTH_TO - 1) * np.clip((t - start) / max(base.n - start, 1), 0, 1)
    return _with_cpu(base, base.cpu * factor)


def seasonal(w: Workload) -> Workload:
    base = sized(w)
    minute_of_day = _minute_of_day(base)
    start, length = SEASON_START_H * 60, SEASON_HOURS * 60
    phase = (minute_of_day - start) / length
    inside = (phase >= 0) & (phase < 1)
    factor = 1 + (SEASON_PEAK - 1) * np.where(inside, np.sin(np.pi * np.clip(phase, 0, 1)), 0.0)
    return _with_cpu(base, base.cpu * factor)


def spikes(w: Workload) -> Workload:
    base = sized(w)
    return _with_cpu(base, base.cpu * _spike_factor(_minute_of_day(base), [SPIKE_AT_H * 60]))


def random_spikes(w: Workload, seed: int = 0) -> Workload:
    base = sized(w)
    rng = np.random.default_rng(seed)
    starts = []
    for day in range(int(np.ceil(base.n / DAY))):
        starts += list(day * DAY + rng.integers(0, DAY - SPIKE_MIN, SPIKES_PER_DAY))
    factor = _spike_factor(np.arange(base.n), starts, period=None)
    return _with_cpu(base, base.cpu * factor)


SCENARIOS = {
    "sized": sized,
    "growth": growth,
    "seasonal": seasonal,
    "spikes": spikes,
    "random-spikes": random_spikes,
}


def apply(name: str | None, w: Workload) -> Workload:
    if not name:
        return w
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; one of {sorted(SCENARIOS)}")
    # What a cluster ran was decided for the recorded load, not this one.
    return replace(SCENARIOS[name](w), recorded=None)


def _with_cpu(w: Workload, cpu: np.ndarray) -> Workload:
    usage = w.usage.copy()
    usage["cpu"] = cpu
    return replace(w, usage=usage)


def _minute_of_day(w: Workload) -> np.ndarray:
    idx = w.usage.index
    return np.asarray(idx.hour * 60 + idx.minute)


def _spike_factor(t: np.ndarray, starts: list[int], period: int | None = DAY) -> np.ndarray:
    """1 everywhere, SPIKE_X inside each spike, with short linear ramps.
    With `period`, `t` is a minute of day and each start recurs daily."""
    factor = np.ones(len(t))
    for s in starts:
        offset = (t - s) % period if period else t - s
        up = np.clip(offset / SPIKE_RAMP_MIN, 0, 1)
        down = np.clip((SPIKE_MIN - offset) / SPIKE_RAMP_MIN, 0, 1)
        inside = (offset >= 0) & (offset < SPIKE_MIN)
        factor = np.maximum(factor, np.where(inside, 1 + (SPIKE_X - 1) * np.minimum(up, down), 1))
    return factor
