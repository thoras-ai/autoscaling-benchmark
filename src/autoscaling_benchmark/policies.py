"""
Scaling policies replayed against recorded per-pod usage.

Each policy turns a usage series into the per-pod request it would have set at
every minute (and, for HPA, a replica count). Scoring is in scoring.py.

Inputs per workload, all at 1-minute steps on the same index:
    cpu:      mean per-pod CPU usage, cores
    memory:   mean per-pod working set, bytes
    replicas: replica count actually observed
    cpu_request, memory_request: per-pod requests as set (constants)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MIB = 1024**2
GIB = 1024**3


@dataclass
class Allocation:
    """What one policy did over the replay window."""

    policy: str
    cpu: np.ndarray  # per-pod CPU request, cores, per minute
    memory: np.ndarray  # per-pod memory request (= limit), bytes, per minute
    replicas: np.ndarray  # replica count per minute
    # Minutes at which pods were restarted to apply a change (VPA evictions)
    evictions: list[int] = field(default_factory=list)
    # Minutes at which requests changed without a restart (in-place resize)
    resizes: list[int] = field(default_factory=list)
    # Replica count used to divide CPU demand (HPA changes it)
    cpu_per_pod_usage: np.ndarray | None = None
    # Per-pod memory limit when the policy doesn't scale it with the request
    memory_limit: np.ndarray | None = None
    # Per-pod CPU limit when the policy doesn't scale it with the request; NaN: none
    cpu_limit: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Requests as set: EKS Auto Mode and GKE Autopilot
# ---------------------------------------------------------------------------


def requests_as_set(n: int, cpu_request: float, memory_request: float, replicas: np.ndarray) -> Allocation:
    """Vanilla EKS, EKS Auto Mode or GKE Standard: nodes are provisioned, pods never resized."""
    return Allocation(
        policy="requests_as_set",
        cpu=np.full(n, cpu_request),
        memory=np.full(n, memory_request),
        replicas=replicas.copy(),
    )


def requests_as_recorded(
    recorded: pd.DataFrame, cpu_request: float, memory_request: float, replicas: np.ndarray
) -> Allocation:
    """What the cluster actually ran, minute by minute, as a savings-preview
    export recorded it: another autoscaler's decisions, or changes made by hand.
    A gap in the record keeps the last recorded value, and the first recorded
    request also covers the minutes before it. Scored at `replicas`, the count
    every other policy runs at, so cost compares requests alone."""

    def col(name: str, fallback: float) -> np.ndarray:
        s = recorded[name].ffill().bfill().to_numpy(dtype=float)
        return np.where(np.isnan(s), fallback, s)

    def limit(name: str) -> np.ndarray | None:
        s = recorded[name].ffill().to_numpy(dtype=float)  # before the first point: none set
        return None if np.isnan(s).all() else s

    cpu = col("cpu_request", cpu_request)
    memory = col("memory_request", memory_request)
    changed = (np.diff(cpu) != 0) | (np.diff(memory) != 0)
    return Allocation(
        policy="requests_as_recorded",
        cpu=cpu,
        memory=memory,
        replicas=replicas,
        resizes=list(np.flatnonzero(changed) + 1),
        cpu_limit=limit("cpu_limit"),
        memory_limit=limit("memory_limit"),
    )


# GKE Autopilot general-purpose compute class rules.
AUTOPILOT_MIN_CPU = 0.05
AUTOPILOT_MIN_MEMORY = 52 * MIB
AUTOPILOT_MIN_GIB_PER_CPU = 1.0
AUTOPILOT_MAX_GIB_PER_CPU = 6.5


def autopilot_adjust(cpu: float, memory: float) -> tuple[float, float]:
    """Requests as Autopilot admits them: minimums, then the CPU:memory ratio."""
    cpu = max(cpu, AUTOPILOT_MIN_CPU)
    memory = max(memory, AUTOPILOT_MIN_MEMORY)
    gib = memory / GIB
    if gib < cpu * AUTOPILOT_MIN_GIB_PER_CPU:
        memory = cpu * AUTOPILOT_MIN_GIB_PER_CPU * GIB
    elif gib > cpu * AUTOPILOT_MAX_GIB_PER_CPU:
        cpu = gib / AUTOPILOT_MAX_GIB_PER_CPU
    # Autopilot's request rounding is small enough to ignore here.
    return cpu, memory


def gke_autopilot(n: int, cpu_request: float, memory_request: float, replicas: np.ndarray) -> Allocation:
    cpu, mem = autopilot_adjust(cpu_request, memory_request)
    return Allocation(
        policy="gke_autopilot",
        cpu=np.full(n, cpu),
        memory=np.full(n, mem),
        replicas=replicas.copy(),
    )


# ---------------------------------------------------------------------------
# Native VPA (recommender + updater, upstream defaults, updateMode Auto)
# ---------------------------------------------------------------------------


class DecayingHistogram:
    """VPA's exponential-bucket histogram with exponentially decaying weights."""

    def __init__(self, first_bucket: float, max_value: float, half_life_min: float):
        ratio = 1.05  # 5% bucket growth, as upstream
        n = int(np.ceil(np.log(max_value / first_bucket * (ratio - 1) + 1) / np.log(ratio)))
        n = max(n, 1)
        # bucket i covers [start_i, start_{i+1}); start_i = first*(ratio^i - 1)/(ratio-1)
        idx = np.arange(n + 1)
        self.starts = first_bucket * (ratio**idx - 1) / (ratio - 1)
        self.weights = np.zeros(n)
        self.half_life = half_life_min
        self.ref_time = 0.0

    def _bucket(self, value: float) -> int:
        i = int(np.searchsorted(self.starts, value, side="right")) - 1
        return min(max(i, 0), len(self.weights) - 1)

    def add(self, value: float, weight: float, t: float) -> None:
        # Shift the reference time when factors would overflow (upstream does too)
        if t - self.ref_time > 100 * self.half_life:
            factor = 2.0 ** (-(t - self.ref_time) / self.half_life)
            self.weights *= factor
            self.ref_time = t
        w = weight * 2.0 ** ((t - self.ref_time) / self.half_life)
        self.weights[self._bucket(value)] += w

    def percentile(self, p: float) -> float:
        total = self.weights.sum()
        if total <= 0:
            return 0.0
        cum = np.cumsum(self.weights)
        i = int(np.searchsorted(cum, p * total, side="left"))
        i = min(i, len(self.weights) - 1)
        # upstream returns the bucket's end
        return float(self.starts[i + 1])

    def empty(self) -> bool:
        return self.weights.sum() <= 0


VPA_SAFETY_MARGIN = 0.15
VPA_MIN_CPU = 0.025
VPA_MIN_MEMORY = 250 * MIB
VPA_HALF_LIFE_MIN = 24 * 60
VPA_MEMORY_AGG_MIN = 24 * 60
VPA_OOM_BUMP_RATIO = 1.2
VPA_OOM_MIN_BUMP = 100 * MIB
VPA_RECOMMENDER_INTERVAL_MIN = 1
VPA_UPDATER_INTERVAL_MIN = 1
VPA_POD_LIFETIME_UPDATE_MIN = 12 * 60  # updater --pod-lifetime-update-threshold
VPA_MIN_CHANGE_PRIORITY = 0.1  # updater's minimum summed relative change for a long-lived pod


def _confidence_days(age_min: float) -> float:
    return age_min / (60 * 24)


def native_vpa(
    cpu_usage: np.ndarray,
    mem_usage: np.ndarray,
    cpu_request: float,
    memory_request: float,
    replicas: np.ndarray,
    memory_limit_ratio: float | None = 1.0,
) -> Allocation:
    """Upstream VPA defaults with updateMode Auto and eviction allowed at 1 replica.

    Recommender: CPU target P90 of per-minute usage, memory target P90 of
    24h-window peaks, both decayed with a 24h half-life, +15% margin; lower and
    upper bounds P50 and P95 scaled by confidence (days of history).
    Updater: evicts when the running request falls outside [lower, upper], or
    when the pod is over 12h old and its requests differ from the target by a
    summed relative change of 10% or more.
    OOM: records max(1.2x usage, usage + 100MiB) as a memory sample; the pod
    restarts at its current request.
    """
    n = len(cpu_usage)
    cpu_hist = DecayingHistogram(0.01, 1000.0, VPA_HALF_LIFE_MIN)
    mem_hist = DecayingHistogram(1e7, 1e12, VPA_HALF_LIFE_MIN)

    cpu_alloc = np.empty(n)
    mem_alloc = np.empty(n)
    cur_cpu, cur_mem = cpu_request, memory_request
    evictions: list[int] = []
    pod_start = 0

    window_start = 0
    window_peak = 0.0
    # The current window's peak is a live sample: upstream replaces it in place.
    # Model that by keeping the closed windows in the histogram and adding the
    # open window's peak when a recommendation is computed.
    for t in range(n):
        c = cpu_usage[t]
        m = mem_usage[t]
        if not np.isnan(c):
            cpu_hist.add(c, max(cur_cpu, 0.1), t)

        # OOM: usage above the running limit (VPA keeps the limit:request ratio)
        if memory_limit_ratio and not np.isnan(m) and m > cur_mem * memory_limit_ratio:
            bump = max(m * VPA_OOM_BUMP_RATIO, m + VPA_OOM_MIN_BUMP)
            mem_hist.add(bump, 1.0, t)
            window_peak = max(window_peak, bump)
        elif not np.isnan(m):
            window_peak = max(window_peak, m)

        if t - window_start >= VPA_MEMORY_AGG_MIN:
            mem_hist.add(window_peak, 1.0, t)
            window_start = t
            window_peak = 0.0

        if t % VPA_UPDATER_INTERVAL_MIN == 0 and t > 0 and not cpu_hist.empty():
            conf = _confidence_days(t)
            # open memory window counts as one sample
            mem_target, mem_lower, mem_upper = _vpa_memory(mem_hist, window_peak, t, conf)
            cpu_target = max(cpu_hist.percentile(0.9) * (1 + VPA_SAFETY_MARGIN), VPA_MIN_CPU)
            cpu_lower = max(
                cpu_hist.percentile(0.5) * (1 + VPA_SAFETY_MARGIN) * (1 + 0.001 / conf) ** -2,
                VPA_MIN_CPU,
            )
            cpu_upper = max(
                cpu_hist.percentile(0.95) * (1 + VPA_SAFETY_MARGIN) * (1 + 1.0 / conf),
                VPA_MIN_CPU,
            )
            out_of_bounds = (
                cur_cpu < cpu_lower or cur_cpu > cpu_upper or cur_mem < mem_lower or cur_mem > mem_upper
            )
            diff = abs(cpu_target - cur_cpu) / cur_cpu + abs(mem_target - cur_mem) / cur_mem
            stale = t - pod_start >= VPA_POD_LIFETIME_UPDATE_MIN and diff >= VPA_MIN_CHANGE_PRIORITY
            if out_of_bounds or stale:
                cur_cpu, cur_mem = cpu_target, mem_target
                evictions.append(t)
                pod_start = t

        cpu_alloc[t] = cur_cpu
        mem_alloc[t] = cur_mem

    return Allocation(
        policy="native_vpa",
        cpu=cpu_alloc,
        memory=mem_alloc,
        replicas=replicas.copy(),
        evictions=evictions,
    )


def _vpa_memory(hist: DecayingHistogram, open_peak: float, t: int, conf: float):
    saved = (hist.weights.copy(), hist.ref_time)
    if open_peak > 0:
        hist.add(open_peak, 1.0, t)
    target = max(hist.percentile(0.9) * (1 + VPA_SAFETY_MARGIN), VPA_MIN_MEMORY)
    lower = max(
        hist.percentile(0.5) * (1 + VPA_SAFETY_MARGIN) * (1 + 0.001 / conf) ** -2,
        VPA_MIN_MEMORY,
    )
    upper = max(hist.percentile(0.95) * (1 + VPA_SAFETY_MARGIN) * (1 + 1.0 / conf), VPA_MIN_MEMORY)
    hist.weights, hist.ref_time = saved
    return target, lower, upper


# ---------------------------------------------------------------------------
# EKS Auto Mode resource optimization (preview), Apply mode, Balanced profile
# https://docs.aws.amazon.com/eks/latest/userguide/auto-resource-optimization.html
# ---------------------------------------------------------------------------

EKS_RO_CPU_FACTOR = 1.15  # request = 1.15 x P95 of per-minute average CPU
EKS_RO_MEM_FACTOR = 1.43  # request = 1.43 x P95 of per-minute peak memory
EKS_RO_PERCENTILE = 95
EKS_RO_WARMUP_MIN = 12 * 60  # first recommendation after ~12h of history
EKS_RO_MEMORY_HOLD = 1.10  # hold a decrease that puts the limit under 1.1x recent use
# Not documented; assumed:
EKS_RO_WINDOW_MIN = 7 * 1440  # history the percentile looks at
EKS_RO_INTERVAL_MIN = 15  # how often recommendations are recomputed and applied


def eks_resource_optimization(
    cpu_usage: np.ndarray,
    mem_usage: np.ndarray,
    cpu_request: float,
    memory_request: float,
    cpu_limit: float | None,
    memory_limit: float | None,
    replicas: np.ndarray,
) -> Allocation:
    """Requests follow the Balanced profile, clamped to [0.5 x declared
    request, 2 x declared limit] (no upper bound without a limit), resized in
    place. After an OOM kill memory is raised to the profile's target for the
    usage that caused it. Limits keep their declared ratio (scoring applies it)."""
    n = len(cpu_usage)
    mem_ratio = memory_limit / memory_request if memory_limit else None
    cpu_lo, cpu_hi = 0.5 * cpu_request, 2 * cpu_limit if cpu_limit else np.inf
    mem_lo, mem_hi = 0.5 * memory_request, 2 * memory_limit if memory_limit else np.inf

    cpu_alloc, mem_alloc = np.empty(n), np.empty(n)
    cur_cpu, cur_mem = cpu_request, memory_request
    resizes: list[int] = []
    for t in range(n):
        if t >= EKS_RO_WARMUP_MIN and t % EKS_RO_INTERVAL_MIN == 0:
            lo = max(0, t - EKS_RO_WINDOW_MIN)
            new_cpu = float(np.clip(EKS_RO_CPU_FACTOR * _p95(cpu_usage[lo:t]), cpu_lo, cpu_hi))
            new_mem = float(np.clip(EKS_RO_MEM_FACTOR * _p95(mem_usage[lo:t]), mem_lo, mem_hi))
            recent = np.nanmax(mem_usage[max(0, t - EKS_RO_INTERVAL_MIN) : t + 1])
            if new_mem < cur_mem and (new_mem * (mem_ratio or 1.0)) < EKS_RO_MEMORY_HOLD * recent:
                new_mem = cur_mem  # decrease held while memory is in use
            if (new_cpu, new_mem) != (cur_cpu, cur_mem):
                resizes.append(t)
            cur_cpu, cur_mem = new_cpu, new_mem
        cpu_alloc[t], mem_alloc[t] = cur_cpu, cur_mem
        m = mem_usage[t]
        if mem_ratio and not np.isnan(m) and m > cur_mem * mem_ratio:  # OOM kill: raised from t + 1
            cur_mem = min(max(cur_mem, EKS_RO_MEM_FACTOR * m), mem_hi)

    return Allocation(
        policy="eks_resource_optimization",
        cpu=cpu_alloc,
        memory=mem_alloc,
        replicas=replicas.copy(),
        resizes=resizes,
    )


def _p95(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(np.percentile(x, EKS_RO_PERCENTILE)) if x.size else 0.0


# ---------------------------------------------------------------------------
# HPA on CPU utilization (upstream defaults)
# ---------------------------------------------------------------------------

HPA_TARGET_UTILIZATION = 0.7
HPA_TOLERANCE = 0.1
HPA_SCALE_DOWN_STABILIZATION_MIN = 5
HPA_METRICS_LAG_MIN = 1  # metrics-server window
HPA_POD_READY_MIN = 1  # new pods take about a minute to serve


def hpa_cpu(
    cpu_usage: np.ndarray,
    cpu_request: float,
    memory_request: float,
    replicas: np.ndarray,
    max_replicas_factor: int = 10,
) -> Allocation:
    """HPA with a 70% CPU target, minReplicas 1, maxReplicas 10x the observed max.

    Demand is per-pod usage x observed replicas. Requests stay as set. Memory
    per pod is assumed not to change with replica count.
    """
    n = len(cpu_usage)
    total = np.nan_to_num(cpu_usage) * replicas
    max_r = max(1, int(np.nanmax(replicas)) * max_replicas_factor)
    current = max(1, int(round(replicas[0])))
    desired_hist: list[int] = []
    pending_up: list[tuple[int, int]] = []  # (effective_at, replicas)
    effective = np.empty(n)
    for t in range(n):
        # scale-ups land after pods are ready
        while pending_up and pending_up[0][0] <= t:
            current = max(current, pending_up.pop(0)[1])
        seen = total[max(0, t - HPA_METRICS_LAG_MIN)]
        util = seen / (current * cpu_request) if cpu_request > 0 else 0.0
        if abs(util / HPA_TARGET_UTILIZATION - 1) <= HPA_TOLERANCE:
            desired = current
        else:
            desired = int(np.ceil(seen / (cpu_request * HPA_TARGET_UTILIZATION)))
        desired = min(max(desired, 1), max_r)
        desired_hist.append(desired)
        if desired > current:
            pending_up.append((t + HPA_POD_READY_MIN, desired))
        else:
            window = desired_hist[-HPA_SCALE_DOWN_STABILIZATION_MIN:]
            target_down = max(window)
            current = min(current, target_down)
        effective[t] = current

    per_pod = total / effective
    return Allocation(
        policy="hpa_cpu",
        cpu=np.full(n, cpu_request),
        memory=np.full(n, memory_request),
        replicas=effective,
        cpu_per_pod_usage=per_pod,
    )


# ---------------------------------------------------------------------------
# Thoras: per-pod requests from stored forecasts
# ---------------------------------------------------------------------------


def thoras_from_predictions(
    index: pd.DatetimeIndex,
    cpu_pred: pd.DataFrame | None,
    mem_pred: pd.DataFrame | None,
    cpu_request: float,
    memory_request: float,
    replicas: np.ndarray,
    cpu_scale_down: float = 0.0,
    memory_scale_down: float = 0.0,
    cpu_scale_up: float = 0.0,
    memory_scale_up: float = 0.0,
) -> Allocation:
    """Per-pod requests from the buffered forecasts, each held until the next.

    Before the first forecast the requests as set apply. A forecast is applied
    when it is higher than the current request, or lower by more than the
    resource's scale-down threshold (the AST's vertical `scale_down` percent,
    0 by default). Applied as resizes; see thoras_memory_restarts.
    """
    n = len(index)

    def series(
        pred: pd.DataFrame | None, fallback: float, scale_down: float, scale_up: float
    ) -> tuple[np.ndarray, list[int]]:
        out = np.full(n, fallback)
        changes: list[int] = []
        if pred is None or pred.empty:
            return out, changes
        pos = index.get_indexer(pd.DatetimeIndex(pred["timestamp"]))
        vals = pred["buffered"].to_numpy()
        order = np.argsort(pos)
        pos, vals = pos[order], vals[order]
        cur = fallback
        for i, (p, v) in enumerate(zip(pos, vals)):
            if p < 0:
                continue
            end = pos[i + 1] if i + 1 < len(pos) else n
            if v > cur * (1 + scale_up) or v < cur * (1 - scale_down):
                if v != cur:
                    changes.append(int(p))
                cur = v
            out[p:end] = cur
        return out, changes

    cpu, cpu_changes = series(cpu_pred, cpu_request, cpu_scale_down, cpu_scale_up)
    mem, mem_changes = series(mem_pred, memory_request, memory_scale_down, memory_scale_up)
    return Allocation(
        policy="thoras",
        cpu=cpu,
        memory=mem,
        replicas=replicas.copy(),
        resizes=sorted(set(cpu_changes) | set(mem_changes)),
    )


# The operator's OOM remediation (go/cmd/operator: reconciler.go, helpers.go).
THORAS_OOM_MULTIPLIER = 1.2  # --oom-memory-multiplier default
THORAS_OOM_COOLDOWN_MIN = 2  # --oom-memory-adjustment-cooldown default
THORAS_OOM_WINDOW_MIN = 4 * 60  # stabilization window: max(forecast interval, 4h)


def thoras_oom_remediation(
    alloc: Allocation, mem_usage: np.ndarray, mem_limit_ratio: float | None
) -> Allocation:
    """After an OOM kill, memory goes to 1.2x the current request (limit
    alongside) and overrides forecasts for the stabilization window; another
    kill after the cooldown compounds it."""
    fixed = alloc.memory_limit
    if fixed is None and not mem_limit_ratio:
        return alloc
    mem = alloc.memory.copy()
    lim = fixed.copy() if fixed is not None else mem * mem_limit_ratio
    held_until, held_mem, held_lim, last = -1, 0.0, 0.0, -(10**9)
    for t in range(len(mem)):
        if t < held_until:
            mem[t] = max(mem[t], held_mem) if fixed is not None else held_mem
            lim[t] = max(lim[t], held_lim) if fixed is not None else held_lim
        m = mem_usage[t]
        if not np.isnan(m) and m > lim[t] and t - last >= THORAS_OOM_COOLDOWN_MIN:
            held_mem, held_lim = mem[t] * THORAS_OOM_MULTIPLIER, lim[t] * THORAS_OOM_MULTIPLIER
            held_until, last = t + 1 + THORAS_OOM_WINDOW_MIN, t
            alloc.resizes.append(t + 1)
    alloc.memory = mem
    if fixed is not None:
        alloc.memory_limit = lim
    alloc.resizes = sorted(set(alloc.resizes))
    return alloc


def thoras_memory_restarts(alloc: Allocation, memory_limit_set: bool) -> Allocation:
    """With a memory limit, in-place resize can't lower the limit, so the
    operator restarts the pods (AllowRestartOnMemoryLimitDecrease). Each limit
    decrease is a restart; lowering only the request is not."""
    if memory_limit_set:
        limit = alloc.memory_limit if alloc.memory_limit is not None else alloc.memory
        drops = np.flatnonzero(np.diff(limit) < 0) + 1
        alloc.evictions = sorted(set(alloc.evictions) | set(drops.tolist()))
    return alloc
