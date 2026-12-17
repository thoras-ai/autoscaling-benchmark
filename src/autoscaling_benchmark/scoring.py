"""
Reliability and cost scores for one allocation on one workload, and the
cross-workload summaries.

Limits follow the workload's own limit:request ratio, so a policy that lowers
the request lowers the limit with it (VPA's default behavior). With no limit
set, nothing is OOM-killed or throttled, but time above the request is still
counted: the scheduler did not reserve that capacity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .policies import GIB, Allocation

HOURS_PER_YEAR = 8760


@dataclass(frozen=True)
class Prices:
    cpu: float  # $ per core-hour
    memory: float  # $ per GiB-hour


GCE = Prices(cpu=0.031611, memory=0.004237)  # N2 on-demand, us-central1 (GKE Standard nodes)
# m5.xlarge on-demand, us-east-1: $0.192/h for 4 vCPU and 16 GiB. AWS prices the
# node, not its parts, so the hour is split in N2's CPU:memory price ratio.
_M5_HOUR, _M5_CPU, _M5_GIB = 0.192, 4, 16
_EC2_CPU = _M5_HOUR / (_M5_CPU + _M5_GIB * GCE.memory / GCE.cpu)
EC2 = Prices(cpu=_EC2_CPU, memory=_EC2_CPU * GCE.memory / GCE.cpu)
AUTOPILOT = Prices(cpu=0.0445, memory=0.0049225)  # general-purpose pods, us-central1
CLOUDS = {"aws": EC2, "gcp": GCE}


@dataclass
class Score:
    policy: str
    minutes: int
    oom_kills: int  # episodes of memory above the limit
    oom_minutes: int
    mem_above_request_pct: float  # share of minutes
    cpu_throttled_pct: float  # share of minutes above the CPU limit
    cpu_above_request_pct: float  # share of minutes above the CPU request
    cpu_shortfall_pct: float  # CPU demand above the request, share of total demand
    restarts: int  # OOM kills plus evictions
    evictions: int
    resizes: int
    cost_per_year: float
    avg_replicas: float
    avg_cpu_request: float
    avg_memory_request_gib: float


def score(
    alloc: Allocation,
    cpu_usage: np.ndarray,
    mem_usage: np.ndarray,
    cpu_limit_ratio: float | None,
    mem_limit_ratio: float | None,
    prices: Prices = EC2,
) -> Score:
    cpu_pp = alloc.cpu_per_pod_usage if alloc.cpu_per_pod_usage is not None else cpu_usage
    valid_c = ~np.isnan(cpu_pp)
    valid_m = ~np.isnan(mem_usage)
    c = np.where(valid_c, cpu_pp, 0.0)
    m = np.where(valid_m, mem_usage, 0.0)

    shortfall = np.maximum(c - alloc.cpu, 0.0) * alloc.replicas
    demand = c * alloc.replicas
    if alloc.cpu_limit is not None:
        throttled = valid_c & (c > alloc.cpu_limit)  # NaN limit: none set
    elif cpu_limit_ratio:
        throttled = valid_c & (c > alloc.cpu * cpu_limit_ratio)
    else:
        throttled = np.zeros(len(c), bool)
    if alloc.memory_limit is not None:
        oom = valid_m & (m > alloc.memory_limit)
    elif mem_limit_ratio:
        oom = valid_m & (m > alloc.memory * mem_limit_ratio)
    else:
        oom = np.zeros(len(m), bool)
    oom_kills = _episodes(oom)
    cost_per_hour = (alloc.cpu * prices.cpu + alloc.memory / GIB * prices.memory) * alloc.replicas
    nc, nm = max(valid_c.sum(), 1), max(valid_m.sum(), 1)

    return Score(
        policy=alloc.policy,
        minutes=len(alloc.cpu),
        oom_kills=oom_kills,
        oom_minutes=int(oom.sum()),
        mem_above_request_pct=float((valid_m & (m > alloc.memory)).sum() / nm),
        cpu_throttled_pct=float(throttled.sum() / nc),
        cpu_above_request_pct=float((valid_c & (c > alloc.cpu)).sum() / nc),
        cpu_shortfall_pct=float(shortfall.sum() / demand.sum()) if demand.sum() > 0 else 0.0,
        restarts=oom_kills + len(alloc.evictions),
        evictions=len(alloc.evictions),
        resizes=len(alloc.resizes),
        cost_per_year=float(cost_per_hour.mean() * HOURS_PER_YEAR),
        avg_replicas=float(alloc.replicas.mean()),
        avg_cpu_request=float(alloc.cpu.mean()),
        avg_memory_request_gib=float(alloc.memory.mean() / GIB),
    )


def as_row(s: Score, **extra) -> dict:
    return {**extra, **asdict(s)}


def _episodes(mask: np.ndarray) -> int:
    if mask.size == 0:
        return 0
    m = mask.astype(np.int8)
    return int(m[0] + np.count_nonzero(np.diff(m) == 1))


# ---------------------------------------------------------------------------
# Summaries across workloads
# ---------------------------------------------------------------------------


def summarize(rows: pd.DataFrame, by: list[str], baseline: dict | None = None) -> pd.DataFrame:
    """Totals per group. `baseline` selects the row that cost_vs_baseline is
    relative to, e.g. {"policy": "requests_as_set"}."""
    g = rows.groupby(by, dropna=False, sort=False)
    out = pd.DataFrame(
        {
            "workloads": g["workload"].nunique(),
            "oom_kills": g["oom_kills"].sum(min_count=1),  # NaN when no workload recorded them
            "workloads_with_oom": g["oom_kills"].apply(
                lambda s: (s > 0).sum() if s.notna().any() else np.nan
            ),
            "restarts_per_workload_day": g["restarts"].sum(min_count=1) / g["days"].sum(),
            "cpu_throttled_pct": g["cpu_throttled_pct"].mean(),
            "cpu_above_request_pct": g["cpu_above_request_pct"].mean(),
            "mem_above_request_pct": g["mem_above_request_pct"].mean(),
            "cost_per_year": g["cost_per_year"].sum(),
        }
    ).reset_index()
    if baseline:
        mask = np.logical_and.reduce([out[k] == v for k, v in baseline.items()])
        if mask.any():
            out["cost_vs_baseline"] = out["cost_per_year"] / out.loc[mask, "cost_per_year"].iloc[0] - 1
    return out


def head_to_head(rows: pd.DataFrame, a: str, b: str, by: list[str] | None = None) -> pd.DataFrame:
    """Per-workload wins, losses and ties of policy `a` against `b`."""
    by = by or []
    out = []
    for key, grp in rows.groupby(by) if by else [((), rows)]:
        pa = grp[grp.policy == a].set_index("workload")
        pb = grp[grp.policy == b].set_index("workload")
        common = pa.index.intersection(pb.index)
        rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        rec |= {"policy": a, "against": b, "workloads": len(common)}
        for metric in ("cpu_above_request_pct", "mem_above_request_pct", "cost_per_year"):
            x, y = pa.loc[common, metric], pb.loc[common, metric]
            rec |= {f"{metric}_better": int((x < y).sum()), f"{metric}_worse": int((x > y).sum())}
        out.append(rec)
    return pd.DataFrame(out)


def table(df: pd.DataFrame) -> str:
    """Plain markdown table, without pandas' optional tabulate dependency."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _count(v) -> str:
    return "not recorded" if pd.isna(v) else str(int(v))


def _num(v) -> str:
    return "not recorded" if pd.isna(v) else f"{v:.2f}"


def to_markdown(summary: pd.DataFrame, title: str, label: str = "policy") -> str:
    head = (
        f"| {label} | OOM kills | Workloads with OOM | Restarts/workload-day | CPU throttled "
        "| CPU above request | Memory above request | Cost/yr | vs baseline |"
    )
    lines = [f"# {title}", "", head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in summary.iterrows():
        vs = f"{r.cost_vs_baseline:+.0%}" if "cost_vs_baseline" in r and pd.notna(r.cost_vs_baseline) else ""
        lines.append(
            f"| {r[label]} | {_count(r.oom_kills)} | {_count(r.workloads_with_oom)}/{int(r.workloads)} | "
            f"{_num(r.restarts_per_workload_day)} | {r.cpu_throttled_pct:.1%} | {r.cpu_above_request_pct:.1%} | "
            f"{r.mem_above_request_pct:.1%} | ${r.cost_per_year:,.0f} | {vs} |"
        )
    return "\n".join(lines) + "\n"
