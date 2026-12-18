"""
The CPU and memory workload type: per-pod CPU and memory usage replayed
against vertical and horizontal policies, scored on throttling, OOM kills and
cost. Its sources are the Alibaba and Google traces, savings-preview exports
and the published dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import alibaba, comparisons, forecasts, savings_preview, tuning, workloads
from .harness import WorkloadType
from .scoring import head_to_head, summarize, table, to_markdown

# ---------------------------------------------------------------------------
# Extract commands
# ---------------------------------------------------------------------------


def cmd_extract_alibaba(args):
    alibaba.extract(
        args.trace_dir.expanduser(),
        args.out,
        args.apps,
        args.min_replicas,
        args.seed,
        args.max_rows,
        args.slot_min,
    )


def _days(text: str) -> float:
    v = float(text)
    if not v >= 0:  # also refuses NaN
        raise argparse.ArgumentTypeError(f"not a number of days: {text}")
    return v


def cmd_extract_savings_preview(args):
    n, skipped = savings_preview.extract(args.file.expanduser(), args.out, args.name, min_days=args.min_days)
    for name, reason in skipped:
        print(f"{name}: skipped ({reason})")
    if not n:
        raise SystemExit(f"{args.file}: no container could be read")
    print(f"{n} workloads; score with --data {args.out / 'usage' / (args.name + '.parquet')}")


def cmd_extract_alibaba_2022(args):
    alibaba.extract_2022(
        args.trace_dir.expanduser(), args.out, args.apps, args.min_replicas, args.seed, args.workers
    )


def add_commands(sub) -> None:
    e = sub.add_parser(
        "extract-alibaba", help="Select services from the Alibaba trace and extract their usage"
    )
    e.add_argument("--trace-dir", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--apps", type=int, default=40)
    e.add_argument("--min-replicas", type=int, default=4)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument(
        "--max-rows", type=int, default=None, help="Stop after this many rows (works on a partial download)"
    )
    e.add_argument("--slot-min", type=int, default=1)
    e.set_defaults(fn=cmd_extract_alibaba)

    e2 = sub.add_parser(
        "extract-alibaba-2022", help="Select services from Alibaba's 2022 microservices trace"
    )
    e2.add_argument(
        "--trace-dir", required=True, type=Path, help="Directory of MSMetricsUpdate_<i>.tar.gz files"
    )
    e2.add_argument("--out", required=True, type=Path)
    e2.add_argument("--apps", type=int, default=40)
    e2.add_argument("--min-replicas", type=int, default=4)
    e2.add_argument("--seed", type=int, default=0)
    e2.add_argument("--workers", type=int, default=6)
    e2.set_defaults(fn=cmd_extract_alibaba_2022)

    g = sub.add_parser("extract-google-2019", help="Convert the BigQuery pull from Google's 2019 trace")
    g.add_argument(
        "--trace-dir", required=True, type=Path, help="Directory with usage.csv, requests.csv, picked.txt"
    )
    g.add_argument("--out", required=True, type=Path)
    g.set_defaults(fn=lambda a: alibaba.extract_google_2019(a.trace_dir.expanduser(), a.out))

    sp = sub.add_parser(
        "extract-savings-preview", help="Convert a savings-preview export (savings-preview.otlp.json)"
    )
    sp.add_argument("--file", required=True, type=Path, help="The full-resolution file, not the compact one")
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--name", default="savings-preview", help="Name of the dataset files")
    sp.add_argument("--min-days", type=_days, default=1.0, help="Skip containers with less usage than this")
    sp.set_defaults(fn=cmd_extract_savings_preview)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _kills(recorded: pd.Series) -> str:
    """Recorded OOM kills across workloads, saying how many had no kill counts."""
    missing = int(recorded.isna().sum())
    if missing == len(recorded):
        return "OOM kills not recorded"
    text = f"{recorded.sum():g} OOM kills"
    return text + (f" ({missing} workloads without kill counts)" if missing else "")


def compare_summary(df: pd.DataFrame, skipped: list, args) -> str:
    text = ""
    managed = {"aws": "eks_resource_optimization", "gcp": "gke_autopilot"}
    for cloud, grp in df.groupby("cloud", sort=False):
        summary = summarize(grp, ["policy"], baseline={"policy": "requests_as_set"})
        title = f"Benchmark: {workloads.describe(args.data)}, {cloud.upper()}" + (
            f", scenario {args.scenario}" if args.scenario else ""
        )
        text += to_markdown(summary, title)
        for p in ("thoras", "thoras_tuned", *(f"thoras_{n}" for n in tuning.PROFILES)):
            if p in set(grp.policy):
                others = (managed[cloud], "native_vpa", "requests_as_recorded")
                for other in (o for o in others if o in set(grp.policy)):
                    text += "\n" + table(head_to_head(grp, p, other)) + "\n"
    window = f"days {args.tune_days:g} on" if args.tune_days else "all days"
    text += f"\n{df.workload.nunique()} workloads scored ({window}), {len(skipped)} skipped.\n"
    if "cpu_capped_pct" in df:
        per = df.drop_duplicates("workload")
        capped = (per.cpu_capped_pct > 0.01).sum()
        text += (
            f"Recorded: {_kills(per.recorded_oom_kills)}; {capped} workloads with CPU at 95% or "
            "more of the recorded limit in over 1% of minutes, where demand may have exceeded the usage "
            "every policy is scored against.\n"
        )
    return text


def cost_curve_summary(df: pd.DataFrame, skipped: list, args) -> str:
    df["label"] = df.apply(
        lambda r: (
            r.policy
            if r.policy != "thoras"
            else f"thoras {r['mode']} +{r.buffer:.0%}{' with VPA minimums' if r.floors else ''}"
        ),
        axis=1,
    )
    summary = summarize(df, ["label"], baseline={"label": "native_vpa"})
    text = to_markdown(summary, "Thoras at uniform buffers (cost vs native_vpa)", label="label")
    return text + f"\n{df.workload.nunique()} workloads, all days, {len(skipped)} skipped.\n"


def matched_summary(df: pd.DataFrame, skipped: list, args) -> str:
    text = ""
    for base, grp in df.groupby("matched_to", sort=False):
        summary = summarize(grp, ["policy"])
        text += to_markdown(summary, f"Same average size as {base}") + "\n"
        others = [p for p in grp.policy.unique() if p != base]
        text += table(pd.concat([head_to_head(grp, p, base) for p in others])) + "\n\n"
    return text + f"{df.workload.nunique()} workloads, all days, {len(skipped)} skipped.\n"


TYPE = WorkloadType(
    name="cpu",
    metrics=forecasts.METRICS,
    load=workloads.load,
    unloadable="no CPU or memory request set",
    comparisons=comparisons.COMPARISONS,
    summaries={"compare": compare_summary, "cost-curve": cost_curve_summary, "matched": matched_summary},
    add_commands=add_commands,
    scenarios=True,
)
