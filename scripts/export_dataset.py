"""
Build the Hugging Face dataset folder from extracts and `compare` runs.

    uv run python scripts/export_dataset.py --out dataset \
        --trace google-2019=data/google-2019 --trace alibaba-2018=data/alibaba-2018:ids \
        --runs results/alibaba-* results/google-*

A trace given as NAME=DIR ships its per-minute usage; NAME=DIR:ids ships only
the workload table (selected services, requests, limits), for traces whose
terms don't allow redistributing the usage. Each run directory must hold
compare.json, compare.csv and forecasts/; its trace is the --trace whose
directory name matches compare.json's source.

Writes:
    workloads/<trace>.parquet           one row per workload
    usage/<trace>.parquet               per-pod usage per minute (unless :ids)
    forecasts/<trace>/<scenario>.parquet  stored Thoras forecasts
    results/<trace>/<scenario>.parquet  compare scores, one row per workload, cloud and policy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from autoscaling_benchmark import forecasts, scenarios, workloads


def _workloads(name: str, source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, usage = [], []
    for n in workloads.names(source):
        w = workloads.load(source, n)
        if w is None:
            continue
        rows.append(
            {
                "trace": name,
                "workload": n,
                "cpu_request": w.cpu_request,
                "memory_request": w.memory_request,
                "cpu_limit": w.cpu_limit,
                "memory_limit": w.memory_limit,
                "replicas": w.replicas,
                "resolution_min": w.resolution_min,
            }
        )
        u = w.usage.reset_index()
        u.columns = ["timestamp", "cpu", "memory"]
        usage.append(u.assign(trace=name, workload=n)[["trace", "workload", "timestamp", "cpu", "memory"]])
    return pd.DataFrame(rows), pd.concat(usage, ignore_index=True)


def _forecasts(run: Path, trace: str, source: str, scenario: str) -> pd.DataFrame:
    frames = []
    for n in workloads.names(source):
        w = workloads.load(source, n)
        if w is None:
            continue
        fp = forecasts.fingerprint(scenarios.apply(scenario, w))
        for mode in forecasts.MODES:
            path = forecasts.cache_path(run, n, mode)
            if not path.exists():
                continue
            meta = path.with_suffix(".json")
            recorded = json.loads(meta.read_text()) if meta.exists() else {}
            if recorded.get("usage", fp) != fp:
                raise ValueError(f"{path}: made from other usage than {trace} {scenario}")
            frames.append(
                pd.read_parquet(path).assign(
                    trace=trace,
                    scenario=scenario,
                    workload=n,
                    mode=mode,
                    usage_fingerprint=fp,
                    schedule=recorded.get("schedule"),
                    horizon_min=recorded.get("horizon_min"),
                    every_min=recorded.get("every_min"),
                )
            )
    df = pd.concat(frames, ignore_index=True)
    lead = ["trace", "scenario", "workload", "mode", "metric"]
    return df[lead + [c for c in df.columns if c not in lead]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--trace", action="append", required=True, help="NAME=DIR or NAME=DIR:ids")
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    args = ap.parse_args()

    traces = {}
    for spec in args.trace:
        name, _, rest = spec.partition("=")
        source, _, kind = rest.partition(":")
        traces[name] = (str(Path(source).expanduser().resolve()), kind != "ids")

    for name, (source, with_usage) in traces.items():
        wl, usage = _workloads(name, source)
        (args.out / "workloads").mkdir(parents=True, exist_ok=True)
        wl.to_parquet(args.out / "workloads" / f"{name}.parquet", index=False)
        if with_usage:
            (args.out / "usage").mkdir(parents=True, exist_ok=True)
            usage.to_parquet(args.out / "usage" / f"{name}.parquet", index=False)
        print(f"{name}: {len(wl)} workloads" + (f", {len(usage)} usage rows" if with_usage else ""))

    by_dir = {Path(s).name: n for n, (s, _) in traces.items()}
    for run in args.runs:
        cfg = json.loads((run / "compare.json").read_text())
        trace = by_dir[Path(cfg["source"]).name]
        source, scenario = traces[trace][0], cfg["scenario"]
        fc = _forecasts(run, trace, source, scenario)
        res = pd.read_csv(run / "compare.csv").assign(
            trace=trace,
            scenario=scenario,
            tune_days=cfg.get("tune_days"),
            observe_days=cfg.get("observe_days"),
            tuning_rule=cfg.get("tuning_rule"),
        )
        for kind, df in (("forecasts", fc), ("results", res)):
            path = args.out / kind / trace / f"{scenario}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
        print(f"{trace} {scenario}: {len(fc)} forecast rows, {len(res)} result rows")


if __name__ == "__main__":
    main()
