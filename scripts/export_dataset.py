"""
Build the Hugging Face dataset folder from extracts and `compare` runs.

    uv run python scripts/export_dataset.py --out dataset \
        --trace google-2019=data/google-2019 --trace alibaba-2018=data/alibaba-2018:ids \
        --runs results/alibaba-* results/google-*

A trace given as NAME=DIR ships its per-minute usage; NAME=DIR:ids ships only
the workload table (selected services, requests, limits) and forecasts
without their `actual` column, for traces whose terms don't allow
redistributing usage. Each run directory must hold
compare.json, compare.csv and forecasts/; its trace is the --trace whose
directory name matches compare.json's source.

Writes:
    workloads/<trace>.parquet           one row per workload
    usage/<trace>.parquet               per-pod usage per minute (unless :ids)
    forecasts/<trace>/<scenario>.parquet  stored Thoras forecasts
    results/<trace>/<scenario>.parquet  compare scores, one row per workload, cloud and policy
    README.md                           the card, from --card with its placeholders filled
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
            if "usage" in recorded and not forecasts.same_usage(recorded["usage"], fp):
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
                    forecaster_version=recorded.get("forecaster_version"),
                )
            )
    df = pd.concat(frames, ignore_index=True)
    df["forecaster_version"] = df["forecaster_version"].astype("string")
    lead = ["trace", "scenario", "workload", "mode", "metric"]
    return df[lead + [c for c in df.columns if c not in lead]]


TRACES = {
    "alibaba-2018": (
        "Alibaba 2018",
        "[Alibaba cluster-trace-v2018](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018)",
        "`extract-alibaba --trace-dir <trace> --apps 40`",
    ),
    "google-2019": (
        "Google 2019",
        "[Google cluster data 2019, cell a](https://github.com/google/cluster-data), CC-BY 4.0",
        "the queries in the repository's `traces/google-2019/`",
    ),
}
SCENARIOS = {
    "sized": "Stable",
    "growth": "Growth",
    "seasonal": "Busy hours",
    "spikes": "Daily spike",
    "random-spikes": "Random spikes",
}
MANAGED = {"aws": "eks_resource_optimization", "gcp": "gke_autopilot"}
MANAGED_NAME = {"aws": "EKS resource optimization", "gcp": "GKE Autopilot"}


def _split(scenario: str) -> str:
    return scenario.replace("-", "_")


def _configs(out: Path) -> str:
    lines = []
    for kind in ("results", "forecasts"):
        for d in sorted((out / kind).iterdir()):
            lines.append(f"  - config_name: {kind}_{d.name.replace('-', '_')}")
            if kind == "results" and not any("default: true" in x for x in lines):
                lines.append("    default: true")
            lines.append("    data_files:")
            for f in sorted(d.glob("*.parquet"), key=lambda f: list(SCENARIOS).index(f.stem)):
                lines += [f"      - split: {_split(f.stem)}", f"        path: {kind}/{d.name}/{f.name}"]
    for kind in ("workloads", "usage"):
        if (out / kind).exists():
            lines += [f"  - config_name: {kind}", "    data_files:"]
            for f in sorted((out / kind).glob("*.parquet")):
                lines += [f"      - split: {f.stem.replace('-', '_')}", f"        path: {kind}/{f.name}"]
    return "\n".join(lines)


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _day(d: float) -> str:
    return f"{round(d):g}" if abs(d - round(d)) < 1 / 24 else f"{d:.1f}"


def _results(out: Path) -> str:
    text = []
    for d in sorted((out / "results").iterdir()):
        frames = [pd.read_parquet(f) for f in d.glob("*.parquet")]
        df = pd.concat(frames, ignore_index=True)
        start = df.tune_days.iloc[0] or 0
        end = start + df.days.iloc[0]
        text.append(
            f"### {TRACES[d.name][0]}: {df.workload.nunique()} services, scored days {_day(start)} to {_day(end)}\n"
        )
        text.append(
            "| Scenario | Cloud | Cloud's own option | CPU throttled, Thoras | CPU throttled, cloud's own "
            "| OOM kills, Thoras | OOM kills, cloud's own | Saved, Thoras | Saved, cloud's own |"
        )
        text.append("|---|---|---|---|---|---|---|---|---|")
        for scenario in SCENARIOS:
            for cloud in ("aws", "gcp"):
                g = df[(df.scenario == scenario) & (df.cloud == cloud)]
                if g.empty:
                    continue
                base = g[g.policy == "requests_as_set"].cost_per_year.sum()
                t, m = g[g.policy == "thoras_reliability"], g[g.policy == MANAGED[cloud]]
                if t.empty:
                    raise ValueError(
                        f"{d.name} {scenario}: no thoras_reliability results (run compare with --tune-days and --tuning replay)"
                    )
                text.append(
                    f"| {SCENARIOS[scenario]} | {cloud.upper()} | {MANAGED_NAME[cloud]} "
                    f"| {_pct(t.cpu_throttled_pct.mean())} | {_pct(m.cpu_throttled_pct.mean())} "
                    f"| {int(t.oom_kills.sum())} | {int(m.oom_kills.sum())} "
                    f"| {1 - t.cost_per_year.sum() / base:.0%} | {1 - m.cost_per_year.sum() / base:.0%} |"
                )
        text.append("")
    return "\n".join(text)


OPTION_NAMES = {
    "thoras_reliability": "Thoras (reliability-tuned)",
    "thoras_balanced": "Thoras (balanced-tuned)",
    "thoras_savings": "Thoras (savings-tuned)",
    "thoras": "Thoras (default)",
    "eks_resource_optimization": "EKS Auto Mode resource optimization",
    "gke_autopilot": "GKE Autopilot",
    "native_vpa": "Kubernetes VPA",
    "hpa_cpu": "Kubernetes HPA",
    "requests_as_set": "Requests as set",
}


def _averages(out: Path) -> str:
    """One row per option: throttling averaged over runs, cost against requests as set at AWS prices (Autopilot at GCP)."""
    df = pd.concat(
        [
            pd.read_parquet(f).assign(run=f"{d.name}/{f.stem}")
            for d in (out / "results").iterdir()
            for f in d.glob("*.parquet")
        ],
        ignore_index=True,
    )
    rows = []
    for policy, name in OPTION_NAMES.items():
        cloud = "gcp" if policy == "gke_autopilot" else "aws"
        g = df[(df.policy == policy) & (df.cloud == cloud)]
        if g.empty:
            continue
        base = df[(df.policy == "requests_as_set") & (df.cloud == cloud)].cost_per_year.sum()
        change = g.cost_per_year.sum() / base - 1
        cost = (
            "baseline"
            if policy == "requests_as_set"
            else f"{abs(change):.0%} {'lower' if change < 0 else 'higher'}"
        )
        rows.append((g.groupby("run").cpu_throttled_pct.mean().mean(), name, cost))
    lines = ["| Option | CPU throttled | Cost vs. requests as set |", "|---|---|---|"]
    lines += [f"| {name} | {_pct(t)} | {cost} |" for t, name, cost in sorted(rows)]
    return "\n".join(lines)


def _traces(out: Path, traces: dict) -> str:
    lines = []
    for name, (_, with_usage) in traces.items():
        label, _, how = TRACES[name]
        if with_usage:
            lines.append(f"- {label}: usage included.")
        else:
            lines.append(
                f"- {label}: usage not included. Download the trace and extract the services in "
                f"`workloads/{name}.parquet` with {how}."
            )
    return "\n".join(lines)


def _card(template: Path, out: Path, traces: dict) -> None:
    s = template.read_text()
    s = s.replace("{{CONFIGS}}", _configs(out))
    s = s.replace("{{AVERAGES}}", _averages(out))
    s = s.replace("{{RESULTS}}", _results(out))
    s = s.replace("{{TRACES}}", _traces(out, traces))
    s = s.replace("{{SOURCES}}", "\n".join(f"- {TRACES[n][1]}" for n in traces))
    (out / "README.md").write_text(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--trace", action="append", required=True, help="NAME=DIR or NAME=DIR:ids")
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--card", type=Path, default=Path(__file__).parent.parent / "dataset" / "card.md")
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
        if not traces[trace][1]:  # `actual` is derived usage; compare recomputes it from the trace
            fc = fc.drop(columns="actual")
        # a version is a label: "5.10" stays "5.10", and only an empty field is missing
        res = pd.read_csv(run / "compare.csv", converters={"forecaster_version": lambda v: v or None}).assign(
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

    _card(args.card, args.out, traces)


if __name__ == "__main__":
    main()
