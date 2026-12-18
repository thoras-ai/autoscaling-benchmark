"""
Reliability benchmark command line.

    B="python -m autoscaling_benchmark"
    $B extract-alibaba --trace-dir ~/alibaba-trace-v2018 --out results/alibaba-data
    $B forecast   --data SOURCE --out DIR --forecaster module:function
    $B compare    --data SOURCE --out DIR [--tune-days 3] [--baselines-only]
    $B cost-curve --data SOURCE --out DIR
    $B matched    --data SOURCE --out DIR

SOURCE is a directory written by an extract-* command. Thoras forecasts are
read from DIR/forecasts/, either copied from the published dataset or
written by `forecast`. Each command writes DIR/<command>.csv (one
row per workload and policy), DIR/<command>.md (summary) and
DIR/<command>_skipped.csv.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import alibaba, comparisons, forecasts, savings_preview, scenarios, tuning, workloads
from .scoring import head_to_head, summarize, table, to_markdown


def _results(names: list[str], workers: int, command: str, source: str, out: str, opts: dict, scenario):
    """(name, result) per workload as each finishes; with one worker, in this process."""

    def failed(name: str, e: Exception) -> dict:  # report and keep going
        return {"workload": name, "skipped": f"error: {e!r}"}

    if workers == 1:
        for n in names:
            try:
                yield n, comparisons.run_one(command, source, n, out, opts, scenario)
            except Exception as e:
                yield n, failed(n, e)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(comparisons.run_one, command, source, n, out, opts, scenario): n for n in names}
        for f in as_completed(futs):
            try:
                yield futs[f], f.result()
            except Exception as e:
                yield futs[f], failed(futs[f], e)


def _run(command: str, args: argparse.Namespace, opts: dict) -> tuple[pd.DataFrame, list]:
    source = args.data
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = workloads.names(source)
    if args.only:
        wanted = {n.strip() for n in args.only.split(",")}
        names = [n for n in names if n in wanted]
    print(f"{command}: {len(names)} workloads in {workloads.describe(source)}", flush=True)
    (out / f"{command}.json").write_text(
        json.dumps({"source": source, "scenario": args.scenario, **opts}, indent=1, default=str)
    )

    rows, skipped = [], []
    task = (command, source, str(out), opts, args.scenario)
    for i, (name, r) in enumerate(_results(names, args.workers, *task), 1):
        if "skipped" in r:
            skipped.append((name, r["skipped"]))
            print(f"[{i}/{len(names)}] {name}: skipped ({r['skipped']})", flush=True)
        else:
            rows.extend(r["rows"])
            print(f"[{i}/{len(names)}] {name}: {r['elapsed']:.0f}s", flush=True)

    pd.DataFrame(skipped, columns=["workload", "reason"]).to_csv(out / f"{command}_skipped.csv", index=False)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(out / f"{command}.csv", index=False)
    else:  # don't leave an earlier run's scores beside this run's settings
        for ext in ("csv", "md"):
            (out / f"{command}.{ext}").unlink(missing_ok=True)
    if df.empty and command != "forecast":
        reasons = pd.Series([r for _, r in skipped]).value_counts().to_dict()
        print(f"nothing scored; skipped: {reasons}", flush=True)
    return df, skipped


def _kills(recorded: pd.Series) -> str:
    """Recorded OOM kills across workloads, saying how many had no kill counts."""
    missing = int(recorded.isna().sum())
    if missing == len(recorded):
        return "OOM kills not recorded"
    text = f"{recorded.sum():g} OOM kills"
    return text + (f" ({missing} workloads without kill counts)" if missing else "")


def _write_summary(out: Path, command: str, text: str) -> None:
    (Path(out) / f"{command}.md").write_text(text)
    print(text)


# ---------------------------------------------------------------------------
# Commands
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


def cmd_forecast(args):
    version = forecasts.forecaster_version(args.forecaster, args.version)
    other = forecasts.stored_versions(Path(args.out)) - {version}
    if other:
        raise SystemExit(
            f"{args.out} holds forecasts from forecaster version {', '.join(sorted(map(str, other)))}, "
            f"not {version}; use another --out"
        )
    opts = {"modes": args.modes.split(","), "forecaster": args.forecaster, "schedule": args.schedule}
    opts |= {"horizon_min": args.horizon_min, "every_min": args.every_min, "version": version}
    _run("forecast", args, opts)


def cmd_compare(args):
    versions = set() if args.baselines_only else forecasts.stored_versions(Path(args.out))
    if len(versions) > 1:
        found = ", ".join(sorted(map(str, versions)))
        raise SystemExit(f"{args.out} holds forecasts from different forecaster versions ({found})")
    df, skipped = _run(
        "compare",
        args,
        {
            "tune_days": args.tune_days,
            "baselines_only": args.baselines_only,
            "tuning_rule": args.tuning,
            "observe_days": args.observe_days,
        },
    )
    if df.empty:
        return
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
    _write_summary(args.out, "compare", text)


def cmd_cost_curve(args):
    df, skipped = _run("cost-curve", args, {})
    if df.empty:
        return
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
    text += f"\n{df.workload.nunique()} workloads, all days, {len(skipped)} skipped.\n"
    _write_summary(args.out, "cost-curve", text)


def cmd_matched(args):
    df, skipped = _run("matched", args, {})
    if df.empty:
        return
    text = ""
    for base, grp in df.groupby("matched_to", sort=False):
        summary = summarize(grp, ["policy"])
        text += to_markdown(summary, f"Same average size as {base}") + "\n"
        others = [p for p in grp.policy.unique() if p != base]
        text += table(pd.concat([head_to_head(grp, p, base) for p in others])) + "\n\n"
    text += f"{df.workload.nunique()} workloads, all days, {len(skipped)} skipped.\n"
    _write_summary(args.out, "matched", text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m autoscaling_benchmark")
    sub = ap.add_subparsers(dest="command", required=True)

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

    def common(p):
        p.add_argument("--data", required=True, help="Directory written by an extract-* command")
        p.add_argument("--out", required=True)
        p.add_argument("--workers", type=int, default=4, help="1: run in this process")
        p.add_argument("--only", help="Comma-separated workload names")
        p.add_argument(
            "--scenario",
            choices=sorted(scenarios.SCENARIOS),
            help="Load scenario applied to every policy; use a separate --out per scenario",
        )
        return p

    f = common(sub.add_parser("forecast", help="Write Thoras forecasts with an external forecaster"))
    f.add_argument("--forecaster", required=True, help="module:function to call per workload and metric")
    f.add_argument("--modes", default=",".join(forecasts.MODES))
    f.add_argument("--schedule", default="production", help="Passed to the forecaster and recorded")
    f.add_argument(
        "--version", default=None, help="Forecaster version to record (default: the module's VERSION)"
    )
    f.add_argument(
        "--horizon-min", type=int, default=15, help="How far ahead each forecast looks (forecast_blocks)"
    )
    f.add_argument(
        "--every-min", type=int, default=15, help="How often a forecast is made (forecast_interval)"
    )
    f.set_defaults(fn=cmd_forecast)

    u = sub.add_parser("unpack-forecasts", help="Split a dataset forecasts file into DIR/forecasts/")
    u.add_argument("file", type=Path)
    u.add_argument("--out", required=True, type=Path)
    u.set_defaults(fn=lambda a: print(f"{forecasts.unpack(a.file, a.out)} files written"))

    c = common(sub.add_parser("compare", help="Every policy as configured"))
    c.add_argument(
        "--tune-days", type=float, default=0.0, help="Tune Thoras on the first N days, score the rest"
    )
    c.add_argument(
        "--tuning",
        choices=("replay", "playbook", "coverage"),
        default="replay",
        help="How --tune-days picks Thoras's settings",
    )
    c.add_argument(
        "--observe-days",
        type=float,
        default=0.0,
        help="Tune on only the last N days before --tune-days (0: all of them)",
    )
    c.add_argument("--baselines-only", action="store_true", help="Skip Thoras (no forecasts needed)")
    c.set_defaults(fn=cmd_compare)

    common(sub.add_parser("cost-curve", help="Thoras at uniform buffers vs the baselines")).set_defaults(
        fn=cmd_cost_curve
    )
    common(sub.add_parser("matched", help="Thoras and a flat cut at each baseline's size")).set_defaults(
        fn=cmd_matched
    )

    args = ap.parse_args(argv)
    if getattr(args, "data", None):
        args.data = str(Path(args.data).expanduser().resolve())
    args.fn(args)


if __name__ == "__main__":
    main()
