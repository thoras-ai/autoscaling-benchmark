"""
Reliability benchmark command line.

    B="python -m autoscaling_benchmark"
    $B extract-alibaba --trace-dir ~/alibaba-trace-v2018 --out results/alibaba-data
    $B forecast   --data SOURCE --out DIR --forecaster module:function
    $B compare    --data SOURCE --out DIR [--tune-days 3] [--baselines-only]
    $B cost-curve --data SOURCE --out DIR
    $B matched    --data SOURCE --out DIR
    $B report     DIR DIR [DIR ...] --out FILE.md

SOURCE is a directory written by an extract-* command. Thoras forecasts are
read from DIR/forecasts/, either copied from the published dataset or
written by `forecast`. Each command writes DIR/<command>.csv (one
row per workload and policy), DIR/<command>.md (summary) and
DIR/<command>_skipped.csv. `report` puts the summaries of two or more
`compare` runs in one file, a section per run headed by its workload type and
source, and never adds runs together.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import forecasts, harness, scenarios, workloads
from .cpu import cmd_extract_savings_preview  # noqa: F401


def _results(names: list[str], workers: int, command: str, source: str, out: str, opts: dict, scenario):
    """(name, result) per workload as each finishes; with one worker, in this process."""

    def failed(name: str, e: Exception) -> dict:  # report and keep going
        return {"workload": name, "skipped": f"error: {e!r}"}

    if workers == 1:
        for n in names:
            try:
                yield n, harness.run_one(command, source, n, out, opts, scenario)
            except Exception as e:
                yield n, failed(n, e)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(harness.run_one, command, source, n, out, opts, scenario): n for n in names}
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


def _type(args: argparse.Namespace, command: str) -> harness.WorkloadType:
    """The source's workload type, refusing what it can't run."""
    try:
        kind = harness.of(args.data)
    except ValueError as e:
        raise SystemExit(str(e))
    if args.scenario and not kind.scenarios:
        able = ", ".join(n for n in harness.TYPES if harness.get(n).scenarios)
        raise SystemExit(f"--scenario is for {able} workloads, not {kind.name}")
    if getattr(args, "gpu_prices", None) and kind.name != "gpu":
        raise SystemExit(f"--gpu-prices is for gpu workloads, not {kind.name}")
    if command != "forecast" and command not in kind.comparisons:
        raise SystemExit(f"{command} is not available for {kind.name} workloads")
    return kind


def _write_summary(out: Path, command: str, text: str) -> None:
    (Path(out) / f"{command}.md").write_text(text)
    print(text)


def _compare(command: str, args: argparse.Namespace, opts: dict) -> None:
    kind = _type(args, command)
    df, skipped = _run(command, args, opts | kind.options(command, args))
    if df.empty:
        return
    _write_summary(args.out, command, kind.summaries[command](df, skipped, args))
    if command in kind.figures:
        settings = Path(args.out) / f"{command}.json"
        kept = json.loads(settings.read_text()) | {"summary": kind.figures[command](df)}
        settings.write_text(json.dumps(kept, indent=1, default=str))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_forecast(args):
    version = forecasts.forecaster_version(args.forecaster, args.version)
    other = forecasts.stored_versions(Path(args.out)) - {version}
    if other:
        raise SystemExit(
            f"{args.out} holds forecasts from forecaster version {', '.join(sorted(map(str, other)))}, "
            f"not {version}; use another --out"
        )
    kind = _type(args, "forecast")
    horizons = args.horizon_min
    if len(horizons) > 1 and not kind.per_blocks:
        raise SystemExit(f"--horizon-min takes one value for {kind.name} workloads")
    opts = {"modes": args.modes.split(","), "forecaster": args.forecaster, "schedule": args.schedule}
    opts |= {"horizon_min": horizons[0] if len(horizons) == 1 else horizons}
    opts |= {"every_min": args.every_min, "version": version}
    _run("forecast", args, opts)


def cmd_compare(args):
    versions = set() if args.baselines_only else forecasts.stored_versions(Path(args.out))
    if len(versions) > 1:
        found = ", ".join(sorted(map(str, versions)))
        raise SystemExit(f"{args.out} holds forecasts from different forecaster versions ({found})")
    opts = {
        "tune_days": args.tune_days,
        "baselines_only": args.baselines_only,
        "tuning_rule": args.tuning,
        "observe_days": args.observe_days,
    }
    if args.gpu_prices:
        opts["gpu_prices"] = str(args.gpu_prices.expanduser().resolve())
    _compare("compare", args, opts)


def _section(run: Path) -> str:
    """One `compare` run's summary, rebuilt from its files by its type's hook."""
    if not all((run / f).is_file() for f in ("compare.json", "compare.csv", "compare_skipped.csv")):
        raise SystemExit(f"{run} holds no compare output")
    settings = json.loads((run / "compare.json").read_text())
    args = argparse.Namespace(data=settings.pop("source"), **settings)
    try:
        kind = harness.of(args.data)
    except ValueError as e:
        raise SystemExit(f"{run}: {e}")
    skipped = list(pd.read_csv(run / "compare_skipped.csv").itertuples(index=False, name=None))
    summary = kind.summaries["compare"](pd.read_csv(run / "compare.csv"), skipped, args)
    summary = "\n".join("##" + ln if ln.startswith("#") else ln for ln in summary.splitlines())
    heading = f"## {kind.name.upper()}: {workloads.describe(args.data)}"
    return f"{heading}\n\nFrom `{run}`.\n\n{summary}\n"


def cmd_report(args):
    if len(args.runs) < 2:
        raise SystemExit("report needs two or more compare output directories")
    text = "# Benchmark report\n\n" + "\n".join(_section(run) for run in args.runs)
    args.out.write_text(text)
    print(f"{len(args.runs)} runs written to {args.out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m autoscaling_benchmark")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in harness.TYPES:
        harness.get(name).add_commands(sub)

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
        "--horizon-min",
        type=lambda v: [int(h) for h in v.split(",")],
        default=[15],
        help="How far ahead each forecast looks (forecast_blocks); comma-separated for gpu workloads",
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
    c.add_argument(
        "--gpu-prices",
        type=Path,
        help="JSON of on-demand $ an hour by cloud and instance type, in place of the bundled GPU prices",
    )
    for name in harness.TYPES:
        harness.get(name).add_arguments("compare", c)
    c.set_defaults(fn=cmd_compare)

    common(sub.add_parser("cost-curve", help="Thoras at uniform buffers vs the baselines")).set_defaults(
        fn=lambda a: _compare("cost-curve", a, {})
    )
    common(sub.add_parser("matched", help="Thoras and a flat cut at each baseline's size")).set_defaults(
        fn=lambda a: _compare("matched", a, {})
    )

    r = sub.add_parser("report", help="The summaries of compare runs, a section per run")
    r.add_argument("runs", nargs="+", type=Path, help="compare --out directories, two or more")
    r.add_argument("--out", required=True, type=Path, help="The Markdown file to write")
    r.set_defaults(fn=cmd_report)

    args = ap.parse_args(argv)
    if getattr(args, "data", None):
        args.data = str(Path(args.data).expanduser().resolve())
    args.fn(args)


if __name__ == "__main__":
    main()
