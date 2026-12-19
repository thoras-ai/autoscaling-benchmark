"""Unit tests: uv run --with pytest python -m pytest experiments/10_reliability_benchmark"""

import json
from functools import partial
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# the package name starts with a digit, so `from` can't import it
_pkg = "autoscaling_benchmark"
alibaba = import_module(f"{_pkg}.alibaba")
P = import_module(f"{_pkg}.policies")
tuning = import_module(f"{_pkg}.tuning")
_scale_to_mean = import_module(f"{_pkg}.comparisons")._scale_to_mean
_scoring = import_module(f"{_pkg}.scoring")
EC2, score = _scoring.EC2, _scoring.score

MIB = P.MIB
N = 3 * 1440


def _usage(cpu, mem):
    return np.full(N, cpu, float), np.full(N, mem, float)


# --- scoring ---------------------------------------------------------------


def test_score_counts_minutes_above_request_and_oom_episodes():
    cpu, mem = _usage(0.5, 500 * MIB)
    cpu[:60] = 2.0  # one hour above a 1-core request
    mem[100:110] = 2000 * MIB  # two separate episodes above a 1 GiB limit
    mem[200:205] = 2000 * MIB
    a = P.requests_as_set(N, 1.0, 1024 * MIB, np.ones(N))
    s = score(a, cpu, mem, cpu_limit_ratio=None, mem_limit_ratio=1.0)
    assert s.cpu_above_request_pct == pytest.approx(60 / N)
    assert s.cpu_throttled_pct == 0  # no CPU limit set
    assert s.oom_kills == 2 and s.oom_minutes == 15
    assert s.restarts == 2


def test_score_cost_is_requests_times_price_times_replicas():
    cpu, mem = _usage(0.1, 100 * MIB)
    a = P.requests_as_set(N, 2.0, 1024**3, np.full(N, 3.0))
    s = score(a, cpu, mem, None, None, EC2)
    assert s.cost_per_year == pytest.approx((2 * EC2.cpu + 1 * EC2.memory) * 3 * 8760)


def test_ec2_prices_recover_the_m5_xlarge_hourly_price():
    assert 4 * EC2.cpu + 16 * EC2.memory == pytest.approx(0.192)  # 4 vCPU, 16 GiB, us-east-1


# --- baselines -------------------------------------------------------------


def test_autopilot_raises_to_minimums_and_ratio():
    cpu, mem = P.autopilot_adjust(0.01, 10 * MIB)
    assert cpu == P.AUTOPILOT_MIN_CPU
    assert mem / 1024**3 >= cpu * P.AUTOPILOT_MIN_GIB_PER_CPU


def test_vpa_shrinks_an_oversized_pod_and_then_holds():
    cpu, mem = _usage(0.2, 400 * MIB)
    a = P.native_vpa(cpu, mem, 4.0, 8 * 1024 * MIB, np.ones(N))
    assert a.evictions, "an 20x oversized request should be evicted"
    assert a.cpu[-1] == pytest.approx(0.2 * 1.15, rel=0.1)  # P90 + 15% margin
    assert len(a.evictions) <= 3  # settles instead of churning on flat load


def test_vpa_bumps_memory_after_oom():
    cpu, mem = _usage(0.2, 400 * MIB)
    mem[2000:] = 900 * MIB  # grows past the recommendation
    a = P.native_vpa(cpu, mem, 0.25, 512 * MIB, np.ones(N))
    assert a.memory[-1] > 900 * MIB


def test_hpa_scales_up_with_demand_and_down_after_stabilization():
    cpu = np.full(N, 0.7)  # per pod at 2 replicas, request 1 core: at target
    cpu[1000:1100] = 1.4  # demand doubles
    a = P.hpa_cpu(cpu, 1.0, 512 * MIB, np.full(N, 2.0))
    assert a.replicas[999] == 2
    assert a.replicas[1050] == 4
    assert a.replicas[1100 + P.HPA_SCALE_DOWN_STABILIZATION_MIN + 2] == 2


# --- Thoras ----------------------------------------------------------------


def test_thoras_holds_each_forecast_until_the_next():
    idx = pd.date_range("2024-01-01", periods=60, freq="1min")
    pred = pd.DataFrame({"timestamp": idx[[15, 30]], "buffered": [0.5, 0.8]})
    a = P.thoras_from_predictions(idx, pred, pred.assign(buffered=[1.0, 2.0]), 4.0, 8.0, np.ones(60))
    assert (a.cpu[:15] == 4.0).all()  # requests as set before the first forecast
    assert (a.cpu[15:30] == 0.5).all() and (a.cpu[30:] == 0.8).all()
    assert a.resizes == [15, 30]


def test_scale_to_mean_matches_target_and_keeps_the_head():
    s = np.concatenate([np.full(10, 4.0), np.linspace(1, 2, 90)])
    out = _scale_to_mean(s, 10, 1.0)
    assert out.mean() == pytest.approx(1.0)
    assert (out[:10] == 4.0).all()


def test_tuning_picks_cheapest_candidate_that_meets_coverage():
    ts = pd.date_range("2024-01-01", periods=100, freq="15min")
    actual = np.ones(100)
    cands = [
        tuning.Candidate(
            "tight", pd.DataFrame({"timestamp": ts, "actual": actual, "buffered": actual * 0.9})
        ),
        tuning.Candidate(
            "enough", pd.DataFrame({"timestamp": ts, "actual": actual, "buffered": actual * 1.1})
        ),
        tuning.Candidate(
            "loose", pd.DataFrame({"timestamp": ts, "actual": actual, "buffered": actual * 2.0})
        ),
    ]
    chosen, _ = tuning.select(cands, ts[50])
    assert chosen.label == "enough"


# --- Alibaba loader --------------------------------------------------------


def test_alibaba_load_averages_pods_on_a_minute_grid(tmp_path):
    sel = {
        "slot_min": 1,
        "apps": {
            "app_1": [{"id": f"c_{i}", "cpu_request": 400, "cpu_limit": 400, "mem_size": 1.0} for i in (1, 2)]
        },
    }
    (tmp_path / "selection.json").write_text(json.dumps(sel))
    # c_1 at 10% then 50% of 4 cores; c_2 flat at 30%. Two readings in one minute keep the max.
    (tmp_path / "app_1.csv").write_text(
        "c_1,0,10,50\nc_1,30,20,50\nc_1,120,50,50\nc_2,0,30,40\nc_2,120,30,40\n"
    )
    assert alibaba.is_extract(str(tmp_path))
    df, ctx = alibaba.load(str(tmp_path), "app_1")
    assert ctx["cpu_request"] == 4.0 and ctx["replicas"] == 2
    assert df.cpu.iloc[0] == pytest.approx((0.8 + 1.2) / 2)  # max(10%,20%) of 4 = 0.8; 30% = 1.2
    assert df.cpu.iloc[1] == pytest.approx((0.8 + 1.2) / 2)  # empty minute carries forward
    assert df.cpu.iloc[2] == pytest.approx((2.0 + 1.2) / 2)


# --- scenarios -------------------------------------------------------------

_scen = import_module(f"{_pkg}.scenarios")
_wl = import_module(f"{_pkg}.workloads")
_cmp = import_module(f"{_pkg}.comparisons")


def _workload(days=8):
    idx = pd.date_range("2018-01-01", periods=days * 1440, freq="1min")
    rng = np.random.default_rng(1)
    usage = pd.DataFrame(
        {"cpu": 0.5 + 0.1 * rng.random(len(idx)), "memory": np.full(len(idx), 1e9)}, index=idx
    )
    return _wl.Workload("w", usage, 4.0, 2e9, 4.0, 2e9, 2.0)


def test_sized_puts_the_first_days_peak_at_70_percent_of_request():
    s = _scen.sized(_workload())
    assert np.nanmax(s.cpu[: 3 * 1440]) == pytest.approx(0.7 * 4.0)
    assert (s.memory == 1e9).all()  # memory untouched


def test_growth_starts_after_sizing_window_and_reaches_target():
    base, g = _scen.sized(_workload()), _scen.growth(_workload())
    assert np.allclose(g.cpu[: 3 * 1440], base.cpu[: 3 * 1440])
    assert g.cpu[-1] / base.cpu[-1] == pytest.approx(_scen.GROWTH_TO, rel=1e-3)


def test_spikes_recur_daily_at_the_same_minute():
    base, sp = _scen.sized(_workload()), _scen.spikes(_workload())
    ratio = sp.cpu / base.cpu
    at = _scen.SPIKE_AT_H * 60 + 15
    assert all(ratio[d * 1440 + at] == pytest.approx(_scen.SPIKE_X) for d in range(8))
    assert ratio[_scen.SPIKE_AT_H * 60 - 10] == 1.0


def test_seasonal_only_lifts_the_busy_hours():
    base, se = _scen.sized(_workload()), _scen.seasonal(_workload())
    ratio = se.cpu / base.cpu
    mid = (_scen.SEASON_START_H + _scen.SEASON_HOURS / 2) * 60
    assert ratio[int(mid)] == pytest.approx(_scen.SEASON_PEAK)
    assert ratio[2 * 60] == 1.0


# --- stored forecasts ------------------------------------------------------


def fake_forecaster(series, metric, mode, schedule, horizon_min, every_min):
    ts = series.index[::every_min]
    pred = series.target.loc[ts].to_numpy()
    return pd.DataFrame({"timestamp": ts, "prediction": pred, "buffered": pred * 1.1, "actual": pred})


def test_forecasts_round_trip_and_refuse_other_usage(tmp_path):
    forecasts = import_module(f"{_pkg}.forecasts")
    w = _wl.Workload(
        name="svc/a",
        usage=pd.DataFrame(
            {"cpu": np.linspace(0.1, 0.5, 600), "memory": np.full(600, 1e8)},
            index=pd.date_range("2019-05-01", periods=600, freq="1min"),
        ),
        cpu_request=1.0,
        memory_request=2e8,
        cpu_limit=None,
        memory_limit=None,
        replicas=2,
    )
    made = forecasts.compute(w, tmp_path, "balanced", f"{__name__}:fake_forecaster", "quick")
    back = forecasts.cached(tmp_path, w.name, "balanced")
    for m in forecasts.METRICS:
        pd.testing.assert_frame_equal(back[m].predictions, made[m].predictions, check_dtype=False)
    assert forecasts.complete(back)
    other = _wl.Workload(**{**w.__dict__, "usage": w.usage * 2})
    with pytest.raises(ValueError, match="differ"):
        forecasts.check(tmp_path, other, "balanced")


def test_eks_resource_optimization_sizes_to_p95_after_warmup_within_bounds():
    cpu, mem = _usage(0.2, 400 * MIB)
    a = P.eks_resource_optimization(cpu, mem, 1.0, 1024 * MIB, 1.0, 1024 * MIB, np.ones(N))
    assert a.cpu[P.EKS_RO_WARMUP_MIN - 1] == 1.0  # template until ~12h of history
    assert a.cpu[-1] == pytest.approx(0.5)  # 1.15 x 0.2 = 0.23, held at the floor: half the request
    assert a.memory[-1] == pytest.approx(1.43 * 400 * MIB)
    assert not a.evictions  # resized in place


def test_eks_resource_optimization_raises_memory_after_oom():
    cpu, mem = _usage(0.2, 400 * MIB)
    mem[3000:] = 800 * MIB  # above the applied 572 MiB limit
    a = P.eks_resource_optimization(cpu, mem, 1.0, 1024 * MIB, 1.0, 1024 * MIB, np.ones(N))
    assert a.memory[3001] >= 1.43 * 800 * MIB - 1
    s = score(a, cpu, mem, cpu_limit_ratio=1.0, mem_limit_ratio=1.0)
    assert s.oom_kills == 1  # the kill lands before the raise


def test_vpa_updates_a_long_lived_pod_whose_target_moved():
    cpu, mem = _usage(0.2, 400 * MIB)
    cpu[N // 2 :: 5] = 0.4  # a busy minute in five: moves the P90 target, not the P50 lower bound
    a = P.native_vpa(cpu, mem, 0.25, 512 * MIB, np.ones(N))
    late = [t for t in a.evictions if t > N // 2]
    assert late and a.cpu[-1] > 0.3


def test_thoras_oom_remediation_raises_memory_and_holds_it():
    idx = pd.date_range("2024-01-01", periods=600, freq="1min")
    pred = pd.DataFrame({"timestamp": idx[[0]], "buffered": [1.0]})
    mem_pred = pd.DataFrame({"timestamp": idx[[0, 300]], "buffered": [100.0, 90.0]})
    a = P.thoras_from_predictions(idx, pred, mem_pred, 1.0, 100.0, np.ones(600))
    usage = np.full(600, 95.0)
    usage[100] = 105.0  # one kill at minute 100
    a = P.thoras_oom_remediation(a, usage, 1.0)
    assert a.memory[100] == 100.0 and a.memory[101] == pytest.approx(120.0)
    assert a.memory[300] == pytest.approx(120.0)  # overrides the lower forecast inside the window
    assert a.memory[101 + P.THORAS_OOM_WINDOW_MIN] == 90.0  # back to forecasts after 4h


def test_replay_tuning_picks_cheapest_candidate_meeting_targets():
    idx = pd.date_range("2024-01-01", periods=4 * 1440, freq="1min")
    usage = pd.Series(1.0, index=idx)
    usage.iloc[::100] = 1.5  # 1% of minutes spike
    ts = idx[::15]

    def cand(label, level):
        return tuning.Candidate(label, pd.DataFrame({"timestamp": ts, "buffered": level, "actual": 1.0}))

    cands = [cand("low", 1.2), cand("mid", 1.6), cand("high", 3.0)]
    chosen = tuning.select_replay(cands, usage, idx[3 * 1440])
    assert chosen.label == "mid"  # low misses 1% of minutes, above the 0.1% target
    cheap = tuning.select_replay(cands, usage, idx[3 * 1440], max_above=tuning.PROFILES["savings"])
    assert cheap.label == "low"  # 1% of minutes is within the savings profile's 2%
    after = tuning.tuned_predictions(None, chosen, idx[3 * 1440])
    assert pd.DatetimeIndex(after.timestamp).min() >= idx[3 * 1440]  # observation mode before the cutoff


def test_scale_down_threshold_skips_small_decreases_and_memory_drops_restart():
    idx = pd.date_range("2024-01-01", periods=60, freq="1min")
    ts = idx[[0, 15, 30, 45]]
    cpu = pd.DataFrame({"timestamp": ts, "buffered": [1.0, 1.0, 1.0, 1.0]})
    mem = pd.DataFrame({"timestamp": ts, "buffered": [100.0, 95.0, 70.0, 80.0]})
    a = P.thoras_from_predictions(idx, cpu, mem, 1.0, 100.0, np.ones(60), memory_scale_down=0.1)
    assert a.memory[15] == 100.0  # 5% lower: under the 10% threshold, not applied
    assert a.memory[30] == 70.0 and a.memory[45] == 80.0  # 30% lower applies; increases always apply
    a = P.thoras_memory_restarts(a, memory_limit_set=True)
    assert a.evictions == [30]  # one decrease, one restart
    assert (
        P.thoras_memory_restarts(
            P.thoras_from_predictions(idx, cpu, mem, 1.0, 100.0, np.ones(60)), memory_limit_set=False
        ).evictions
        == []
    )


def test_kept_memory_limit_turns_a_low_request_into_no_kill():
    idx = pd.date_range("2024-01-01", periods=60, freq="1min")
    pred = pd.DataFrame({"timestamp": idx[[0]], "buffered": [50.0]})
    a = P.thoras_from_predictions(idx, pred, pred, 1.0, 100.0, np.ones(60))
    usage = np.full(60, 80.0)  # above the 50 request, under the deployment's 100 limit
    assert score(a, usage, usage, None, 1.0).oom_kills == 1  # limit lowered with the request
    a.memory_limit = np.full(60, 100.0)
    s = score(a, usage, usage, None, 1.0)
    assert s.oom_kills == 0 and s.mem_above_request_pct == 1.0


def test_scale_up_threshold_skips_small_increases():
    idx = pd.date_range("2024-01-01", periods=45, freq="1min")
    mem = pd.DataFrame({"timestamp": idx[[0, 15, 30]], "buffered": [100.0, 105.0, 120.0]})
    a = P.thoras_from_predictions(idx, mem, mem, 1.0, 100.0, np.ones(45), memory_scale_up=0.1)
    assert a.memory[15] == 100.0 and a.memory[30] == 120.0


def test_slice_keeps_a_kept_memory_limit():
    _c = import_module(f"{_pkg}.comparisons")
    a = P.requests_as_set(10, 1.0, 50.0, np.ones(10))
    a.memory_limit = np.full(10, 100.0)
    assert (_c._slice(a, 4).memory_limit == 100.0).all()


def test_dataset_files_load_and_unpack_like_the_originals(tmp_path):
    forecasts = import_module(f"{_pkg}.forecasts")
    usage = pd.DataFrame(
        {"cpu": np.linspace(0.1, 0.5, 600), "memory": np.full(600, 1e8)},
        index=pd.date_range("2019-05-01", periods=600, freq="1min"),
    )
    w = _wl.Workload("svc", usage, 1.0, 2e8, 2.0, None, 3, resolution_min=5)
    (tmp_path / "workloads").mkdir()
    (tmp_path / "usage").mkdir()
    pd.DataFrame(
        [
            {
                "trace": "t",
                "workload": "svc",
                "cpu_request": 1.0,
                "memory_request": 2e8,
                "cpu_limit": 2.0,
                "memory_limit": None,
                "replicas": 3.0,
                "resolution_min": 5,
            }
        ]
    ).to_parquet(tmp_path / "workloads" / "t.parquet")
    u = usage.rename_axis("timestamp").reset_index().assign(trace="t", workload="svc")
    u.to_parquet(tmp_path / "usage" / "t.parquet")
    src = str(tmp_path / "usage" / "t.parquet")
    back = _wl.load(src, "svc")
    assert _wl.names(src) == ["svc"]
    assert forecasts.fingerprint(back) == forecasts.fingerprint(w)
    assert (back.cpu_limit, back.memory_limit, back.replicas, back.resolution_min) == (2.0, None, 3.0, 5)

    made = forecasts.compute(w, tmp_path / "a", "balanced", f"{__name__}:fake_forecaster", "quick")
    flat = pd.concat(
        [made[m].predictions.assign(metric=m) for m in forecasts.METRICS], ignore_index=True
    ).assign(
        workload="svc",
        mode="balanced",
        usage_fingerprint=forecasts.fingerprint(w),
        schedule="quick",
        horizon_min=15,
        every_min=15,
    )
    flat.to_parquet(tmp_path / "scenario.parquet")
    assert forecasts.unpack(tmp_path / "scenario.parquet", tmp_path / "b") == 1
    forecasts.check(tmp_path / "b", w, "balanced", schedule="quick", horizon_min=15, every_min=15)
    got = forecasts.cached(tmp_path / "b", "svc", "balanced")
    for m in forecasts.METRICS:
        pd.testing.assert_frame_equal(got[m].predictions, made[m].predictions, check_dtype=False)


def test_fill_actual_takes_the_peak_until_the_next_forecast():
    forecasts = import_module(f"{_pkg}.forecasts")
    idx = pd.date_range("2019-05-01", periods=40, freq="1min")
    series = pd.DataFrame({"target": np.arange(40.0)[::-1]}, index=idx)
    pred = pd.DataFrame({"timestamp": idx[[0, 15, 30]], "prediction": 1.0, "buffered": 1.1})
    got = forecasts.fill_actual(pred, series, horizon_min=15)
    assert got.actual.tolist() == [39.0, 24.0, 9.0]


def test_fingerprint_ignores_last_bit_noise_but_not_a_scenario():
    forecasts = import_module(f"{_pkg}.forecasts")
    usage = pd.DataFrame(
        {"cpu": np.linspace(0.1, 0.5, 600), "memory": np.full(600, 1e8)},
        index=pd.date_range("2019-05-01", periods=600, freq="1min"),
    )
    w = _wl.Workload("svc", usage, 1.0, 2e8, None, None, 1)
    noisy = _wl.Workload("svc", usage * (1 + 1e-15), 1.0, 2e8, None, None, 1)
    grown = _wl.Workload("svc", usage.assign(cpu=usage.cpu * 1.001), 1.0, 2e8, None, None, 1)
    assert forecasts.same_usage(forecasts.fingerprint(w), forecasts.fingerprint(noisy))
    assert not forecasts.same_usage(forecasts.fingerprint(w), forecasts.fingerprint(grown))


def test_fingerprint_sees_order_and_matches_missing_metrics():
    forecasts = import_module(f"{_pkg}.forecasts")
    idx = pd.date_range("2019-05-01", periods=3, freq="1min")

    def fp(cpu, mem):
        return forecasts.fingerprint(
            _wl.Workload("s", pd.DataFrame({"cpu": cpu, "memory": mem}, index=idx), 1, 1, None, None, 1)
        )

    nan = [np.nan] * 3
    assert not forecasts.same_usage(fp([1.0, 2.0, 4.0], nan), fp([4.0, 2.0, 1.0], nan))
    assert forecasts.same_usage(fp([1.0, 2.0, 4.0], nan), fp([1.0, 2.0, 4.0], nan))


def _versioned_workload(n=120):
    usage = pd.DataFrame(
        {"cpu": np.linspace(0.1, 0.5, n), "memory": np.full(n, 1e8)},
        index=pd.date_range("2026-01-01", periods=n, freq="1min"),
    )
    return _wl.Workload("svc", usage, 1.0, 2e8, None, None, 1)


def test_forecasts_record_the_forecaster_version(tmp_path, monkeypatch):
    import sys

    forecasts = import_module(f"{_pkg}.forecasts")
    w, spec = _versioned_workload(), f"{__name__}:fake_forecaster"
    monkeypatch.setattr(sys.modules[__name__], "VERSION", "5.18.0+fast", raising=False)
    forecasts.compute(w, tmp_path, "balanced", spec, "quick")
    assert forecasts.settings(tmp_path, "svc", "balanced")["forecaster_version"] == "5.18.0+fast"
    with pytest.raises(ValueError, match="forecaster_version"):
        forecasts.compute(w, tmp_path, "balanced", spec, "quick", version="5.19.0")
    monkeypatch.delattr(sys.modules[__name__], "VERSION")
    with pytest.raises(ValueError, match="forecaster_version"):  # nor by a run with no version
        forecasts.compute(w, tmp_path, "balanced", spec, "quick")


def test_forecasts_stored_without_a_version_count_as_none(tmp_path, monkeypatch):
    import sys

    forecasts = import_module(f"{_pkg}.forecasts")
    w, spec = _versioned_workload(), f"{__name__}:fake_forecaster"
    first = forecasts.compute(w, tmp_path, "balanced", spec, "quick")
    meta = forecasts.cache_path(tmp_path, "svc", "balanced").with_suffix(".json")
    meta.write_text(
        json.dumps({k: v for k, v in json.loads(meta.read_text()).items() if k != "forecaster_version"})
    )
    again = forecasts.compute(w, tmp_path, "balanced", spec, "quick")
    pd.testing.assert_frame_equal(again["cpu"].predictions, first["cpu"].predictions, check_dtype=False)
    monkeypatch.setattr(sys.modules[__name__], "VERSION", "5.18.0", raising=False)
    with pytest.raises(ValueError, match="forecaster_version"):
        forecasts.compute(w, tmp_path, "balanced", spec, "quick")


def test_forecaster_versions_are_strings_and_blank_is_none():
    forecasts = import_module(f"{_pkg}.forecasts")
    spec = f"{__name__}:fake_forecaster"
    assert forecasts.forecaster_version(spec, 518) == "518"
    assert forecasts.forecaster_version(spec, "") is None


def test_forecast_refuses_an_out_from_another_version_before_forecasting(tmp_path):
    import argparse

    forecasts = import_module(f"{_pkg}.forecasts")
    main = import_module(f"{_pkg}.__main__")
    spec = f"{__name__}:fake_forecaster"
    forecasts.compute(_versioned_workload(), tmp_path, "balanced", spec, "quick", version="1")
    args = argparse.Namespace(forecaster=spec, version="2", out=str(tmp_path))
    with pytest.raises(SystemExit, match="version 1, not 2"):
        main.cmd_forecast(args)


def test_compare_refuses_an_out_with_two_versions_before_scoring(tmp_path):
    import argparse

    forecasts = import_module(f"{_pkg}.forecasts")
    main = import_module(f"{_pkg}.__main__")
    spec = f"{__name__}:fake_forecaster"
    w = _versioned_workload()
    forecasts.compute(w, tmp_path, "balanced", spec, "quick", version="1")
    other = _wl.Workload(**{**w.__dict__, "name": "svc2"})
    forecasts.compute(other, tmp_path, "balanced", spec, "quick")
    args = argparse.Namespace(baselines_only=False, out=str(tmp_path))
    with pytest.raises(SystemExit, match="different forecaster versions"):
        main.cmd_compare(args)
    assert not (tmp_path / "compare.csv").exists()


def test_compare_refuses_modes_from_different_versions(tmp_path):
    forecasts = import_module(f"{_pkg}.forecasts")
    w, spec = _versioned_workload(2 * 1440), f"{__name__}:fake_forecaster"
    forecasts.compute(w, tmp_path, "balanced", spec, "quick", version="1")
    forecasts.compute(w, tmp_path, "assurance_optimized", spec, "quick", version="2")
    with pytest.raises(ValueError, match="different forecaster versions"):
        import_module(f"{_pkg}.comparisons").compare(w, tmp_path)


def test_forecasts_without_a_sidecar_count_as_no_version(tmp_path):
    forecasts = import_module(f"{_pkg}.forecasts")
    spec = f"{__name__}:fake_forecaster"
    w = _versioned_workload()
    forecasts.compute(w, tmp_path, "balanced", spec, "quick")
    forecasts.cache_path(tmp_path, "svc", "balanced").with_suffix(".json").unlink()
    other = _wl.Workload(**{**w.__dict__, "name": "svc2"})
    forecasts.compute(other, tmp_path, "balanced", spec, "quick", version="1")
    assert forecasts.stored_versions(tmp_path) == {None, "1"}
    with pytest.raises(ValueError, match="no forecaster_version"):
        forecasts.compute(w, tmp_path, "balanced", spec, "quick", version="1")
    forecasts.compute(w, tmp_path, "balanced", spec, "quick")  # reused without a version


def test_an_interrupted_unpack_leaves_no_forecast_to_reuse(tmp_path, monkeypatch):
    forecasts = import_module(f"{_pkg}.forecasts")
    w, spec = _versioned_workload(), f"{__name__}:fake_forecaster"
    forecasts.compute(w, tmp_path, "balanced", spec, "quick", version="1")
    df = pd.read_parquet(forecasts.cache_path(tmp_path, "svc", "balanced")).assign(
        workload="svc", mode="balanced", usage_fingerprint=forecasts.fingerprint(w), forecaster_version="2"
    )
    df.to_parquet(tmp_path / "set.parquet")

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(KeyboardInterrupt):
        forecasts.unpack(tmp_path / "set.parquet", tmp_path)
    assert forecasts.cached(tmp_path, "svc", "balanced") is None  # recomputed, never reused as version 2


# --- savings-preview exports --------------------------------------------------

_sp = import_module(f"{_pkg}.savings_preview")
T0 = 1_789_516_800  # unix seconds


def _attr(k, v):
    if isinstance(v, list):
        return {"key": k, "value": {"arrayValue": {"values": [{"stringValue": x} for x in v]}}}
    if isinstance(v, int):
        return {"key": k, "value": {"intValue": str(v)}}
    return {"key": k, "value": {"stringValue": v}}


def _metric(name, values, step, start=0, kind="sum"):
    pts = [
        {"timeUnixNano": str((T0 + (start + i) * step) * 10**9), "asDouble": float(v)}
        for i, v in enumerate(values)
        if v is not None
    ]
    return {"name": name, kind: {"dataPoints": pts}}


def _export(path, containers, replicas=2, step=60, version="1.0.0", extra=None):
    """One deployment `api` with the given containers: name -> (metrics, held)."""
    base = {"k8s.cluster.name": "c", "thoras.source": "prometheus", "thoras.step_seconds": step}
    base |= {"k8s.namespace.name": "ns", "k8s.deployment.name": "api"} | (extra or {})
    scope = {"name": "thoras.savings_preview", "version": version}
    n = max(
        len(m["gauge" if "gauge" in m else "sum"]["dataPoints"]) for ms, _ in containers.values() for m in ms
    )
    res = [
        {
            "resource": {"attributes": [_attr(k, v) for k, v in base.items()]},
            "scopeMetrics": [
                {"scope": scope, "metrics": [_metric("k8s.deployment.pod.desired", [replicas] * n, step)]}
            ],
        }
    ]
    for name, (metrics, held) in containers.items():
        attrs = base | {"k8s.container.name": name} | ({"thoras.held_metrics": held} if held else {})
        res.append(
            {
                "resource": {"attributes": [_attr(k, v) for k, v in attrs.items()]},
                "scopeMetrics": [{"scope": scope, "metrics": metrics}],
            }
        )
    path.write_text(json.dumps({"resourceMetrics": res}))
    return path


def _container(cpu, mem, cpu_req, mem_req, step=60, cpu_lim=None):
    ms = [
        _metric("container.cpu.usage", cpu, step, kind="gauge"),
        _metric("container.memory.working_set", mem, step),
        _metric("k8s.container.cpu.request.desired", cpu_req, step),
        _metric("k8s.container.memory.request.desired", mem_req, step),
    ]
    if cpu_lim is not None:
        ms.append(_metric("k8s.container.cpu.limit.desired", cpu_lim, step))
    return ms


@pytest.fixture
def short_runs(monkeypatch):
    """Lets the hand-built exports below, minutes long, past the one-day minimum."""
    for fn in ("read", "extract"):
        monkeypatch.setattr(_sp, fn, partial(getattr(_sp, fn), min_days=0))


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_export_loads_as_a_dataset(tmp_path):
    n = 120
    cpu = [0.2 if i != 50 else None for i in range(n)]  # one-minute gap
    f = _export(
        tmp_path / "x.otlp.json",
        {"app": (_container(cpu, [1e8] * n, [0.5] * n, [2e8] * n, cpu_lim=[1.0] * n), None)},
        replicas=3,
    )
    count, skipped = _sp.extract(f, tmp_path / "out", "sp")
    assert (count, skipped) == (1, [])
    src = str(tmp_path / "out" / "usage" / "sp.parquet")
    name = "c/ns/deployment/api/app"
    assert _wl.names(src) == [name]
    w = _wl.load(src, name)
    assert (w.cpu_request, w.memory_request, w.cpu_limit, w.memory_limit) == (0.5, 2e8, 1.0, None)
    assert (w.replicas, w.resolution_min, w.n) == (3.0, 1, n)
    assert np.isnan(w.cpu[50]) and w.cpu[51] == 0.2  # a gap is a minute the container did not run
    table = pd.read_parquet(tmp_path / "out" / "workloads" / "sp.parquet")
    assert table.gap_pct.iloc[0] == pytest.approx(1 / n)


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_held_requests_hold_until_the_next_point(tmp_path):
    n = 100
    held_req = [1.0] + [None] * 29 + [0.25] + [None] * 68 + [0.25]  # changes at minute 30
    f = _export(
        tmp_path / "x.otlp.json",
        {
            "app": (
                _container([0.1] * n, [1e8] * n, held_req, [2e8] + [None] * 98 + [2e8]),
                [
                    "k8s.container.cpu.request.desired",
                    "k8s.container.memory.request.desired",
                ],
            )
        },
    )
    rows, _ = _sp.read(f)
    assert rows[0]["cpu_request"] == 0.25  # held longest: 30 minutes at 1.0, 70 at 0.25
    assert rows[0]["memory_request"] == 2e8


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_polls_average_to_one_minute(tmp_path):
    cpu = [
        0.1 * (m + 1) + d for m in range(10) for d in (-0.02, 0.02, -0.02, 0.02)
    ]  # 15 s readings; minute m averages 0.1 (m + 1)
    f = _export(
        tmp_path / "x.otlp.json",
        {"app": (_container(cpu, [1e8] * 40, [0.5] * 40, [2e8] * 40, step=15), None)},
        step=15,
    )
    rows, skipped = _sp.read(f)
    assert skipped == []
    u = rows[0]["usage"]
    assert len(u) == 10 and np.allclose(u.cpu, [0.1 * (m + 1) for m in range(10)])
    assert rows[0]["resolution_min"] == 1


def test_savings_preview_refuses_compact_files_and_other_versions(tmp_path):
    c = {"app": (_container([0.1] * 4, [1e8] * 4, [0.5] * 4, [2e8] * 4, step=900), None)}
    compact = _export(tmp_path / "c.json", c, step=900, extra={"thoras.source_step_seconds": 60})
    with pytest.raises(ValueError, match="compact"):
        _sp.read(compact)
    with pytest.raises(ValueError, match="contract version"):
        _sp.read(_export(tmp_path / "v.json", c, version="2.0.0"))


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_skips_containers_without_usage(tmp_path):
    ms = _container([0.1] * 4, [1e8] * 4, [0.5] * 4, [2e8] * 4)[1:]  # no CPU usage
    f = _export(
        tmp_path / "x.json",
        {"init": (ms, None), "app": (_container([0.1] * 4, [1e8] * 4, [0.5] * 4, [2e8] * 4), None)},
    )
    rows, skipped = _sp.read(f)
    assert [r["workload"] for r in rows] == ["c/ns/deployment/api/app"]
    assert skipped == [("c/ns/deployment/api/init", "missing container.cpu.usage")]


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_takes_step_peaks_and_reports_what_it_skips(tmp_path):
    ms = _container([0.1] * 4, [1e8] * 4, [0.5] * 4, [2e8] * 4, step=300)
    ms.append(_metric("thoras.container.cpu.usage.max", [0.4] * 4, 300, kind="gauge"))
    f = _export(tmp_path / "x.json", {"app": (ms, None)}, step=300)
    rows, _ = _sp.read(f)
    u = rows[0]["usage"]
    assert len(u) == 20 and (u.cpu == 0.4).all() and (u.memory == 1e8).all()
    assert rows[0]["resolution_min"] == 5

    data = json.loads(f.read_text())
    data["resourceMetrics"] = data["resourceMetrics"][1:]  # no workload resource: no replica count
    data["resourceMetrics"].append(
        {
            "resource": {
                "attributes": [_attr("k8s.cluster.name", "d"), _attr("thoras.cluster.error", "expired")]
            },
            "scopeMetrics": [
                {"scope": {"name": "thoras.savings_preview", "version": "1.4.0"}, "metrics": []}
            ],
        }
    )
    f.write_text(json.dumps(data))
    rows, skipped = _sp.read(f)
    assert rows == []
    assert skipped == [
        ("d", "cluster not read: expired"),
        ("c/ns/deployment/api/app", "no replica count (k8s.deployment.pod.desired)"),
    ]


def test_savings_preview_skips_short_and_mostly_stopped_containers(tmp_path, monkeypatch):
    c = _container([0.1] * 4, [1e8] * 4, [0.5] * 4, [2e8] * 4)
    _, skipped = _sp.read(_export(tmp_path / "a.json", {"app": (c, None)}))
    assert skipped == [("c/ns/deployment/api/app", "under 1d of usage")]
    monkeypatch.setattr(_sp, "read", partial(_sp.read, min_days=0))
    cpu = [None if i % 10 == 5 else 0.1 for i in range(100)]  # stopped one minute in ten
    c = _container(cpu, [1e8] * 100, [0.5] * 100, [2e8] * 100)
    _, skipped = _sp.read(_export(tmp_path / "b.json", {"app": (c, None)}))
    assert skipped == [("c/ns/deployment/api/app", "not running for 10% of its window")]
    c = _container([0.1] * 4, [1e8] * 4, [0.5] * 4, [2e8] * 4)
    _, skipped = _sp.read(_export(tmp_path / "z.json", {"app": (c, None)}, replicas=0))
    assert skipped == [("c/ns/deployment/api/app", "zero replicas")]


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_takes_requests_held_longest_and_drops_brief_limits(tmp_path):
    n = 100
    req = [1.0] * 40 + [0.25] * 60  # median 0.625, a value never set
    lim = [None] * 95 + [4.0] * 5  # set for the last 5 minutes only
    c = _container([0.1] * n, [1e8] * n, req, [2e8] * n, cpu_lim=lim)
    rows, _ = _sp.read(_export(tmp_path / "x.json", {"app": (c, None)}))
    assert rows[0]["cpu_request"] == 0.25 and rows[0]["cpu_limit"] is None
    c = _container([0.1] * n, [1e8] * n, [0.25] * 50 + [1.0] * 50, [2e8] * n)
    rows, _ = _sp.read(_export(tmp_path / "t.json", {"app": (c, None)}))
    assert rows[0]["cpu_request"] == 1.0  # a tie goes to the later value


def test_savings_preview_with_nothing_readable_writes_nothing(tmp_path, capsys):
    import argparse

    main = import_module(f"{_pkg}.__main__")
    c = _container([0.1] * 4, [1e8] * 4, [0.5] * 4, [2e8] * 4)
    f = _export(tmp_path / "x.json", {"app": (c, None)})
    args = argparse.Namespace(file=f, out=tmp_path / "out", name="sp", min_days=1.0)
    with pytest.raises(SystemExit, match="no container could be read"):
        main.cmd_extract_savings_preview(args)
    assert "c/ns/deployment/api/app: skipped (under 1d of usage)" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_requests_as_recorded_replays_what_the_cluster_ran():
    n = 6
    rec = pd.DataFrame(
        {
            "cpu_request": [1.0, 1.0, 0.5, np.nan, 0.5, 0.5],
            "memory_request": [2e8] * n,
            "cpu_limit": [np.nan, np.nan, 0.6, 0.6, 0.6, 0.6],
            "memory_limit": [np.nan] * n,
            "replicas": [3.0] * n,
            "oom_kills": [0.0] * n,
        }
    )
    a = P.requests_as_recorded(rec, 0.8, 2e8, np.full(n, 1.0))
    assert list(a.cpu) == [1.0, 1.0, 0.5, 0.5, 0.5, 0.5]  # a gap keeps the last recorded request
    assert list(a.replicas) == [1.0] * n  # the replica count every policy runs at
    assert a.resizes == [2]
    assert a.memory_limit is None
    cpu = np.array([0.7, 0.7, 0.7, 0.5, 0.7, 0.7])
    s = score(a, cpu, np.full(n, 1e8), None, None)
    assert s.cpu_throttled_pct == pytest.approx(3 / n)  # above 0.6 once the limit is set


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_keeps_the_recorded_series(tmp_path):
    n = 100
    held_req = [1.0] + [None] * 29 + [0.25] + [None] * 68 + [0.25]
    ms = _container([0.1] * n, [1e8] * n, held_req, [2e8] * n, cpu_lim=[0.3] * n)
    ms.append(_metric("thoras.container.oom_kills", [None] * 40 + [1] + [None] * 59, 60))
    f = _export(tmp_path / "x.json", {"app": (ms, ["k8s.container.cpu.request.desired"])}, replicas=4)
    _sp.extract(f, tmp_path / "out", "sp")
    w = _wl.load(str(tmp_path / "out" / "usage" / "sp.parquet"), "c/ns/deployment/api/app")
    r = w.recorded
    assert list(r.columns) == [
        "cpu_request",
        "memory_request",
        "cpu_limit",
        "memory_limit",
        "replicas",
        "oom_kills",
    ]
    assert r.cpu_request.iloc[29] == 1.0 and r.cpu_request.iloc[30] == 0.25
    assert r.memory_limit.isna().all() and (r.replicas == 4).all()
    assert r.oom_kills.sum() == 1 and r.oom_kills.iloc[39] == 1  # the kill in the step ending at minute 40
    rows = _cmp.compare(w, tmp_path, baselines_only=True)
    got = {x["policy"]: x for x in rows if x["cloud"] == "aws"}
    assert got["requests_as_recorded"]["resizes"] == 1
    assert got["requests_as_set"]["recorded_oom_kills"] == 1


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_without_kill_counts_reports_them_unrecorded(tmp_path):
    n = 100
    ms = {
        "app": (_container([0.1] * n, [1e8] * n, [0.5] * n, [2e8] * n, cpu_lim=[0.3] * n), None),
        "sidecar": (_container([0.1] * n, [1e8] * n, [0.5] * n, [2e8] * n), None),
    }
    _sp.extract(_export(tmp_path / "x.json", ms), tmp_path / "out", "sp")
    data = str(tmp_path / "out" / "usage" / "sp.parquet")
    w = _wl.load(data, "c/ns/deployment/api/app")
    assert w.recorded.oom_kills.isna().all()
    rows = pd.DataFrame(_cmp.compare(w, tmp_path, baselines_only=True))
    replay = rows[(rows.policy == "requests_as_recorded") & (rows.cloud == "aws")].iloc[0]
    assert pd.isna(replay.oom_kills) and pd.isna(replay.restarts) and pd.isna(replay.recorded_oom_kills)
    card = _scoring.to_markdown(_scoring.summarize(rows[rows.cloud == "aws"], ["policy"]), "t")
    assert "| requests_as_recorded | not recorded | not recorded/1 | not recorded |" in card
    assert "| requests_as_set | 0 | 0/1 | 0.00 |" in card

    ms["app"][0].append(_metric("thoras.container.oom_kills", [None] * n, 60))  # counted, none seen
    _sp.extract(_export(tmp_path / "y.json", ms), tmp_path / "out2", "sp")
    side = _wl.load(str(tmp_path / "out2" / "usage" / "sp.parquet"), "c/ns/deployment/api/sidecar")
    assert (side.recorded.oom_kills == 0).all()


def test_recorded_context_counts_minutes_at_the_cpu_limit():
    n = 10
    usage = pd.DataFrame(
        {"cpu": [0.29] * 3 + [0.1] * 7, "memory": [1e8] * n},
        index=pd.date_range("2026-01-01", periods=n, freq="1min"),
    )
    rec = pd.DataFrame(
        {"cpu_limit": [0.3] * 5 + [np.nan] * 5, "oom_kills": [0.0] * 9 + [2.0]}, index=usage.index
    )
    w = _wl.Workload("svc", usage, 0.2, 2e8, 0.3, None, 1, recorded=rec)
    assert _cmp.recorded_context(w) == {"recorded_oom_kills": 2.0, "cpu_capped_pct": 0.3}
    assert _cmp.recorded_context(w, start=5) == {"recorded_oom_kills": 2.0, "cpu_capped_pct": 0.0}
    rec.loc[rec.index[1], "cpu_limit"] = np.nan  # a gap in the record holds the limit, as the replay does
    assert _cmp.recorded_context(w)["cpu_capped_pct"] == 0.3


def test_a_scenario_drops_what_the_cluster_ran():
    n = 5 * 1440
    usage = pd.DataFrame(
        {"cpu": np.full(n, 0.1), "memory": np.full(n, 1e8)},
        index=pd.date_range("2026-01-01", periods=n, freq="1min"),
    )
    rec = pd.DataFrame({"cpu_request": [0.2] * n}, index=usage.index)
    w = _wl.Workload("svc", usage, 0.2, 2e8, None, None, 1, recorded=rec)
    assert import_module(f"{_pkg}.scenarios").apply("spikes", w).recorded is None


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_polled_oom_kills_land_in_their_minute(tmp_path):
    ms = _container([0.1] * 20, [1e8] * 20, [0.5] * 20, [2e8] * 20, step=30)
    ms.append(_metric("thoras.container.oom_kills", [None] * 11 + [1] + [None] * 8, 30))  # 10:05:30
    f = _export(tmp_path / "x.json", {"app": (ms, None)}, step=30)
    rows, _ = _sp.read(f)
    kills = rows[0]["usage"]["recorded_oom_kills"]
    assert kills.sum() == 1 and kills.iloc[5] == 1  # the step 10:05:00-10:05:30


def test_requests_as_recorded_starts_at_the_first_request_and_holds_limits():
    rec = pd.DataFrame(
        {
            "cpu_request": [np.nan, 1.0, 1.0, 1.0],
            "memory_request": [2e8] * 4,
            "cpu_limit": [np.nan] * 4,
            "memory_limit": [3e8, np.nan, np.nan, 3e8],
        }
    )
    a = P.requests_as_recorded(rec, 0.8, 2e8, np.ones(4))
    assert list(a.cpu) == [1.0] * 4 and a.resizes == []
    assert list(a.memory_limit) == [3e8] * 4 and a.cpu_limit is None


def test_requests_as_recorded_takes_kills_and_throttling_from_the_recording():
    n = 1440
    usage = pd.DataFrame(
        {"cpu": np.full(n, 0.3), "memory": np.full(n, 2e8)},
        index=pd.date_range("2026-01-01", periods=n, freq="1min"),
    )
    rec = pd.DataFrame(
        {
            "cpu_request": [0.2] * n,
            "memory_request": [2e8] * n,
            "cpu_limit": [0.3] * n,
            "memory_limit": [2e8] * n,
            "oom_kills": [0.0] * (n - 1) + [3.0],
        },
        index=usage.index,
    )
    w = _wl.Workload("svc", usage, 0.2, 2e8, 0.3, 2e8, 1, recorded=rec)
    got = {x["policy"]: x for x in _cmp.compare(w, None, baselines_only=True) if x["cloud"] == "aws"}
    r = got["requests_as_recorded"]
    assert (r["oom_kills"], r["restarts"], r["cpu_throttled_pct"]) == (3, 3, 1.0)


@pytest.mark.usefixtures("short_runs")
def test_savings_preview_oom_kills_off_the_minute_are_kept(tmp_path):
    ms = _container([0.1] * 10, [1e8] * 10, [0.5] * 10, [2e8] * 10)
    ms.append(_metric("thoras.container.oom_kills", [None] * 4 + [1] + [None] * 5, 60))
    f = _export(tmp_path / "x.json", {"app": (ms, None)})
    doc = json.loads(f.read_text())
    for r in doc["resourceMetrics"]:  # usage sampled at :17, kills still at :00
        for sm in r.get("scopeMetrics", []):
            for m in sm["metrics"]:
                if m["name"] != "thoras.container.oom_kills":
                    for p in _all_points({"resourceMetrics": [{"scopeMetrics": [{"metrics": [m]}]}]}):
                        p["timeUnixNano"] = str(int(p["timeUnixNano"]) + 17 * 10**9)
    f.write_text(json.dumps(doc))
    rows, _ = _sp.read(f)
    kills = rows[0]["usage"]["recorded_oom_kills"]
    assert kills.sum() == 1 and kills.iloc[2] == 1  # the step 3:00-4:00 falls in the minute from 2:17


def _all_points(doc):
    for r in doc["resourceMetrics"]:
        for sm in r.get("scopeMetrics", []):
            for m in sm["metrics"]:
                for kind in ("gauge", "sum"):
                    yield from m.get(kind, {}).get("dataPoints", [])


# --- command line ------------------------------------------------------------


def _cli(*argv):
    import_module(f"{_pkg}.__main__").main([*argv])


def test_savings_preview_export_through_compare_baselines_only(tmp_path, capsys):
    n = 100
    cpu = [0.2] * 90 + [0.3] * 10  # the last 10 minutes at the 0.3-core limit
    app = _container(cpu, [1e8] * n, [0.5] * n, [2e8] * n, cpu_lim=[0.3] * n)
    unrequested = _container([0.1] * n, [1e8] * n, [0.5] * n, [2e8] * n)[:2] + [
        _metric("k8s.container.memory.request.desired", [2e8] * n, 60)
    ]
    f = _export(tmp_path / "x.otlp.json", {"app": (app, None), "sidecar": (unrequested, None)})
    data, out = tmp_path / "data", tmp_path / "run"

    _cli("extract-savings-preview", "--file", str(f), "--out", str(data), "--name", "sp", "--min-days", "0")
    printed = capsys.readouterr().out
    assert "c/ns/deployment/api/sidecar: skipped (missing k8s.container.cpu.request.desired)" in printed
    assert sorted(p.name for p in data.rglob("*.parquet")) == ["sp.parquet", "sp.parquet"]

    usage = str((data / "usage" / "sp.parquet").resolve())
    _cli("compare", "--data", usage, "--out", str(out), "--baselines-only", "--workers", "1")
    assert sorted(p.name for p in out.iterdir()) == [
        "compare.csv",
        "compare.json",
        "compare.md",
        "compare_skipped.csv",
    ]
    assert pd.read_csv(out / "compare_skipped.csv").empty
    settings = json.loads((out / "compare.json").read_text())
    assert (settings["source"], settings["baselines_only"], settings["tune_days"]) == (usage, True, 0.0)

    rows = pd.read_csv(out / "compare.csv")
    assert set(rows.workload) == {"c/ns/deployment/api/app"}
    common = {"native_vpa", "hpa_cpu", "requests_as_set", "requests_as_recorded"}
    assert set(rows[rows.cloud == "aws"].policy) == common | {"eks_resource_optimization"}
    assert set(rows[rows.cloud == "gcp"].policy) == common | {"gke_autopilot"}
    assert "forecaster_version" not in rows
    assert rows.days.unique().tolist() == pytest.approx([n / 1440])
    assert rows.cpu_capped_pct.unique().tolist() == pytest.approx([0.1])
    assert rows.recorded_oom_kills.isna().all()
    by = rows[rows.cloud == "aws"].set_index("policy")
    assert by.loc[
        "requests_as_set", ["avg_cpu_request", "avg_replicas", "cpu_above_request_pct"]
    ].tolist() == [
        0.5,
        2.0,
        0.0,
    ]
    assert by.loc["requests_as_recorded", "cpu_throttled_pct"] == pytest.approx(0.1)

    md = (out / "compare.md").read_text()
    assert "# Benchmark: sp, AWS" in md and "# Benchmark: sp, GCP" in md
    assert "1 workloads scored (all days), 0 skipped." in md
    assert "Recorded: OOM kills not recorded; 1 workloads with CPU at 95% or more" in md


def _extracted(tmp_path, n=100):
    """A savings-preview export of one container, extracted at the command line."""
    c = _container([0.2] * n, [1e8] * n, [0.5] * n, [2e8] * n)
    f = _export(tmp_path / "x.otlp.json", {"app": (c, None)})
    _cli("extract-savings-preview", "--file", str(f), "--out", str(tmp_path / "data"), "--min-days", "0")
    return (
        tmp_path / "data" / "workloads" / "savings-preview.parquet",
        tmp_path / "data" / "usage" / "savings-preview.parquet",
    )


def test_a_source_records_its_workload_type(tmp_path):
    table, _ = _extracted(tmp_path)
    assert pd.read_parquet(table).workload_type.tolist() == ["cpu"]


def test_compare_refuses_a_source_mixing_workload_types(tmp_path):
    table, usage = _extracted(tmp_path)
    t = pd.read_parquet(table)
    pd.concat([t, t.assign(workload="c/ns/deployment/api/other", workload_type="toy")]).to_parquet(table)
    with pytest.raises(SystemExit, match="mixes workload types cpu, toy"):
        _cli(
            "compare",
            "--data",
            str(usage),
            "--out",
            str(tmp_path / "run"),
            "--baselines-only",
            "--workers",
            "1",
        )
    with pytest.raises(SystemExit, match="mixes workload types cpu, toy"):
        _cli(
            "forecast",
            "--data",
            str(usage),
            "--out",
            str(tmp_path / "run"),
            "--forecaster",
            f"{__name__}:fake_forecaster",
        )
    assert not (tmp_path / "run").exists()


def test_a_source_without_a_workload_type_reads_as_cpu(tmp_path):
    table, usage = _extracted(tmp_path)
    pd.read_parquet(table).drop(columns="workload_type").to_parquet(table)
    _cli(
        "compare", "--data", str(usage), "--out", str(tmp_path / "run"), "--baselines-only", "--workers", "1"
    )
    assert set(pd.read_csv(tmp_path / "run" / "compare.csv").workload) == {"c/ns/deployment/api/app"}


# A workload type of its own, plugged in through the harness's type registry:
# one `demand` series per workload, scored as its peak and its forecasts' peak.
_harness = import_module(f"{_pkg}.harness")


def _toy_load(source, name):
    usage = pd.read_parquet(source)
    usage = usage[usage.workload == name].set_index("timestamp")[["demand"]]
    return None if usage.empty else _ToyWorkload(name, usage)


class _ToyWorkload:
    def __init__(self, name, usage):
        self.name, self.usage = name, usage

    def series(self, metric):
        return self.usage[[metric]].rename(columns={metric: "target"})


def _toy_compare(w, out, baselines_only=False, **_):
    rows = [{"workload": w.name, "policy": "as_recorded", "peak": float(w.usage.demand.max())}]
    if not baselines_only:
        fc = import_module(f"{_pkg}.forecasts").cached(out, w.name, "balanced", metrics=("demand",))
        rows.append(
            {
                "workload": w.name,
                "policy": "forecast",
                "peak": float(fc["demand"].predictions.prediction.max()),
            }
        )
    return rows


TOY = _harness.WorkloadType(
    name="toy",
    metrics=("demand",),
    load=_toy_load,
    unloadable="no demand recorded",
    comparisons={"compare": _toy_compare},
    summaries={"compare": lambda df, skipped, args: f"# Toy: {len(df)} rows, {len(skipped)} skipped\n"},
)


@pytest.fixture
def toy_source(tmp_path, monkeypatch):
    monkeypatch.setitem(_harness.TYPES, "toy", f"{__name__}:TOY")
    n = 60
    idx = pd.date_range("2026-01-01", periods=n, freq="1min")
    usage = pd.DataFrame({"workload": "toy/a", "timestamp": idx, "demand": np.arange(n, dtype=float)})
    for kind, df in (
        ("workloads", pd.DataFrame({"workload": ["toy/a", "toy/empty"], "workload_type": "toy"})),
        ("usage", usage),
    ):
        (tmp_path / "data" / kind).mkdir(parents=True)
        df.to_parquet(tmp_path / "data" / kind / "toy.parquet", index=False)
    return str(tmp_path / "data" / "usage" / "toy.parquet")


def test_a_workload_type_brings_its_own_metrics_comparisons_and_summary(tmp_path, toy_source):
    out = str(tmp_path / "run")
    spec = f"{__name__}:fake_forecaster"
    _cli(
        "forecast",
        "--data",
        toy_source,
        "--out",
        out,
        "--forecaster",
        spec,
        "--modes",
        "balanced",
        "--workers",
        "1",
    )
    stored = pd.read_parquet(tmp_path / "run" / "forecasts" / "toy__a.balanced.parquet")
    assert set(stored.metric) == {"demand"}
    assert stored.timestamp.dt.minute.tolist() == [0, 15, 30, 45]

    _cli("compare", "--data", toy_source, "--out", out, "--workers", "1")
    rows = pd.read_csv(tmp_path / "run" / "compare.csv")
    assert rows.set_index("policy").peak.to_dict() == {"as_recorded": 59.0, "forecast": 45.0}
    assert pd.read_csv(tmp_path / "run" / "compare_skipped.csv").values.tolist() == [
        ["toy/empty", "no demand recorded"]
    ]
    assert (tmp_path / "run" / "compare.md").read_text() == "# Toy: 2 rows, 1 skipped\n"


def test_scenarios_and_cpu_comparisons_are_refused_for_other_workload_types(tmp_path, toy_source):
    out = str(tmp_path / "run")
    with pytest.raises(SystemExit, match="--scenario is for cpu workloads, not toy"):
        _cli("compare", "--data", toy_source, "--out", out, "--scenario", "spikes", "--workers", "1")
    with pytest.raises(SystemExit, match="cost-curve is not available for toy workloads"):
        _cli("cost-curve", "--data", toy_source, "--out", out, "--workers", "1")
    assert not (tmp_path / "run").exists()


# --- GPU collector exports ----------------------------------------------------
#
# A diagnostics export bundle as the api-server writes it: manifest.json and
# one gpu/<table>.jsonl per gpu_* table, each line a row keyed by column name,
# timestamps as PostgreSQL's to_jsonb writes them.

_T0 = pd.Timestamp("2026-12-01T00:00:00Z")


def _at(minute) -> str:
    return (_T0 + pd.Timedelta(minute, "min")).isoformat()


def _pod(
    name, owner, gpus=1, node="gpu-node-1", created=None, scheduled=None, ready=(), deleting=None, ns="ml"
):
    """gpu_object_transitions rows of one GPU pod. `owner` is its controller,
    on every row; labels only on its created row. `ready` is (minute, status)
    pairs of its Ready condition. A pod created before the export has no
    created row."""
    uid = f"uid-{name}"
    attrs = {"node_name": node, "request/nvidia.com/gpu": str(gpus), "owner": owner}

    def row(transition, minute, condition_type="", status=""):
        a = attrs | ({"label/app": owner.split("/")[1]} if transition == "created" else {})
        return {
            "object_kind": "Pod",
            "object_uid": uid,
            "object_name": name,
            "namespace": ns,
            "transition": transition,
            "condition_type": condition_type,
            "status": status,
            "reason": "",
            "message": "",
            "transitioned_at": _at(minute),
            "observed_at": _at(minute),
            "attributes": a,
        }

    rows = [row("created", created)] if created is not None else []
    if scheduled is not None:
        rows.append(row("condition", scheduled, "PodScheduled", "True"))
    rows += [row("condition", m, "Ready", s) for m, s in ready]
    if deleting is not None:
        rows += [row("deleting", deleting), row("deleted", deleting + 1)]
    return rows


def _triton(pod, per_sec, start, model="densenet", ns="ml", every=5, failed=None):
    """gpu_triton_samples rows of one pod and model: cumulative counters
    stamped every `every` minutes from `start`, the inference rate over each
    interval given per second in `per_sec`, and the requests failed in each
    interval in `failed`."""
    count, failures, rows = 1000.0, 7.0, []
    for i, rate in enumerate([None, *per_sec]):
        count += 0 if rate is None else rate * every * 60
        failures += 0 if rate is None or failed is None else failed[i - 1]
        rows.append(
            {
                "time": _at(start + i * every),
                "namespace": ns,
                "pod": pod,
                "instance": "10.0.0.5:8002",
                "model": model,
                "version": "1",
                "inference_count": count,
                "exec_count": count,
                "request_success": count,
                "request_failure": 0.0 if failed is None else failures,
                "queue_duration_us": 0.0,
                "request_duration_us": 0.0,
            }
        )
    return rows


def _gpu_bundle(path, transitions, triton, minutes=120, nodes=(), nodepools=(), events=()):
    """An unpacked diagnostics export with GPU collection on."""
    (path / "gpu").mkdir(parents=True)
    options = {
        "start": _at(0),
        "end": _at(minutes),
        "suggestionsStart": _at(0),
        "includePodLogs": False,
        "includeMetrics": True,
    }
    (path / "manifest.json").write_text(json.dumps({"manifestVersion": 1, "options": options}))
    tables = {
        "gpu_nodes": list(nodes),
        "gpu_nodepools": list(nodepools),
        "gpu_object_transitions": sorted(transitions, key=lambda r: r["transitioned_at"]),
        "gpu_k8s_events": list(events),
        "gpu_collection_runs": [],
        "gpu_dcgm_samples": [],
        "gpu_triton_samples": sorted(triton, key=lambda r: r["time"]),
    }
    for table, rows in tables.items():
        (path / "gpu" / f"{table}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _rollout_bundle(path):
    """A deployment rolled out over two ReplicaSets, one pod each, and a
    one-pod statefulset serving two models. The deployment serves 10
    inferences a second per pod, 30 in minutes 95 to 99."""
    old, new = "triton-7d9f8c6b5-x2k4p", "triton-5c4b2d8f7-q9w7z"
    transitions = [
        *_pod(old, "ReplicaSet/triton-7d9f8c6b5", created=0, scheduled=0, ready=[(0, "True")], deleting=30),
        *_pod(new, "ReplicaSet/triton-5c4b2d8f7", created=20, scheduled=21, ready=[(25, "True")]),
        *_pod("embed-0", "StatefulSet/embed", created=0, scheduled=0, ready=[(0, "True")]),
    ]
    triton = [
        *_triton(old, [10] * 6, start=0),
        *_triton(new, [10] * 14 + [30] + [10] * 4, start=25),
        *_triton("embed-0", [1] * 24, start=0, model="embed"),
        *_triton("embed-0", [1] * 24, start=0, model="rerank"),
    ]
    return _gpu_bundle(path, transitions, triton)


def _extract_gpu(tmp_path, bundle):
    data = tmp_path / "data"
    _cli(
        "extract-gpu-collector",
        "--bundle",
        str(bundle),
        "--cluster",
        "dev",
        "--out",
        str(data),
        "--min-days",
        "0",
    )
    return data / "workloads" / "gpu-collector.parquet", data / "usage" / "gpu-collector.parquet"


def test_extract_gpu_collector_writes_one_gpu_workload_per_inference_service(tmp_path):
    table, _ = _extract_gpu(tmp_path, _rollout_bundle(tmp_path / "bundle"))
    t = pd.read_parquet(table)
    assert sorted(t.workload) == ["dev/ml/deployment/triton", "dev/ml/statefulset/embed"]
    assert set(t.workload_type) == {"gpu"}


def test_extract_gpu_collector_keeps_the_inference_rate_and_replicas_per_minute(tmp_path):
    table, usage = _extract_gpu(tmp_path, _rollout_bundle(tmp_path / "bundle"))
    assert pd.read_parquet(table).set_index("workload").resolution_min.to_dict() == {
        "dev/ml/deployment/triton": 5,
        "dev/ml/statefulset/embed": 5,
    }
    u = pd.read_parquet(usage)
    triton = u[u.workload == "dev/ml/deployment/triton"]
    assert triton.timestamp.tolist() == list(pd.date_range(_T0, periods=120, freq="1min"))
    assert triton.demand.tolist() == [10.0] * 25 + [20.0] * 5 + [10.0] * 65 + [30.0] * 5 + [10.0] * 20
    assert triton.recorded_ready_replicas.tolist() == [1] * 25 + [2] * 5 + [1] * 90
    assert triton.recorded_pending_replicas.tolist() == [0] * 20 + [1] + [0] * 99
    embed = u[u.workload == "dev/ml/statefulset/embed"]
    assert embed.demand.tolist() == [2.0] * 120
    assert embed.recorded_ready_replicas.tolist() == [1] * 120


def test_a_pod_deleted_before_it_was_scheduled_is_pending_until_its_deletion(tmp_path):
    transitions = _pod("a-0", "StatefulSet/a", created=0, scheduled=0, ready=[(0, "True")])
    transitions += _pod("a-1", "StatefulSet/a", created=10, deleting=20)
    _, usage = _extract_gpu(
        tmp_path, _gpu_bundle(tmp_path / "bundle", transitions, _triton("a-0", [4] * 24, start=0))
    )
    u = pd.read_parquet(usage)
    assert u.recorded_pending_replicas.tolist() == [0] * 10 + [1] * 10 + [0] * 100


def test_a_pod_deleted_without_a_deleting_row_stops_being_ready(tmp_path):
    transitions = _pod("a-0", "StatefulSet/a", created=0, scheduled=0, ready=[(0, "True")])
    gone = _pod("a-1", "StatefulSet/a", created=0, scheduled=0, ready=[(0, "True")], deleting=30)
    transitions += [r for r in gone if r["transition"] != "deleting"]
    _, usage = _extract_gpu(
        tmp_path, _gpu_bundle(tmp_path / "bundle", transitions, _triton("a-0", [4] * 24, start=0))
    )
    assert pd.read_parquet(usage).recorded_ready_replicas.tolist() == [2] * 31 + [1] * 89


def test_extract_gpu_collector_reads_timestamps_with_and_without_fractional_seconds(tmp_path):
    transitions = _pod("a-0", "StatefulSet/a", created=0, scheduled=0, ready=[(0, "True")])
    gone = _pod("a-1", "StatefulSet/a", created=0, scheduled=0, ready=[(0, "True")], deleting=30)
    gone = [r for r in gone if r["transition"] != "deleting"]
    gone[-1]["transitioned_at"] = (
        pd.Timestamp(gone[-1]["transitioned_at"]) + pd.Timedelta(0.25, "s")
    ).isoformat()
    bundle = _gpu_bundle(tmp_path / "bundle", transitions + gone, _triton("a-0", [4] * 24, start=0))
    _, usage = _extract_gpu(tmp_path, bundle)
    assert pd.read_parquet(usage).recorded_ready_replicas.tolist() == [2] * 32 + [1] * 88


@pytest.mark.parametrize("every", [0.5, 1.5])
def test_extract_gpu_collector_refuses_triton_samples_off_the_minute(tmp_path, every):
    transitions = _pod("a-0", "StatefulSet/a", created=0, scheduled=0, ready=[(0, "True")])
    bundle = _gpu_bundle(tmp_path / "bundle", transitions, _triton("a-0", [4] * 60, start=0, every=every))
    with pytest.raises(SystemExit, match="not on whole minutes"):
        _extract_gpu(tmp_path, bundle)
    assert not (tmp_path / "data").exists()


def _running_before_export_bundle(path):
    """A statefulset pod created before the export's range, so it has no
    created row: it turns unready in minutes 40 to 44 and is deleted at 100."""
    transitions = _pod("embed-0", "StatefulSet/embed", ready=[(40, "False"), (45, "True")], deleting=100)
    return _gpu_bundle(path, transitions, _triton("embed-0", [4] * 20, start=0, model="embed"))


def test_a_pod_created_before_the_export_lands_in_its_workload(tmp_path):
    table, usage = _extract_gpu(tmp_path, _running_before_export_bundle(tmp_path / "bundle"))
    assert pd.read_parquet(table).workload.tolist() == ["dev/ml/statefulset/embed"]
    u = pd.read_parquet(usage)
    assert u.demand.tolist() == [4.0] * 100
    assert u.recorded_ready_replicas.tolist() == [1] * 40 + [0] * 5 + [1] * 55
    assert u.recorded_pending_replicas.tolist() == [0] * 100


def test_compare_scores_replicas_as_recorded_on_a_gpu_source(tmp_path):
    _, usage = _extract_gpu(tmp_path, _rollout_bundle(tmp_path / "bundle"))
    out = tmp_path / "run"
    _cli("compare", "--data", str(usage), "--out", str(out), "--workers", "1")
    assert sorted(p.name for p in out.iterdir()) == [
        "compare.csv",
        "compare.json",
        "compare.md",
        "compare_skipped.csv",
    ]
    assert pd.read_csv(out / "compare_skipped.csv").empty
    assert json.loads((out / "compare.json").read_text())["source"] == str(usage.resolve())

    rows = pd.read_csv(out / "compare.csv")
    assert rows.columns.tolist() == [
        "workload",
        "policy",
        "days",
        "per_replica_throughput",
        "queue_ms_per_request",
        "unmet_demand_pct",
        "unmet_demand_at_peak_pct",
        "underprovisioned_min",
        "recovery_p50_min",
        "recovery_p90_min",
        "avg_replicas",
        "cloud",
        "cost_per_year",
        "idle_gpu_hours",
        "spot_or_reserved_nodes",
        "short_of_capacity_min",
        "insufficient_capacity_min",
        "fallback_min",
        "node_launches",
        "avg_gpu_nodes",
        "recorded_failures",
    ]
    by = rows.set_index("workload")
    # 10 inferences a second per ready pod in all but 5 of 120 minutes. In
    # minutes 95 to 99 one pod is asked for 30, so 20 of the 30 go unmet, 100
    # of the 1350 inferences a second-minute over the run, and 100 of the 250
    # in the peak minutes (demand at or above its 95th percentile, 20).
    assert by.loc["dev/ml/deployment/triton"].drop("cloud").to_dict() == pytest.approx(
        {
            "policy": "replicas_as_recorded",
            "days": 120 / 1440,
            "per_replica_throughput": 10.0,
            "queue_ms_per_request": 0.0,
            "unmet_demand_pct": 100 / 1350,
            "unmet_demand_at_peak_pct": 100 / 250,
            "underprovisioned_min": 0,
            "recovery_p50_min": pytest.approx(float("nan"), nan_ok=True),
            "recovery_p90_min": pytest.approx(float("nan"), nan_ok=True),
            "avg_replicas": 125 / 120,
            "cost_per_year": 0.0,
            "idle_gpu_hours": 0.0,
            "spot_or_reserved_nodes": 0,
            "short_of_capacity_min": 1,
            "insufficient_capacity_min": 0,
            "fallback_min": 0,
            "node_launches": 0,
            "avg_gpu_nodes": 0.0,
            "recorded_failures": 0.0,
        }
    )
    assert by.loc["dev/ml/statefulset/embed"].drop("cloud").to_dict() == pytest.approx(
        {
            "policy": "replicas_as_recorded",
            "days": 120 / 1440,
            "per_replica_throughput": 2.0,
            "queue_ms_per_request": 0.0,
            "unmet_demand_pct": 0.0,
            "unmet_demand_at_peak_pct": 0.0,
            "underprovisioned_min": 0,
            "recovery_p50_min": pytest.approx(float("nan"), nan_ok=True),
            "recovery_p90_min": pytest.approx(float("nan"), nan_ok=True),
            "avg_replicas": 1.0,
            "cost_per_year": 0.0,
            "idle_gpu_hours": 0.0,
            "spot_or_reserved_nodes": 0,
            "short_of_capacity_min": 0,
            "insufficient_capacity_min": 0,
            "fallback_min": 0,
            "node_launches": 0,
            "avg_gpu_nodes": 0.0,
            "recorded_failures": 0.0,
        }
    )
    assert by.cloud.isna().all()  # no GPU nodes recorded
    md = (out / "compare.md").read_text()
    assert "# Benchmark: gpu-collector, GPU" in md
    assert "| replicas_as_recorded | 2 | 3.7% | 20.0% | 1.02 |" in md
    assert "2 workloads scored (all days), 0 skipped." in md


def _nodeclaim(
    name,
    pool,
    instance_type="",
    capacity_type="on-demand",
    node="",
    created=None,
    launched=None,
    registered=None,
    initialized=None,
    deleting=None,
):
    """gpu_object_transitions rows of one Karpenter NodeClaim. Its Ready
    condition turns True with Initialized. As the collector writes them, the
    deleted row carries the deletion's start."""
    attrs = {
        "nodepool": pool,
        "instance_type": instance_type,
        "zone": "us-east-1a",
        "capacity_type": capacity_type,
        "node_name": node,
    }

    def row(transition, minute, condition_type="", status=""):
        return {
            "object_kind": "NodeClaim",
            "object_uid": f"uid-{name}",
            "object_name": name,
            "namespace": "",
            "transition": transition,
            "condition_type": condition_type,
            "status": status,
            "reason": "",
            "message": "",
            "transitioned_at": _at(minute),
            "observed_at": _at(minute),
            "attributes": attrs,
        }

    rows = [row("created", created)] if created is not None else []
    for condition, minute in (
        ("Launched", launched),
        ("Registered", registered),
        ("Initialized", initialized),
        ("Ready", initialized),
    ):
        if minute is not None:
            rows.append(row("condition", minute, condition, "True"))
    if deleting is not None:
        rows += [row("deleting", deleting), row("deleted", deleting)]
    return rows


def _nodepool(name, weight, instance_types=None, generation=1, first_seen=-600):
    """A gpu_nodepools row: one generation of a NodePool's spec."""
    requirements = [{"key": "karpenter.sh/capacity-type", "operator": "In", "values": ["on-demand", "spot"]}]
    if instance_types is not None:
        requirements.append(
            {"key": "node.kubernetes.io/instance-type", "operator": "In", "values": instance_types}
        )
    spec = {"template": {"spec": {"requirements": requirements}}} | (
        {"weight": weight} if weight is not None else {}
    )
    return {
        "object_uid": f"uid-{name}",
        "generation": generation,
        "name": name,
        "weight": weight,
        "spec": spec,
        "first_seen_at": _at(first_seen),
        "last_seen_at": _at(first_seen),
        "deleted_at": None,
    }


def _inventory(kind, name, instance_type, gpu_capacity, pool, node="", started=0):
    """A gpu_nodes row of a Node or NodeClaim."""
    return {
        "object_kind": kind,
        "object_uid": f"uid-{name}",
        "name": name,
        "node_name": node,
        "provider_id": "",
        "instance_type": instance_type,
        "zone": "us-east-1a",
        "capacity_type": "on-demand",
        "nodepool": pool,
        "reservation_id": "",
        "gpu_capacity": gpu_capacity,
        "gpu_labels": {},
        "started_at": _at(started),
        "ended_at": None,
        "ended_reason": "",
        "first_seen_at": _at(started),
        "last_seen_at": _at(started),
    }


def _event(reason, kind, name, message, count, first, last, ns=""):
    """A gpu_k8s_events row: one Event, aggregated as Kubernetes keeps it."""
    return {
        "event_uid": f"ev-{reason}-{name}-{first}",
        "source_component": "karpenter" if kind == "NodeClaim" else "default-scheduler",
        "reporting_controller": "",
        "type": "Warning",
        "reason": reason,
        "message": message,
        "count": count,
        "first_seen_at": _at(first),
        "last_seen_at": _at(last),
        "event_namespace": ns,
        "involved_kind": kind,
        "involved_name": name,
        "involved_namespace": ns,
        "involved_uid": f"uid-{name}",
        "recorded_at": _at(last),
    }


def _capacity_fallback_bundle(path):
    """A deployment whose second replica, asked for at minute 30, meets an
    InsufficientCapacityError streak on the preferred GPU pool in minutes 30
    to 39, waits for a node from the lower-weight fallback pool, serves on it
    from minute 46 and is deleted at 90. The fallback node goes at 103. The
    default pool outweighs both but never launches a GPU node."""
    p1, p2 = "triton-7d9f8c6b5-aaaaa", "triton-7d9f8c6b5-bbbbb"
    owner = "ReplicaSet/triton-7d9f8c6b5"
    transitions = [
        *_nodeclaim(
            "gpu-a",
            "gpu-preferred",
            "g5.xlarge",
            node="node-a",
            created=0,
            launched=1,
            registered=2,
            initialized=3,
        ),
        *_nodeclaim("gpu-b", "gpu-preferred", created=30, deleting=31),
        *_nodeclaim(
            "gpu-c",
            "gpu-fallback",
            "g4dn.xlarge",
            "spot",
            node="node-c",
            created=40,
            launched=41,
            registered=42,
            initialized=43,
            deleting=103,
        ),
        *_pod(p1, owner, node="node-a", created=0, scheduled=3, ready=[(6, "True")]),
        *_pod(p2, owner, node="node-c", created=30, scheduled=43, ready=[(46, "True")], deleting=90),
    ]
    nodepools = [
        _nodepool("default", 100),
        _nodepool("gpu-preferred", 50, ["g5.xlarge", "g5.2xlarge"]),
        _nodepool("gpu-fallback", 10, ["g4dn.xlarge"]),
    ]
    events = [
        _event(
            "InsufficientCapacityError",
            "NodeClaim",
            "gpu-b",
            "Failed to launch node claim, insufficient capacity",
            count=10,
            first=30,
            last=39,
        ),
        _event(
            "FailedScheduling",
            "Pod",
            p2,
            "0/3 nodes are available: 3 Insufficient nvidia.com/gpu.",
            count=13,
            first=30,
            last=42,
            ns="ml",
        ),
        _event(
            "FailedScheduling",
            "Pod",
            p2,
            "0/3 nodes are available: 3 node(s) had untolerated taint.",
            count=5,
            first=50,
            last=54,
            ns="ml",
        ),
    ]
    triton = [
        *_triton(p1, [10] * 24, start=0, failed=[0] * 10 + [3] + [0] * 13),
        *_triton(p2, [10] * 9, start=45, failed=[2] + [0] * 8),
    ]
    return _gpu_bundle(path, transitions, triton, nodepools=nodepools, events=events)


def _compare_gpu(tmp_path, bundle):
    _, usage = _extract_gpu(tmp_path, bundle)
    out = tmp_path / "run"
    _cli("compare", "--data", str(usage), "--out", str(out), "--workers", "1")
    rows = pd.read_csv(out / "compare.csv")
    return rows[rows.policy == "replicas_as_recorded"].set_index("workload")


def test_replicas_as_recorded_counts_minutes_short_of_capacity_and_on_fallback(tmp_path):
    row = _compare_gpu(tmp_path, _capacity_fallback_bundle(tmp_path / "bundle")).loc[
        "dev/ml/deployment/triton"
    ]
    # Pending: the first replica in minutes 0 to 2 until its node is up, the
    # second in 30 to 42; the preferred pool refused launches in 30 to 39.
    assert row.short_of_capacity_min == 3 + 13
    assert row.insufficient_capacity_min == 10
    # The second replica serves from the fallback pool from 46 until deleted at 90.
    assert row.fallback_min == 44


def test_replicas_as_recorded_counts_node_launches_gpu_nodes_and_failures(tmp_path):
    rows = _compare_gpu(tmp_path, _capacity_fallback_bundle(tmp_path / "bundle"))
    assert rows.columns.tolist()[-6:] == [
        "short_of_capacity_min",
        "insufficient_capacity_min",
        "fallback_min",
        "node_launches",
        "avg_gpu_nodes",
        "recorded_failures",
    ]
    row = rows.loc["dev/ml/deployment/triton"]
    # Two nodes launched; the refused claim never was. The preferred node is
    # billed from minute 1 to the end, the fallback one from 41 until 103.
    assert row.node_launches == 2
    assert row.avg_gpu_nodes == pytest.approx((119 + 62) / 120)
    assert row.recorded_failures == pytest.approx(3 + 2)


def test_extract_gpu_collector_keeps_gpu_nodes_and_capacity_errors_per_minute(tmp_path):
    _, usage = _extract_gpu(tmp_path, _capacity_fallback_bundle(tmp_path / "bundle"))
    u = pd.read_parquet(usage)
    assert u["recorded_gpu_nodes/gpu-preferred/g5.xlarge"].tolist() == [0] + [1] * 119
    assert u["recorded_gpu_nodes/gpu-fallback/g4dn.xlarge"].tolist() == [0] * 41 + [1] * 62 + [0] * 17
    # 10 refusals over minutes 30 to 39, on a claim that never launched and
    # so never got an instance type.
    assert u["recorded_insufficient_capacity/gpu-preferred/"].tolist() == [0.0] * 30 + [1.0] * 10 + [0.0] * 80
    # 13 FailedScheduling for a GPU over minutes 30 to 42; one for a taint is not a capacity error.
    assert u.recorded_failed_scheduling.tolist() == [0.0] * 30 + [1.0] * 13 + [0.0] * 77
    assert u.recorded_fallback_replicas.tolist() == [0] * 46 + [1] * 44 + [0] * 30


def _reweighted_pool_bundle(path):
    """One replica serving from minute 4 on the gpu-b pool, weighted below
    gpu-a until gpu-b's second generation, seen at minute 60, raises its
    weight above gpu-a's and allows a second instance type."""
    transitions = [
        *_nodeclaim("gpu-a1", "gpu-a", created=10, deleting=11),
        *_nodeclaim(
            "gpu-b1",
            "gpu-b",
            "g4dn.xlarge",
            node="node-b",
            created=0,
            launched=1,
            registered=2,
            initialized=3,
        ),
        *_pod(
            "triton-7d9f8c6b5-aaaaa",
            "ReplicaSet/triton-7d9f8c6b5",
            node="node-b",
            created=0,
            scheduled=3,
            ready=[(4, "True")],
        ),
    ]
    nodepools = [
        _nodepool("gpu-a", 50, ["g5.xlarge"]),
        _nodepool("gpu-b", 10, ["g4dn.xlarge"]),
        _nodepool("gpu-b", 100, ["g4dn.xlarge", "g4dn.2xlarge"], generation=2, first_seen=60),
    ]
    triton = _triton("triton-7d9f8c6b5-aaaaa", [10] * 24, start=0)
    return _gpu_bundle(path, transitions, triton, nodepools=nodepools)


def test_node_pool_weights_and_instance_types_follow_the_generation_in_effect(tmp_path):
    bundle = _reweighted_pool_bundle(tmp_path / "bundle")
    row = _compare_gpu(tmp_path, bundle).loc["dev/ml/deployment/triton"]
    assert row.fallback_min == 60 - 4
    fleet = json.loads((tmp_path / "data" / "fleet" / "gpu-collector.json").read_text())
    assert fleet["nodepools"] == [
        {
            "name": "gpu-a",
            "generation": 1,
            "weight": 50,
            "instance_types": ["g5.xlarge"],
            "from": _at(-600),
            "until": None,
        },
        {
            "name": "gpu-b",
            "generation": 1,
            "weight": 10,
            "instance_types": ["g4dn.xlarge"],
            "from": _at(-600),
            "until": _at(60),
        },
        {
            "name": "gpu-b",
            "generation": 2,
            "weight": 100,
            "instance_types": ["g4dn.xlarge", "g4dn.2xlarge"],
            "from": _at(60),
            "until": None,
        },
    ]


def test_gpu_capacity_comes_from_node_rows_only(tmp_path):
    """Each Node advertises 4 time-sliced GPUs; its NodeClaim showed 1 before
    the device plugin registered, and g5.2xlarge was only ever a NodeClaim."""
    nodes = [
        _inventory("NodeClaim", "gpu-a", "g5.xlarge", 1, "gpu-preferred", node="node-a"),
        _inventory("Node", "node-a", "g5.xlarge", 4, "gpu-preferred", node="node-a"),
        _inventory("NodeClaim", "gpu-c", "g4dn.xlarge", 1, "gpu-fallback", node="node-c", started=40),
        _inventory("Node", "node-c", "g4dn.xlarge", 4, "gpu-fallback", node="node-c", started=41),
        _inventory("NodeClaim", "gpu-d", "g5.2xlarge", 1, "gpu-preferred", started=50),
    ]
    bundle = _capacity_fallback_bundle(tmp_path / "bundle")
    (bundle / "gpu" / "gpu_nodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in nodes))
    _extract_gpu(tmp_path, bundle)
    fleet = json.loads((tmp_path / "data" / "fleet" / "gpu-collector.json").read_text())
    assert fleet["gpu_capacity"] == {"g5.xlarge": 4, "g4dn.xlarge": 4}
    assert fleet["gpu_request"] == {"dev/ml/deployment/triton": 1}


def test_extract_gpu_collector_records_node_lead_times_pod_starts_and_scale_down_delay(tmp_path):
    _extract_gpu(tmp_path, _capacity_fallback_bundle(tmp_path / "bundle"))
    fleet = json.loads((tmp_path / "data" / "fleet" / "gpu-collector.json").read_text())
    never = {"Launched": None, "Registered": None, "Initialized": None, "Serving": None}
    # Each node's stages a minute apart from its NodeClaim's creation, and
    # Serving when the first replica on it turned Ready. The fallback node
    # went 12 minutes after its last replica was deleted, at 91.
    assert fleet["nodeclaims"] == [
        {
            "name": "gpu-a",
            "nodepool": "gpu-preferred",
            "instance_type": "g5.xlarge",
            "capacity_type": "on-demand",
            "node_name": "node-a",
            "lead_time_s": {"Launched": 60, "Registered": 120, "Initialized": 180, "Serving": 360},
            "scale_down_delay_s": None,
            "created": _at(0),
            "deleted": None,
        },
        {
            "name": "gpu-b",
            "nodepool": "gpu-preferred",
            "instance_type": "",
            "capacity_type": "on-demand",
            "node_name": "",
            "lead_time_s": never,
            "scale_down_delay_s": None,
            "created": _at(30),
            "deleted": _at(31),
        },
        {
            "name": "gpu-c",
            "nodepool": "gpu-fallback",
            "instance_type": "g4dn.xlarge",
            "capacity_type": "spot",
            "node_name": "node-c",
            "lead_time_s": {"Launched": 60, "Registered": 120, "Initialized": 180, "Serving": 360},
            "scale_down_delay_s": 720,
            "created": _at(40),
            "deleted": _at(103),
        },
    ]
    assert fleet["pod_start_s"] == [
        {
            "workload": "dev/ml/deployment/triton",
            "pod": "triton-7d9f8c6b5-aaaaa",
            "seconds": 180,
            "ready": _at(6),
        },
        {
            "workload": "dev/ml/deployment/triton",
            "pod": "triton-7d9f8c6b5-bbbbb",
            "seconds": 180,
            "ready": _at(46),
        },
    ]


def _compare_runs(tmp_path):
    """A CPU run on a savings-preview export and a GPU run on a collector
    bundle, each through compare at the command line."""
    (tmp_path / "cpu").mkdir()
    _, cpu = _extracted(tmp_path / "cpu")
    _, gpu = _extract_gpu(tmp_path / "gpu", _rollout_bundle(tmp_path / "gpu" / "bundle"))
    runs = tmp_path / "cpu-run", tmp_path / "gpu-run"
    _cli("compare", "--data", str(cpu), "--out", str(runs[0]), "--baselines-only", "--workers", "1")
    _cli("compare", "--data", str(gpu), "--out", str(runs[1]), "--workers", "1")
    return runs


def _sections(md):
    """The report's sections by heading, each its lines up to the next one."""
    sections, heading = {}, None
    for line in md.splitlines():
        if line.startswith("## "):
            heading = line[3:]
            sections[heading] = []
        elif heading:
            sections[heading].append(line)
    return sections


def test_report_puts_cpu_and_gpu_runs_in_their_own_sections(tmp_path):
    cpu_run, gpu_run = _compare_runs(tmp_path)
    out = tmp_path / "report.md"
    _cli("report", str(cpu_run), str(gpu_run), "--out", str(out))

    md = out.read_text()
    assert md.split("\n## ")[0] == "# Benchmark report\n"  # nothing across the runs
    sections = _sections(md)
    assert list(sections) == ["CPU: savings-preview", "GPU: gpu-collector"]
    for lines, run in zip(sections.values(), (cpu_run, gpu_run)):
        own = (run / "compare.md").read_text().splitlines()
        assert f"From `{run}`." in lines
        body = [ln for ln in lines if not ln.startswith(("#", "From "))]
        assert "\n".join(body).strip() == "\n".join(ln for ln in own if not ln.startswith("#")).strip()
    gpu = "\n".join(sections["GPU: gpu-collector"])
    assert "| replicas_as_recorded | 2 | 3.7% | 20.0% | 1.02 |" in gpu
    assert "### Benchmark: gpu-collector, GPU" in gpu
    cpu = "\n".join(sections["CPU: savings-preview"])
    assert "### Benchmark: savings-preview, AWS" in cpu and "replicas_as_recorded" not in cpu


def test_report_refuses_one_run_and_a_directory_without_compare_output(tmp_path):
    cpu_run, gpu_run = _compare_runs(tmp_path)
    out = tmp_path / "report.md"
    with pytest.raises(SystemExit, match="two or more compare output directories"):
        _cli("report", str(gpu_run), "--out", str(out))
    (gpu_run / "compare.csv").unlink()
    with pytest.raises(SystemExit, match=f"{gpu_run} holds no compare output"):
        _cli("report", str(cpu_run), str(gpu_run), "--out", str(out))
    assert not out.exists()


def test_report_keeps_two_runs_of_one_type_apart(tmp_path):
    _, gpu_run = _compare_runs(tmp_path)
    again = tmp_path / "gpu-run-again"
    _cli(
        "compare",
        "--data",
        json.loads((gpu_run / "compare.json").read_text())["source"],
        "--out",
        str(again),
        "--workers",
        "1",
    )
    out = tmp_path / "report.md"
    _cli("report", str(gpu_run), str(again), "--out", str(out))
    md = out.read_text()
    assert md.count("## GPU: gpu-collector\n") == 2
    assert md.count("2 workloads scored (all days), 0 skipped.") == 2
    assert f"From `{gpu_run}`." in md and f"From `{again}`." in md


# --- GPU collector exports as the api-server writes them ----------------------


def _zipped(bundle):
    """The bundle as the api-server streams it: a zip with manifest.json and
    gpu/ at its root."""
    import zipfile

    path = bundle.with_suffix(".zip")
    with zipfile.ZipFile(path, "w") as z:
        for f in sorted(bundle.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(bundle).as_posix())
    return path


def test_extract_gpu_collector_reads_a_zip_as_its_unpacked_directory(tmp_path):
    bundle = _rollout_bundle(tmp_path / "bundle")
    from_dir = _extract_gpu(tmp_path / "dir", bundle)
    from_zip = _extract_gpu(tmp_path / "zip", _zipped(bundle))
    for a, b in zip(from_dir, from_zip):
        pd.testing.assert_frame_equal(pd.read_parquet(a), pd.read_parquet(b))


def _manifest(bundle, **options):
    """Rewrite the bundle's manifest.json options."""
    m = json.loads((bundle / "manifest.json").read_text())
    m["options"] |= options
    (bundle / "manifest.json").write_text(json.dumps(m))
    return bundle


def _database_unreadable(path):
    bundle = _rollout_bundle(path)
    for f in (bundle / "gpu").iterdir():
        f.unlink()
    (bundle / "gpu" / "error.txt").write_text("Error: connection refused")
    return bundle


def _collection_off(path):
    bundle = _rollout_bundle(path)
    for f in (bundle / "gpu").iterdir():
        f.unlink()
    (bundle / "gpu").rmdir()
    return bundle


def _cut_off(path):
    """An export that stopped before its last file, manifest.json."""
    bundle = _rollout_bundle(path)
    (bundle / "manifest.json").unlink()
    return bundle


def _table_cut_off(path):
    bundle = _rollout_bundle(path)
    m = json.loads((bundle / "manifest.json").read_text())
    m["files"] = [
        {
            "name": "gpu/gpu_triton_samples.jsonl",
            "bytes": 10,
            "status": "error",
            "error": "canceling statement",
        }
    ]
    (bundle / "manifest.json").write_text(json.dumps(m))
    return bundle


def _without_metrics_over_two_hours(path):
    return _manifest(_rollout_bundle(path), includeMetrics=False)


@pytest.mark.parametrize(
    "bundle, reason",
    [
        (_database_unreadable, "the GPU database could not be read"),
        (_collection_off, "no gpu/ directory: GPU collection was off or never ran"),
        (_without_metrics_over_two_hours, "exported without include-metrics"),
        (_cut_off, "no manifest.json: the export did not finish"),
        (_table_cut_off, "gpu/gpu_triton_samples.jsonl did not export: canceling statement"),
    ],
)
def test_extract_gpu_collector_refuses_an_export_it_cannot_trust(tmp_path, bundle, reason):
    with pytest.raises(SystemExit, match=reason):
        _extract_gpu(tmp_path, bundle(tmp_path / "bundle"))
    assert not (tmp_path / "data").exists()


def test_extract_gpu_collector_reads_an_hour_exported_without_include_metrics(tmp_path):
    bundle = _manifest(_rollout_bundle(tmp_path / "bundle"), includeMetrics=False, start=_at(60))
    table, _ = _extract_gpu(tmp_path, bundle)
    assert len(pd.read_parquet(table)) == 2


def _counting(rows, column, per_interval, start=0.0):
    """Set a cumulative Triton counter on one series' rows (as _triton writes
    them) from what it adds in each interval."""
    total = start
    for row, add in zip(rows, [0.0, *per_interval]):
        total += add
        row[column] = total
    return rows


def _restarted(rows, at):
    """The series' counters as a pod restart at row `at` leaves them: every
    counter starts again from zero."""
    counters = ["inference_count", "exec_count", "request_success", "request_failure", "queue_duration_us"]
    before = {c: rows[at - 1][c] for c in counters}
    for row in rows[at:]:
        for c in counters:
            row[c] -= before[c]
    return rows


def _restart_bundle(path):
    """One pod serving 10 inferences a second for 40 minutes, with 2 failed
    requests in each 5-minute interval; it restarts after 20 minutes."""
    triton = _counting(_triton("triton-0", [10] * 8, start=0), "request_failure", [2] * 8, start=7)
    transitions = _pod("triton-0", "StatefulSet/triton", created=0, scheduled=0, ready=[(0, "True")])
    return _gpu_bundle(path, transitions, _restarted(triton, at=5), minutes=40)


def test_a_triton_counter_reset_is_neither_negative_nor_dropped_demand(tmp_path):
    table, usage = _extract_gpu(tmp_path, _restart_bundle(tmp_path / "bundle"))
    u = pd.read_parquet(usage)
    assert u.demand.tolist() == [10.0] * 40
    assert u.recorded_failures.tolist() == pytest.approx([0.4] * 40)
    assert pd.read_parquet(table).recorded_failures.tolist() == pytest.approx([16.0])


def test_a_null_triton_counter_is_a_gap_not_a_reset(tmp_path):
    # 1 inference a second from a count of 1e6: 1e6, 1e6+300, null, 1e6+900, ...
    triton = _counting(_triton("triton-0", [1] * 50, start=0), "inference_count", [300] * 50, start=1e6)
    triton[2]["inference_count"] = None
    transitions = _pod("triton-0", "StatefulSet/triton", created=0, scheduled=0, ready=[(0, "True")])
    bundle = _gpu_bundle(tmp_path / "bundle", transitions, triton, minutes=250)
    table, usage = _extract_gpu(tmp_path, bundle)
    demand = pd.read_parquet(usage).demand
    assert demand.isna().to_numpy().nonzero()[0].tolist() == list(range(5, 15))
    assert demand.dropna().tolist() == [1.0] * 240
    assert pd.read_parquet(table).gap_pct.tolist() == pytest.approx([10 / 250])

    out = tmp_path / "run"
    _cli("compare", "--data", str(usage), "--out", str(out), "--workers", "1")
    assert pd.read_csv(out / "compare.csv").iloc[0].unmet_demand_pct == 0.0


def _runs(minutes, errored=(), missing=(), paused=(), every=5):
    """gpu_collection_runs of a collector passing every `every` minutes:
    `errored` and `missing` are (source, minute) pairs, `paused` the minutes
    of passes over the storage cap, which record DCGM and Triton as paused."""
    rows = []
    for m in range(0, minutes + 1, every):
        for source in ("storage", "dcgm", "triton", "inventory", "timeline"):
            if (source, m) in missing:
                continue
            detail = ""
            if m in paused and source in ("storage", "dcgm", "triton", "timeline"):
                detail = "paused: 2100 MB of 2048 MB" if source == "storage" else "paused: storage cap"
            rows.append(
                {
                    "id": len(rows) + 1,
                    "source": source,
                    "pod_name": "thoras-gpu-collector-0",
                    "started_at": _at(m + 0.02),
                    "finished_at": _at(m + 0.03),
                    "rows_written": 0,
                    "detail": detail,
                    "error": "Prometheus query timed out" if (source, m) in errored else "",
                }
            )
    return rows


def _with_runs(bundle, runs):
    (bundle / "gpu" / "gpu_collection_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    return bundle


def _gap_bundle(path):
    """Six hours of one pod at 10 inferences a second, and a second pod
    pending in minutes 25 to 34. The Triton pass at minute 30 errors, the DCGM
    pass at 60 is missing, which leaves Triton sampled, and the pass at 90
    finds the store over its cap, so the Triton samples of 30 and 90 are
    absent."""
    triton = [r for r in _triton("triton-0", [10] * 72, start=0) if r["time"] not in (_at(30), _at(90))]
    transitions = [
        *_pod("triton-0", "StatefulSet/triton", created=0, scheduled=0, ready=[(0, "True")]),
        *_pod("triton-1", "StatefulSet/triton", created=25, scheduled=35),
    ]
    runs = _runs(360, errored={("triton", 30)}, missing={("dcgm", 60)}, paused={90})
    return _with_runs(_gpu_bundle(path, transitions, triton, minutes=360), runs)


def test_collection_gaps_and_storage_pauses_are_gaps_not_zero_demand(tmp_path):
    table, usage = _extract_gpu(tmp_path, _gap_bundle(tmp_path / "bundle"))
    demand = pd.read_parquet(usage).demand
    gaps = [*range(25, 30), *range(85, 90)]
    assert demand.isna().to_numpy().nonzero()[0].tolist() == gaps
    assert demand.drop(gaps).tolist() == [10.0] * 350
    assert pd.read_parquet(table).gap_pct.tolist() == pytest.approx([10 / 360])

    out = tmp_path / "run"
    _cli("compare", "--data", str(usage), "--out", str(out), "--workers", "1")
    row = pd.read_csv(out / "compare.csv").iloc[0]
    assert (row.unmet_demand_pct, row.avg_replicas) == (0.0, 1.0)
    assert row.short_of_capacity_min == 5  # minutes 30 to 34; 25 to 29 are in the gap


def test_dcgm_run_errors_leave_triton_demand_sampled(tmp_path):
    transitions = _pod("triton-0", "StatefulSet/triton", created=0, scheduled=0, ready=[(0, "True")])
    bundle = _gpu_bundle(tmp_path / "bundle", transitions, _triton("triton-0", [10] * 24, start=0))
    _with_runs(bundle, _runs(120, errored={("dcgm", 30)}, missing={("dcgm", 60)}))
    table, usage = _extract_gpu(tmp_path, bundle)
    assert pd.read_parquet(usage).demand.tolist() == [10.0] * 120
    assert pd.read_parquet(table).gap_pct.tolist() == [0.0]

    out = tmp_path / "run"
    _cli("compare", "--data", str(usage), "--out", str(out), "--workers", "1")
    assert pd.read_csv(out / "compare.csv").iloc[0].days == pytest.approx(120 / 1440)


def _queueing_bundle(path):
    """One pod at 10 inferences a second for an hour whose requests wait 1 ms
    in the queue, then 50, 120, 250 and 400 ms in minutes 30 to 49."""
    queue_ms = [1] * 6 + [50, 120, 250, 400] + [1] * 2
    triton = _counting(
        _triton("triton-0", [10] * 12, start=0), "queue_duration_us", [q * 1000 * 3000 for q in queue_ms]
    )
    transitions = _pod("triton-0", "StatefulSet/triton", created=0, scheduled=0, ready=[(0, "True")])
    return _gpu_bundle(path, transitions, triton, minutes=60)


def test_rising_queue_time_flags_underprovisioned_minutes(tmp_path):
    bundle = _queueing_bundle(tmp_path / "bundle")
    table, usage = _extract_gpu(tmp_path / "default", bundle)
    assert pd.read_parquet(table).underprovisioned_min.tolist() == [15]
    flagged = pd.read_parquet(usage).underprovisioned
    assert flagged.to_numpy().nonzero()[0].tolist() == list(range(35, 50))

    data = tmp_path / "strict" / "data"
    _cli(
        "extract-gpu-collector",
        "--bundle",
        str(bundle),
        "--cluster",
        "dev",
        "--out",
        str(data),
        "--underprovisioned-queue-ms",
        "200",
        "--min-days",
        "0",
    )
    assert pd.read_parquet(data / "workloads" / "gpu-collector.parquet").underprovisioned_min.tolist() == [10]


def _mig(rows):
    """A pod's rows asking for a MIG slice rather than nvidia.com/gpu."""
    for r in rows:
        r["attributes"] = {k: v for k, v in r["attributes"].items() if not k.startswith("request/")}
        r["attributes"]["request/nvidia.com/mig-1g.5gb"] = "1"
    return rows


def _skips_bundle(path):
    """Ten hours, with the Triton passes of minutes 55 to 70 errored: a
    statefulset served throughout, one served for 200 minutes (10% in the gap)
    and one for 100; a vLLM pod with no Triton samples; a pod asking for a MIG
    slice; and a pod with samples but no transition rows in the range."""

    def served(pod, minutes):
        return _triton(pod, [3] * (minutes // 5), start=0)

    def running(pod, owner):
        return _pod(pod, owner, created=0, scheduled=0, ready=[(0, "True")])

    transitions = [
        *running("embed-0", "StatefulSet/embed"),
        *running("gappy-0", "StatefulSet/gappy"),
        *running("short-0", "StatefulSet/short"),
        *running("vllm-0", "StatefulSet/vllm"),
        *_mig(running("mig-0", "StatefulSet/mig")),
    ]
    triton = [
        *served("embed-0", 600),
        *served("gappy-0", 200),
        *served("short-0", 100),
        *served("mig-0", 600),
        *served("orphan-0", 600),
    ]
    errored = {("triton", m) for m in (55, 60, 65, 70)}
    triton = [r for r in triton if r["time"] not in {_at(m) for _, m in errored}]
    return _with_runs(_gpu_bundle(path, transitions, triton, minutes=600), _runs(600, errored=errored))


def test_extract_gpu_collector_lists_what_it_leaves_out_and_why(tmp_path, capsys):
    data = tmp_path / "data"
    bundle = _skips_bundle(tmp_path / "bundle")
    _cli(
        "extract-gpu-collector",
        "--bundle",
        str(bundle),
        "--cluster",
        "dev",
        "--out",
        str(data),
        "--min-days",
        "0.1",
    )
    assert pd.read_parquet(data / "workloads" / "gpu-collector.parquet").workload.tolist() == [
        "dev/ml/statefulset/embed"
    ]
    skipped = pd.read_csv(data / "skipped" / "gpu-collector.csv")
    assert skipped.values.tolist() == [
        ["dev/ml/pod/orphan-0", "no owner in export range"],
        ["dev/ml/statefulset/gappy", "10% of its window in collection gaps"],
        ["dev/ml/statefulset/mig", "no GPU request"],
        ["dev/ml/statefulset/short", "under 0.1d of samples"],
        ["dev/ml/statefulset/vllm", "no Triton samples"],
    ]
    assert "dev/ml/statefulset/vllm: skipped (no Triton samples)" in capsys.readouterr().out


def test_extract_gpu_collector_with_no_triton_writes_nothing(tmp_path, capsys):
    transitions = _pod("vllm-0", "StatefulSet/vllm", created=0, scheduled=0, ready=[(0, "True")])
    with pytest.raises(SystemExit, match="no workload could be read"):
        _extract_gpu(tmp_path, _gpu_bundle(tmp_path / "bundle", transitions, []))
    assert "dev/ml/statefulset/vllm: skipped (no Triton samples)" in capsys.readouterr().out
    assert not (tmp_path / "data").exists()


def test_extract_gpu_collector_skips_under_a_day_of_samples_by_default(tmp_path, capsys):
    bundle, data = _rollout_bundle(tmp_path / "bundle"), tmp_path / "data"
    with pytest.raises(SystemExit, match="no workload could be read"):
        _cli("extract-gpu-collector", "--bundle", str(bundle), "--cluster", "dev", "--out", str(data))
    assert "dev/ml/deployment/triton: skipped (under 1d of samples)" in capsys.readouterr().out


# --- GPU node prices ---------------------------------------------------------

# Bundled on-demand prices, us-east-1, $ an hour
_G5_XLARGE, _G5_2XLARGE = 1.006, 1.212


def _idle_node_after_peak_bundle(
    path, base_type="g5.xlarge", peak_type="g5.2xlarge", capacity_types=("on-demand", "on-demand")
):
    """One replica on node-a, a g5.xlarge, for the two hours. For a peak in minutes 30 to 59 a second replica gets node-b,
    launched at 21 and serving from 30; the replica is deleted at 60 and the
    node kept until 75. Each node advertises one GPU."""
    owner = "ReplicaSet/triton-7d9f8c6b5"
    p1, p2 = "triton-7d9f8c6b5-aaaaa", "triton-7d9f8c6b5-bbbbb"
    transitions = [
        *_nodeclaim(
            "gpu-a", "gpu", base_type, capacity_types[0], node="node-a", created=0, launched=0, initialized=0
        ),
        *_nodeclaim(
            "gpu-b",
            "gpu",
            peak_type,
            capacity_types[1],
            node="node-b",
            created=20,
            launched=21,
            registered=22,
            initialized=23,
            deleting=75,
        ),
        *_pod(p1, owner, node="node-a", created=0, scheduled=0, ready=[(0, "True")]),
        *_pod(p2, owner, node="node-b", created=20, scheduled=23, ready=[(30, "True")], deleting=60),
    ]
    nodes = [
        _inventory("Node", "node-a", base_type, 1, "gpu", node="node-a"),
        _inventory("Node", "node-b", peak_type, 1, "gpu", node="node-b", started=22),
    ]
    triton = [*_triton(p1, [10] * 24, start=0), *_triton(p2, [10] * 6, start=30)]
    return _gpu_bundle(path, transitions, triton, nodes=nodes, nodepools=[_nodepool("gpu", 10)])


def _recorded(run):
    rows = pd.read_csv(run / "compare.csv")
    return rows[rows.policy == "replicas_as_recorded"]


def _compare_gpu_run(tmp_path, bundle, *extra):
    _, usage = _extract_gpu(tmp_path, bundle)
    out = tmp_path / "run"
    _cli("compare", "--data", str(usage), "--out", str(out), "--workers", "1", *extra)
    return out


def test_replicas_as_recorded_costs_billed_gpu_nodes_and_counts_idle_gpu_hours(tmp_path):
    out = _compare_gpu_run(tmp_path, _idle_node_after_peak_bundle(tmp_path / "bundle"))
    row = _recorded(out).set_index("workload").loc["dev/ml/deployment/triton"]
    # node-a billed all 120 minutes, node-b from 21 until 75: 54 minutes.
    assert row.cost_per_year == pytest.approx((120 * _G5_XLARGE + 54 * _G5_2XLARGE) / 120 * 8760)
    # node-b's GPU is held by no serving replica in minutes 21 to 29 and 60 to 74.
    assert row.idle_gpu_hours == pytest.approx((9 + 15) / 60)


def _shared_nodes_bundle(path):
    """A deployment's two pods on 4-slot time-sliced g5.xlarge nodes, beside
    pods of other workloads. node-s holds a pod of the deployment and one of
    a statefulset throughout. node-p holds the deployment's second pod until
    it is deleted at 60, then from 70 a pod of another statefulset, deleted
    at 78; its NodeClaim goes at 80, and a new one takes the node's name
    from 83 for that statefulset."""
    owner = "ReplicaSet/triton-7d9f8c6b5"
    a1, a2 = "triton-7d9f8c6b5-aaaaa", "triton-7d9f8c6b5-bbbbb"

    def claim(name, node, created, deleting=None):
        return _nodeclaim(
            name,
            "gpu",
            "g5.xlarge",
            node=node,
            created=created,
            launched=created + 1,
            registered=created + 2,
            initialized=created + 3,
            deleting=deleting,
        )

    transitions = [
        *claim("gpu-s", "node-s", -10),
        *claim("gpu-p", "node-p", -10, deleting=80),
        *claim("gpu-q", "node-p", 82),
        *_pod(a1, owner, node="node-s", created=-10, scheduled=-7, ready=[(-4, "True")]),
        *_pod(a2, owner, node="node-p", created=-10, scheduled=-7, ready=[(-4, "True")], deleting=60),
        *_pod("embed-0", "StatefulSet/embed", node="node-s", created=-10, scheduled=-7, ready=[(-4, "True")]),
        *_pod(
            "rerank-0", "StatefulSet/rerank", node="node-p", created=65, scheduled=70, ready=[(72, "True")]
        ),
        *_pod("rerank-0", "StatefulSet/rerank", node="node-p", deleting=78),
        *_pod(
            "rerank-1", "StatefulSet/rerank", node="node-p", created=84, scheduled=85, ready=[(88, "True")]
        ),
    ]
    nodes = [
        _inventory("Node", "node-s", "g5.xlarge", 4, "gpu", node="node-s"),
        _inventory("Node", "node-p", "g5.xlarge", 4, "gpu", node="node-p"),
    ]
    triton = [*_triton(a1, [5] * 24, start=0), *_triton(a2, [5] * 12, start=0)]
    return _gpu_bundle(path, transitions, triton, nodes=nodes, nodepools=[_nodepool("gpu", 10)])


def test_a_shared_gpu_node_is_billed_to_each_workload_by_its_share(tmp_path):
    out = _compare_gpu_run(tmp_path, _shared_nodes_bundle(tmp_path / "bundle"))
    row = _recorded(out).set_index("workload").loc["dev/ml/deployment/triton"]
    # Half of node-s, the statefulset's pod holding the other half, for 120
    # minutes; all of node-p while its pod is there, 0 to 59, and while it
    # is empty after, 60 to 69, but none of it once the other statefulset's
    # pod is on it, nor of the NodeClaim that reused its name.
    assert row.cost_per_year == pytest.approx((60 + 70) * _G5_XLARGE / 120 * 8760)
    assert row.avg_gpu_nodes == pytest.approx((60 + 70) / 120)
    # Its share of the slots, 2 of node-s's 4 and all 4 of node-p's, less
    # the GPUs its serving pods hold: two until 60, then one.
    assert row.idle_gpu_hours == pytest.approx((2 * 120 + 4 * 70 - (2 * 60 + 60)) / 60)


def _price_file(path, prices):
    """A --gpu-prices file: cloud -> types -> on-demand $ an hour."""
    path.write_text(json.dumps({cloud: {"types": types} for cloud, types in prices.items()}))
    return path


def test_gpu_prices_override_the_bundled_price_of_an_instance_type(tmp_path):
    prices = _price_file(tmp_path / "prices.json", {"aws": {"g5.2xlarge": 2.5}})
    out = _compare_gpu_run(
        tmp_path, _idle_node_after_peak_bundle(tmp_path / "bundle"), "--gpu-prices", str(prices)
    )
    row = pd.read_csv(out / "compare.csv").iloc[0]
    assert row.cost_per_year == pytest.approx((120 * _G5_XLARGE + 54 * 2.5) / 120 * 8760)


def test_a_workload_on_an_unpriced_instance_type_is_skipped_with_the_reason(tmp_path):
    bundle = _idle_node_after_peak_bundle(tmp_path / "bundle", peak_type="x9gpu.xlarge")
    out = _compare_gpu_run(tmp_path, bundle)
    assert pd.read_csv(out / "compare_skipped.csv").values.tolist() == [
        ["dev/ml/deployment/triton", "no GPU price for instance type x9gpu.xlarge"]
    ]


def test_reserved_and_spot_nodes_are_priced_on_demand_and_counted(tmp_path):
    bundle = _idle_node_after_peak_bundle(tmp_path / "bundle", capacity_types=("reserved", "spot"))
    out = _compare_gpu_run(tmp_path, bundle)
    row = pd.read_csv(out / "compare.csv").iloc[0]
    assert row.cost_per_year == pytest.approx((120 * _G5_XLARGE + 54 * _G5_2XLARGE) / 120 * 8760)
    assert row.spot_or_reserved_nodes == 2
    md = (out / "compare.md").read_text()
    assert "| replicas_as_recorded | 1 | 0.0% | 0.0% | 1.25 | $13,590 | 0.4 |" in md
    assert "2 spot or reserved GPU nodes priced on-demand." in md


def test_a_gpu_source_is_scored_on_the_cloud_its_nodes_ran_on(tmp_path):
    out = _compare_gpu_run(tmp_path / "aws", _idle_node_after_peak_bundle(tmp_path / "aws" / "bundle"))
    assert _recorded(out).cloud.tolist() == ["aws"]

    prices = _price_file(tmp_path / "prices.json", {"gcp": {"g2-standard-4": 0.7, "g2-standard-8": 0.85}})
    bundle = _idle_node_after_peak_bundle(
        tmp_path / "gcp" / "bundle", base_type="g2-standard-4", peak_type="g2-standard-8"
    )
    rows = _recorded(_compare_gpu_run(tmp_path / "gcp", bundle, "--gpu-prices", str(prices)))
    assert rows.cloud.tolist() == ["gcp"]
    assert rows.cost_per_year.tolist() == pytest.approx([(120 * 0.7 + 54 * 0.85) / 120 * 8760])


def test_gpu_cost_and_idle_gpu_hours_leave_out_collection_gaps(tmp_path):
    bundle = _idle_node_after_peak_bundle(tmp_path / "bundle")
    _with_runs(bundle, _runs(120, errored={("triton", 70)}))
    row = pd.read_csv(_compare_gpu_run(tmp_path, bundle) / "compare.csv").iloc[0]
    # Minutes 65 to 69 are a gap, while node-b is billed and idle.
    assert row.cost_per_year == pytest.approx((115 * _G5_XLARGE + 49 * _G5_2XLARGE) / 115 * 8760)
    assert row.idle_gpu_hours == pytest.approx((9 + 10) / 60)


def test_gpu_prices_are_refused_on_a_cpu_source(tmp_path):
    _, cpu = _extracted(tmp_path)
    prices = _price_file(tmp_path / "prices.json", {"aws": {"g5.xlarge": 1.0}})
    with pytest.raises(SystemExit, match="--gpu-prices is for gpu workloads, not cpu"):
        _cli("compare", "--data", str(cpu), "--out", str(tmp_path / "run"), "--gpu-prices", str(prices))
    assert not (tmp_path / "run").exists()


def _fleet_bundle(path, claims=(), events=(), queue_ms=0.0, node_wait=3, first_scheduled=True):
    """A deployment asked for 10 inferences a second, 20 in minutes 40 to 59,
    on 1-GPU nodes from two pools: gpu-preferred (weight 50, g5.xlarge) and
    gpu-fallback (weight 10, g4dn.xlarge). Its first replica serves
    throughout on node-a. A second waits `node_wait` minutes for node-b,
    Initialized at 23, is scheduled there and Ready at 26, and is deleted at
    60; node-b goes 10 minutes later. Every recorded node took 1 minute to
    Launched and 3 to Initialized, and every pod 3 from PodScheduled to Ready
    (the first's PodScheduled is left out with `first_scheduled` false). Each
    request waits `queue_ms` in Triton's queue."""
    p1, p2 = "triton-7d9f8c6b5-aaaaa", "triton-7d9f8c6b5-bbbbb"
    owner = "ReplicaSet/triton-7d9f8c6b5"
    transitions = [
        *_nodeclaim(
            "gpu-a",
            "gpu-preferred",
            "g5.xlarge",
            node="node-a",
            created=-10,
            launched=-9,
            registered=-8,
            initialized=-7,
        ),
        *_nodeclaim(
            "gpu-b",
            "gpu-preferred",
            "g5.xlarge",
            node="node-b",
            created=20,
            launched=21,
            registered=22,
            initialized=23,
            deleting=71,
        ),
        *_pod(
            p1,
            owner,
            node="node-a",
            created=-10,
            scheduled=-7 if first_scheduled else None,
            ready=[(-4, "True")],
        ),
        *_pod(
            p2, owner, node="node-b", created=23 - node_wait, scheduled=23, ready=[(26, "True")], deleting=60
        ),
        *claims,
    ]
    nodes = [
        _inventory("Node", "node-a", "g5.xlarge", 1, "gpu-preferred", node="node-a"),
        _inventory("Node", "node-f", "g4dn.xlarge", 1, "gpu-fallback", node="node-f"),
    ]
    nodepools = [
        _nodepool("gpu-preferred", 50, ["g5.xlarge"]),
        _nodepool("gpu-fallback", 10, ["g4dn.xlarge"]),
    ]
    queued = queue_ms * 1000 * 10 * 300  # each interval's 3000 requests waiting queue_ms each
    triton = [
        *_counting(_triton(p1, [10] * 24, start=0), "queue_duration_us", [queued] * 24),
        *_counting(_triton(p2, [10] * 4, start=40), "queue_duration_us", [queued] * 4),
    ]
    return _gpu_bundle(path, transitions, triton, nodes=nodes, nodepools=nodepools, events=events)


def _simulated(tmp_path, bundle, *flags, runs=("run",)):
    """compare on the extracted bundle, hpa_inference at 100% of the
    per-replica throughput, once per run directory."""
    _, usage = _extract_gpu(tmp_path, bundle)
    for run in runs:
        argv = ["compare", "--data", str(usage), "--out", str(tmp_path / run), "--workers", "1"]
        _cli(*argv, "--hpa-target-utilization", "1", *flags)
    return [tmp_path / run for run in runs]


def _scores(run, policy="hpa_inference"):
    rows = pd.read_csv(run / "compare.csv")
    return rows[rows.policy == policy].set_index("workload").loc["dev/ml/deployment/triton"]


def _nodes(run, column="billed", instance_type="g5.xlarge"):
    """hpa_inference's nodes of one instance type billed (or serving) in each minute."""
    n = pd.read_parquet(run / "nodes" / "dev__ml__deployment__triton.parquet")
    n = n[(n.policy == "hpa_inference") & (n.instance_type == instance_type) & n[column]]
    minute = (n.timestamp - _T0) // pd.Timedelta(1, "min")
    return minute.value_counts().reindex(range(120), fill_value=0).tolist()


def test_hpa_inference_launches_a_node_and_removes_it_after_the_recorded_scale_down_delay(tmp_path):
    (run,) = _simulated(tmp_path, _fleet_bundle(tmp_path / "bundle"))
    # Demand doubles at 40, sampled at 45; a minute later the HPA asks for a
    # second replica, whose node is billed from 47 (Launched), takes it at 49
    # (Initialized) and serves from 52. Demand halves at 60, sampled at 65;
    # the HPA holds 2 until 71, then the node is empty and goes 10 minutes
    # later, the recorded delay.
    assert _nodes(run) == [1] * 47 + [2] * 34 + [1] * 39
    assert _nodes(run, "serving") == [1] * 52 + [2] * 19 + [1] * 49
    assert _scores(run).to_dict() == pytest.approx(
        {
            "policy": "hpa_inference",
            "days": 120 / 1440,
            "per_replica_throughput": 10.0,
            "queue_ms_per_request": 0.0,
            "unmet_demand_pct": 120 / 1400,
            "unmet_demand_at_peak_pct": 120 / 400,
            "underprovisioned_min": pytest.approx(float("nan"), nan_ok=True),
            "recovery_p50_min": pytest.approx(float("nan"), nan_ok=True),
            "recovery_p90_min": pytest.approx(float("nan"), nan_ok=True),
            "avg_replicas": (120 + 19) / 120,
            "cloud": "aws",
            "cost_per_year": (120 + 34) * _G5_XLARGE / 120 * 8760,
            "idle_gpu_hours": (34 - 19) / 60,
            "spot_or_reserved_nodes": 0,
            "short_of_capacity_min": 3,
            "insufficient_capacity_min": 0,
            "fallback_min": 0,
            "node_launches": 1,
            "avg_gpu_nodes": (120 + 34) / 120,
            "recorded_failures": pytest.approx(float("nan"), nan_ok=True),
        },
        nan_ok=True,
    )

    (shorter,) = _simulated(
        tmp_path, _fleet_bundle(tmp_path / "again"), "--node-scale-down-delay-min", "3", runs=("short",)
    )
    assert _nodes(shorter) == [1] * 47 + [2] * 27 + [1] * 46


def test_hpa_inference_sees_a_sample_only_once_it_is_taken(tmp_path):
    # The counter goes 0 -> 300 at minute 5: 1 inference a second over
    # minutes 0 to 4, two replicas' worth at 0.5 a replica. The HPA reads it
    # at 6, a minute after the sample, and its node is billed from 7.
    bundle = _fleet_bundle(tmp_path / "bundle")
    triton = _counting(_triton("triton-7d9f8c6b5-aaaaa", [1] * 24, start=0), "inference_count", [300] * 24)
    (bundle / "gpu" / "gpu_triton_samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in triton))
    (run,) = _simulated(tmp_path, bundle, "--per-replica-throughput", "0.5")
    assert _nodes(run)[:10] == [1] * 7 + [2] * 3


def _refused(name, pool, first, last):
    """A NodeClaim of `pool` that never launched, and the InsufficientCapacityError
    Events Karpenter recorded for it once a minute from `first` to `last`."""
    claim = _nodeclaim(name, pool, created=first, deleting=last + 1)
    message = "Failed to launch node claim, insufficient capacity"
    return claim, _event(
        "InsufficientCapacityError", "NodeClaim", name, message, last - first + 1, first, last
    )


def test_hpa_inference_falls_back_to_the_lower_weight_pool_in_a_recorded_capacity_error_streak(tmp_path):
    preferred, preferred_ice = _refused("gpu-p-refused", "gpu-preferred", 40, 59)
    fallback, fallback_ice = _refused("gpu-f-refused", "gpu-fallback", 40, 44)
    bundle = _fleet_bundle(tmp_path / "bundle", [*preferred, *fallback], [preferred_ice, fallback_ice])
    (run,) = _simulated(tmp_path, bundle)
    # Asked for at 46, the second replica is refused on the preferred pool
    # and launches on the fallback pool, whose refusals don't count: the
    # deployment never ran on it. Its node is billed from 47 and takes the
    # replica at 49, which serves from 52 until the HPA drops it at 71; the
    # node goes 10 minutes later.
    assert _nodes(run, instance_type="g4dn.xlarge") == [0] * 47 + [1] * 34 + [0] * 39
    assert _nodes(run, "serving", instance_type="g4dn.xlarge") == [0] * 52 + [1] * 19 + [0] * 49
    row = _scores(run)
    assert row.short_of_capacity_min == 3
    assert row.insufficient_capacity_min == 1
    assert row.fallback_min == 19
    assert row.node_launches == 1


def test_capacity_errors_count_only_on_the_node_pools_the_workload_uses(tmp_path):
    # While the second replica waits for node-b, 20 to 22, launches are
    # refused on the fallback pool, which the deployment never ran on, and on
    # a NodeClaim the export has no rows of.
    other, other_ice = _refused("gpu-f-refused", "gpu-fallback", 15, 30)
    _, unknown_ice = _refused("cpu-refused", "default", 15, 30)
    (run,) = _simulated(tmp_path, _fleet_bundle(tmp_path / "bundle", other, [other_ice, unknown_ice]))
    usage = pd.read_parquet(tmp_path / "data" / "usage" / "gpu-collector.parquet")
    assert not [c for c in usage.columns if c.startswith("recorded_insufficient_capacity/")]
    recorded = _scores(run, "replicas_as_recorded")
    assert (recorded.short_of_capacity_min, recorded.insufficient_capacity_min) == (3, 0)


def _lead_time_spread_bundle(path):
    """_fleet_bundle with five more g5.xlarge NodeClaims, Initialized 2, 3, 4,
    5 and 6 minutes after creation, and a g4dn.xlarge one after 40."""
    claims = [
        *(
            row
            for k in range(2, 7)
            for row in _nodeclaim(
                f"gpu-p{k}", "gpu-preferred", "g5.xlarge", created=80, launched=81, initialized=80 + k
            )
        ),
        *_nodeclaim("gpu-f1", "gpu-fallback", "g4dn.xlarge", created=80, launched=81, initialized=120),
    ]
    return _fleet_bundle(path, claims)


def test_hpa_inference_draws_lead_times_from_the_recorded_spread_and_repeats_with_its_seed(tmp_path):
    first, again = _simulated(tmp_path, _lead_time_spread_bundle(tmp_path / "bundle"), runs=("a", "b"))
    # One launch, at 41: its replica is pending until the node is Initialized,
    # drawn from the seven g5.xlarge NodeClaims, 2 to 6 minutes.
    assert 2 <= _scores(first).short_of_capacity_min <= 6
    assert (first / "compare.csv").read_text() == (again / "compare.csv").read_text()
    name = "nodes/dev__ml__deployment__triton.parquet"
    pd.testing.assert_frame_equal(pd.read_parquet(first / name), pd.read_parquet(again / name))


def test_per_replica_throughput_sets_the_replicas_demand_needs_and_queue_time_is_reported_beside_it(tmp_path):
    bundle = _fleet_bundle(tmp_path / "bundle", queue_ms=2.5)
    (estimated,) = _simulated(tmp_path, bundle, runs=("estimated",))
    (given,) = _simulated(tmp_path, bundle, "--per-replica-throughput", "5", runs=("given",))
    per_workload = tmp_path / "throughput.csv"
    per_workload.write_text("workload,per_replica_throughput\ndev/ml/deployment/triton,20\n")
    flags = "--per-replica-throughput", "5", "--per-replica-throughput-file", str(per_workload)
    (filed,) = _simulated(tmp_path, bundle, *flags, runs=("filed",))

    for run, throughput, launches in ((estimated, 10, 1), (given, 5, 3), (filed, 20, 0)):
        for policy in ("replicas_as_recorded", "hpa_inference"):
            row = _scores(run, policy)
            assert (row.per_replica_throughput, row.queue_ms_per_request) == (throughput, 2.5)
        # At 5 a second a replica, 2 replicas from the start and 4 in the peak;
        # at 20 one serves throughout.
        assert _scores(run).node_launches == launches
    assert _scores(filed).avg_replicas == 1.0


def test_hpa_inference_needs_a_recorded_gpu_fleet_and_policies_are_checked(tmp_path):
    _, usage = _extract_gpu(tmp_path, _rollout_bundle(tmp_path / "bundle"))
    out = tmp_path / "run"
    argv = ["compare", "--data", str(usage), "--out", str(out), "--workers", "1"]
    with pytest.raises(SystemExit, match="unknown GPU policy hpa"):
        _cli(*argv, "--policies", "hpa")
    _cli(*argv)
    assert set(pd.read_csv(out / "compare.csv").policy) == {"replicas_as_recorded"}
    assert not (out / "nodes").exists()
    assert (
        "hpa_inference not simulated for 2 workloads without a recorded GPU fleet"
        in (out / "compare.md").read_text()
    )


def test_a_pod_start_runs_from_scheduling_so_a_wait_for_a_node_counts_once(tmp_path):
    # The second recorded replica waited 13 minutes for its node: 16 from
    # created to Ready, 3 from PodScheduled.
    (run,) = _simulated(tmp_path, _fleet_bundle(tmp_path / "bundle", node_wait=13))
    fleet = json.loads((tmp_path / "data" / "fleet" / "gpu-collector.json").read_text())
    assert [s["seconds"] for s in fleet["pod_start_s"]] == [180, 180]
    # The simulated replica serves 3 minutes after its node is Initialized at 49.
    assert _nodes(run, "serving") == [1] * 52 + [2] * 19 + [1] * 49

    _extract_gpu(
        tmp_path / "unscheduled", _fleet_bundle(tmp_path / "unscheduled" / "bundle", first_scheduled=False)
    )
    fleet = json.loads((tmp_path / "unscheduled" / "data" / "fleet" / "gpu-collector.json").read_text())
    assert [s["seconds"] for s in fleet["pod_start_s"]] == [360, 180]  # created to Ready without PodScheduled


def _spike_above_capacity_bundle(path):
    """A deployment's first replica serves 10 inferences a second on node-a
    throughout; demand is 20 in minutes 30 to 59 and 80 to 109. Each time the
    preferred pool refuses launches (30 to 39, 80 to 89), so a second replica
    waits for a fallback node and is Ready at 40, then at 100; it is deleted
    at 60, then at 110, and its node 10 minutes later. Every node takes 1
    minute to Launched and 3 to Initialized, every pod 3 from PodScheduled to
    Ready. In the minutes the first replica is asked for 20, each request
    waits 500 ms in the queue."""
    owner = "ReplicaSet/triton-7d9f8c6b5"
    p1, p2, p3 = (f"triton-7d9f8c6b5-{s}" for s in ("aaaaa", "bbbbb", "ccccc"))

    def claim(name, pool, itype, node, created, deleting=None):
        return _nodeclaim(
            name,
            pool,
            itype,
            node=node,
            created=created,
            launched=created + 1,
            registered=created + 2,
            initialized=created + 3,
            deleting=deleting,
        )

    refused_1, ice_1 = _refused("gpu-p-refused-1", "gpu-preferred", 30, 39)
    refused_2, ice_2 = _refused("gpu-p-refused-2", "gpu-preferred", 80, 89)
    transitions = [
        *claim("gpu-a", "gpu-preferred", "g5.xlarge", "node-a", -10),
        *claim("gpu-f1", "gpu-fallback", "g4dn.xlarge", "node-f1", 34, deleting=70),
        *claim("gpu-f2", "gpu-fallback", "g4dn.xlarge", "node-f2", 94, deleting=120),
        *refused_1,
        *refused_2,
        *_pod(p1, owner, node="node-a", created=-10, scheduled=-7, ready=[(-4, "True")]),
        *_pod(p2, owner, node="node-f1", created=30, scheduled=37, ready=[(40, "True")], deleting=60),
        *_pod(p3, owner, node="node-f2", created=80, scheduled=97, ready=[(100, "True")], deleting=110),
    ]
    nodes = [
        _inventory("Node", "node-a", "g5.xlarge", 1, "gpu-preferred", node="node-a"),
        _inventory("Node", "node-f1", "g4dn.xlarge", 1, "gpu-fallback", node="node-f1", started=36),
        _inventory("Node", "node-f2", "g4dn.xlarge", 1, "gpu-fallback", node="node-f2", started=96),
    ]
    nodepools = [
        _nodepool("gpu-preferred", 50, ["g5.xlarge"]),
        _nodepool("gpu-fallback", 10, ["g4dn.xlarge"]),
    ]
    first = [10] * 6 + [20] * 2 + [10] * 8 + [20] * 4 + [10] * 4
    queued = [500 * 1000 * 20 * 300 if rate == 20 else 0 for rate in first]
    triton = [
        *_counting(_triton(p1, first, start=0), "queue_duration_us", queued),
        *_triton(p2, [10] * 4, start=40),
        *_triton(p3, [10] * 2, start=100),
    ]
    return _gpu_bundle(path, transitions, triton, nodes=nodes, nodepools=nodepools, events=[ice_1, ice_2])


def test_recovery_runs_from_the_first_unserved_minute_after_a_capacity_error_to_full_demand(tmp_path):
    bundle = _spike_above_capacity_bundle(tmp_path / "bundle")
    (run,) = _simulated(tmp_path, bundle, "--per-replica-throughput", "10")
    # As recorded: unserved from 30, when the preferred pool first refused,
    # until the second replica serves at 40; then from 80 until 100.
    recorded = _scores(run, "replicas_as_recorded")
    assert (recorded.recovery_p50_min, recorded.recovery_p90_min) == (15, 19)
    # hpa_inference asks for a second replica at 36 and at 86, a minute after
    # the samples that show the spikes, is refused on the preferred pool both
    # times and serves from the fallback pool 6 minutes later (1 to Launched,
    # 3 to Initialized, 3 to Ready, less the minute it launched).
    hpa = _scores(run)
    assert (hpa.recovery_p50_min, hpa.recovery_p90_min) == (6, 6)


_G4DN_XLARGE = 0.526


def test_gpu_summary_gives_each_policy_against_replicas_as_recorded(tmp_path):
    bundle = _spike_above_capacity_bundle(tmp_path / "bundle")
    (run,) = _simulated(tmp_path, bundle, "--per-replica-throughput", "10")
    # node-a throughout; as recorded, fallback nodes billed 35 to 69 and 95 to
    # 119; under hpa_inference, 37 to 79 and 87 to 119, each kept 9 minutes
    # empty, as the cluster kept node-f1 after its pod's deleted row at 61.
    recorded = (120 * _G5_XLARGE + 60 * _G4DN_XLARGE) / 120 * 8760
    hpa = (120 * _G5_XLARGE + 76 * _G4DN_XLARGE) / 120 * 8760
    assert (round(recorded), round(hpa), f"{hpa / recorded - 1:+.1%}") == (11116, 11731, "+5.5%")
    md = (run / "compare.md").read_text()
    # Unmet: 10 a second in minutes 30 to 39 and 80 to 99 as recorded, 30 to
    # 41 and 80 to 91 under hpa_inference, of 1800 (1200 in the peak minutes).
    # Pending: 30 to 36 and 80 to 96 as recorded; 36 to 38 and 86 to 88 under
    # hpa_inference, whose second replica serves on the fallback pool for 29
    # minutes, then 28 to the end.
    assert (
        "| policy | workloads | unmet demand | unmet demand at peak | avg replicas | cost per year "
        "| idle GPU-hours | cost vs replicas_as_recorded | short of capacity min | fallback min "
        "| recovery p50 min | recovery p90 min |"
    ) in md
    assert (
        "| replicas_as_recorded | 1 | 16.7% | 25.0% | 1.25 | $11,116 | 0.5 | +0.0% | 24 | 30 | 15 | 19 |"
        in md
    )
    assert "| hpa_inference | 1 | 13.3% | 20.0% | 1.48 | $11,731 | 0.3 | +5.5% | 6 | 57 | 6 | 6 |" in md
    # Per workload, the throughput assumed, the recorded queue time per
    # request (500 ms for 36000 of the 108000 requests) and the minutes
    # flagged under-provisioned beside unmet demand.
    assert (
        "| workload | policy | unmet demand | unmet demand at peak | underprovisioned min "
        "| per-replica throughput | queue ms per request | short of capacity min | fallback min "
        "| idle GPU-hours | cost per year | cost vs replicas_as_recorded | recovery p50 min | recovery p90 min |"
    ) in md
    assert (
        "| dev/ml/deployment/triton | replicas_as_recorded | 16.7% | 25.0% | 30 | 10.0 | 166.7 | 24 | 30 "
        "| 0.5 | $11,116 | +0.0% | 15 | 19 |"
    ) in md
    assert (
        "| dev/ml/deployment/triton | hpa_inference | 13.3% | 20.0% |  | 10.0 | 166.7 | 6 | 57 "
        "| 0.3 | $11,731 | +5.5% | 6 | 6 |"
    ) in md
    assert "inference_count is served demand" in md

    other = tmp_path / "other"
    _cli(
        "compare",
        "--data",
        json.loads((run / "compare.json").read_text())["source"],
        "--out",
        str(other),
        "--workers",
        "1",
        "--policies",
        "replicas_as_recorded",
    )
    report = tmp_path / "report.md"
    _cli("report", str(run), str(other), "--out", str(report))
    md = report.read_text()
    assert (
        md.count("| hpa_inference | 1 | 13.3% | 20.0% | 1.48 | $11,731 | 0.3 | +5.5% | 6 | 57 | 6 | 6 |") == 1
    )
    assert md.count("### Per workload") == 2


def test_gpu_compare_json_carries_the_summary_figures(tmp_path):
    bundle = _spike_above_capacity_bundle(tmp_path / "bundle")
    (run,) = _simulated(tmp_path, bundle, "--per-replica-throughput", "10")
    settings = json.loads((run / "compare.json").read_text())
    assert settings["policies"] == ["replicas_as_recorded", "hpa_inference"]
    recorded = (120 * _G5_XLARGE + 60 * _G4DN_XLARGE) / 120 * 8760
    hpa = (120 * _G5_XLARGE + 76 * _G4DN_XLARGE) / 120 * 8760
    by_policy = {
        "replicas_as_recorded": {
            "workloads": 1,
            "unmet_demand_pct": 300 / 1800,
            "unmet_demand_at_peak_pct": 300 / 1200,
            "avg_replicas": 150 / 120,
            "cost_per_year": recorded,
            "idle_gpu_hours": 30 / 60,
            "cost_vs_replicas_as_recorded": 0.0,
            "short_of_capacity_min": 24,
            "fallback_min": 30,
            "recovery_p50_min": 15.0,
            "recovery_p90_min": 19.0,
        },
        "hpa_inference": {
            "workloads": 1,
            "unmet_demand_pct": 240 / 1800,
            "unmet_demand_at_peak_pct": 240 / 1200,
            "avg_replicas": 177 / 120,
            "cost_per_year": hpa,
            "idle_gpu_hours": 19 / 60,
            "cost_vs_replicas_as_recorded": hpa / recorded - 1,
            "short_of_capacity_min": 6,
            "fallback_min": 57,
            "recovery_p50_min": 6.0,
            "recovery_p90_min": 6.0,
        },
    }
    summary = settings["summary"]
    assert [p.pop("policy") for p in summary["policies"]] == list(by_policy)
    assert summary["policies"] == [pytest.approx(p) for p in by_policy.values()]
    workload = {"workload": "dev/ml/deployment/triton", "per_replica_throughput": 10.0}
    workload["queue_ms_per_request"] = pytest.approx(18_000_000 / 108_000)
    per_workload = [
        workload
        | {"policy": p, "underprovisioned_min": under}
        | {k: pytest.approx(v) for k, v in by_policy[p].items() if k not in ("workloads", "avg_replicas")}
        for p, under in (("replicas_as_recorded", 30), ("hpa_inference", None))
    ]
    assert summary["workloads"] == per_workload

    report = tmp_path / "report.md"
    _cli("report", str(run), str(run), "--out", str(report))
    assert (
        report.read_text().count("| hpa_inference | 1 | 13.3% | 20.0% | 1.48 | $11,731 | 0.3 | +5.5% |") == 2
    )


def test_cpu_compare_json_keeps_its_settings_only(tmp_path):
    _, cpu = _extracted(tmp_path)
    out = tmp_path / "run"
    _cli("compare", "--data", str(cpu), "--out", str(out), "--baselines-only", "--workers", "1")
    assert sorted(json.loads((out / "compare.json").read_text())) == [
        "baselines_only",
        "observe_days",
        "scenario",
        "source",
        "tune_days",
        "tuning_rule",
    ]


# --- GPU forecasts and the thoras policy --------------------------------------


def _forecast_gpu(usage, out, *flags):
    spec = f"{__name__}:fake_forecaster"
    _cli("forecast", "--data", str(usage), "--out", str(out), "--forecaster", spec, "--workers", "1", *flags)


def test_forecast_stores_gpu_demand_forecasts_per_forecast_blocks_with_the_forecaster_version(tmp_path):
    _, usage = _extract_gpu(tmp_path, _fleet_bundle(tmp_path / "bundle"))
    out = tmp_path / "run"
    _forecast_gpu(usage, out, "--horizon-min", "15,30,60", "--version", "fake-1", "--modes", "balanced")
    stored = sorted(p.name for p in (out / "forecasts").glob("*.parquet"))
    assert stored == [
        "dev__ml__deployment__triton.balanced.15m.parquet",
        "dev__ml__deployment__triton.balanced.30m.parquet",
        "dev__ml__deployment__triton.balanced.60m.parquet",
    ]
    for blocks in (15, 30, 60):
        path = out / "forecasts" / f"dev__ml__deployment__triton.balanced.{blocks}m"
        df = pd.read_parquet(f"{path}.parquet")
        assert set(df.metric) == {"demand"}
        assert df.timestamp.tolist() == list(pd.date_range(_T0, periods=8, freq="15min"))
        meta = json.loads(Path(f"{path}.json").read_text())
        assert (meta["forecaster_version"], meta["horizon_min"], meta["every_min"]) == ("fake-1", blocks, 15)


def test_gpu_forecasts_from_another_forecaster_version_are_refused(tmp_path):
    _, usage = _extract_gpu(tmp_path, _fleet_bundle(tmp_path / "bundle"))
    out = tmp_path / "run"
    _forecast_gpu(usage, out, "--horizon-min", "15", "--version", "fake-1")
    with pytest.raises(SystemExit, match="holds forecasts from forecaster version fake-1, not fake-2"):
        _forecast_gpu(usage, out, "--horizon-min", "30", "--version", "fake-2")
    assert sorted(p.name for p in (out / "forecasts").glob("*.parquet")) == [
        "dev__ml__deployment__triton.assurance_optimized.15m.parquet",
        "dev__ml__deployment__triton.balanced.15m.parquet",
    ]
    other = tmp_path / "other"
    _forecast_gpu(usage, other, "--horizon-min", "15", "--version", "fake-2", "--modes", "balanced")
    (out / "forecasts" / "dev__ml__deployment__triton.balanced.15m.json").write_bytes(
        (other / "forecasts" / "dev__ml__deployment__triton.balanced.15m.json").read_bytes()
    )
    with pytest.raises(SystemExit, match=r"different forecaster versions \(fake-1, fake-2\)"):
        _cli("compare", "--data", str(usage), "--out", str(out), "--workers", "1")


def test_scenario_on_a_gpu_source_is_refused(tmp_path):
    _, usage = _extract_gpu(tmp_path, _fleet_bundle(tmp_path / "bundle"))
    out = tmp_path / "run"
    with pytest.raises(SystemExit, match="--scenario is for cpu workloads, not gpu"):
        _cli("compare", "--data", str(usage), "--out", str(out), "--scenario", "spikes", "--workers", "1")
    with pytest.raises(SystemExit, match="--scenario is for cpu workloads, not gpu"):
        _forecast_gpu(usage, out, "--scenario", "spikes")
    assert not out.exists()


def test_thoras_on_a_gpu_source_without_forecasts_is_refused_unless_baselines_only(tmp_path):
    _, usage = _extract_gpu(tmp_path, _fleet_bundle(tmp_path / "bundle"))
    out = tmp_path / "run"
    argv = ["compare", "--data", str(usage), "--out", str(out), "--workers", "1"]
    with pytest.raises(SystemExit, match=f"thoras needs forecasts in {out}; run forecast first"):
        _cli(*argv, "--policies", "replicas_as_recorded,thoras")
    assert not out.exists()
    _cli(*argv, "--baselines-only")
    assert set(pd.read_csv(out / "compare.csv").policy) == {"replicas_as_recorded", "hpa_inference"}


def peak_forecaster(series, metric, mode, schedule, horizon_min, every_min):
    """Knows the future: each forecast is the true peak over its horizon."""
    target = series.target.to_numpy()
    at = range(0, len(target), every_min)
    pred = [float(target[i : i + horizon_min].max()) for i in at]
    return pd.DataFrame(
        {"timestamp": series.index[list(at)], "prediction": pred, "buffered": pred, "actual": pred}
    )


def _thoras(tmp_path, *flags, blocks="30", run="run"):
    """compare on _fleet_bundle with peak forecasts every 15 minutes over
    `blocks` minutes, the HPA under Thoras at 100% of the per-replica throughput."""
    if not (tmp_path / "data").exists():
        _extract_gpu(tmp_path, _fleet_bundle(tmp_path / "bundle"))
    usage = tmp_path / "data" / "usage" / "gpu-collector.parquet"
    out = tmp_path / run
    spec = f"{__name__}:peak_forecaster"
    _cli(
        "forecast",
        "--data",
        str(usage),
        "--out",
        str(out),
        "--forecaster",
        spec,
        "--workers",
        "1",
        "--horizon-min",
        "15,30",
        "--version",
        "peak-1",
    )
    _cli(
        "compare",
        "--data",
        str(usage),
        "--out",
        str(out),
        "--workers",
        "1",
        "--hpa-target-utilization",
        "1",
        "--thoras-forecast-blocks",
        f"{blocks}m",
        *flags,
    )
    return out


def _thoras_nodes(run):
    n = pd.read_parquet(run / "nodes" / "dev__ml__deployment__triton.parquet")
    n = n[(n.policy == "thoras") & n.billed]
    minute = (n.timestamp - _T0) // pd.Timedelta(1, "min")
    return minute.value_counts().reindex(range(120), fill_value=0).tolist()


def test_thoras_requests_a_node_ahead_of_a_demand_spike_its_forecast_blocks_can_see(tmp_path):
    run = _thoras(tmp_path)
    assert set(pd.read_csv(run / "compare.csv").policy) == {"replicas_as_recorded", "hpa_inference", "thoras"}
    # The forecast made at 15 sees the spike at 40 and applies at 20, a
    # resolution later: a node is launched at 20, billed from 21, takes the
    # replica at 23, which serves from 26. The forecast applied at 65 drops
    # to one replica when the HPA next writes, at 71, having seen the spike
    # end in the sample at 65; the node goes 10 minutes later.
    assert _thoras_nodes(run) == [1] * 21 + [2] * 60 + [1] * 39
    row = _scores(run, "thoras")
    assert (row.unmet_demand_pct, row.unmet_demand_at_peak_pct) == (0.0, 0.0)
    assert (row.node_launches, row.short_of_capacity_min) == (1, 3)
    assert row.avg_replicas == pytest.approx((120 + 45) / 120)
    settings = json.loads((run / "compare.json").read_text())
    assert settings["forecaster_version"] == "peak-1"


def test_thoras_with_shorter_forecast_blocks_sees_the_spike_later_and_misses_its_first_minute(tmp_path):
    row = _scores(_thoras(tmp_path, blocks="15"), "thoras")
    # Forecast at 30, applied at 35: the replica serves from 41.
    assert row.unmet_demand_pct == pytest.approx(10 / 1400)
    assert row.unmet_demand_at_peak_pct == pytest.approx(10 / 400)


def test_thoras_replica_bounds_multiple_of_and_scaling_behavior_change_its_replicas(tmp_path):
    def run(name, *flags):
        r = _thoras(tmp_path, *flags, run=name)
        return _thoras_nodes(r), _scores(r, "thoras")

    # minReplicas 2 applies from the first suggestion that moves the
    # replicas, at 20, and holds the HPA's own minimum of 1 off at 71.
    nodes, _ = run("min", "--thoras-min-replicas", "2")
    assert nodes == [1] * 21 + [2] * 99
    # maxReplicas 1 caps the HPA too: the spike goes unserved.
    nodes, row = run("max", "--thoras-max-replicas", "1")
    assert nodes == [1] * 120
    assert row.unmet_demand_pct == pytest.approx(200 / 1400)
    # multipleOf 3 rounds the suggestion of 2 up to 3, and the HPA's 1 too.
    nodes, row = run("multiple", "--thoras-multiple-of", "3")
    assert nodes == [1] * 21 + [3] * 99
    assert row.node_launches == 2
    # A scale-up threshold of 150% skips the suggestion of 2 replicas from
    # 1, so the HPA scales up at 46 as hpa_inference does.
    _, row = run("up", "--thoras-scale-up-percent", "150")
    assert row.unmet_demand_pct == pytest.approx(120 / 1400)
    # The operator never applies a scale-down, so its threshold changes nothing.
    default, down = tmp_path / "default", tmp_path / "down"
    _thoras(tmp_path, run="default")
    _thoras(tmp_path, "--thoras-scale-down-percent", "50", run="down")
    assert (default / "compare.csv").read_text() == (down / "compare.csv").read_text()


def test_thoras_raises_the_forecast_by_its_buffer_percentage(tmp_path):
    # 10 inferences a second raised 10% needs a second replica from the first
    # forecast, applied at 5, and the spike's 20 a third from 20 until the
    # HPA's scale-down at 65 takes the suggestion of 2 applied then.
    nodes = _thoras_nodes(_thoras(tmp_path, "--thoras-forecast-buffer-percentage", "10%"))
    assert nodes == [1] * 6 + [2] * 15 + [3] * 54 + [2] * 45


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_gpu_extract_and_compare_give_timedeltas_a_unit(tmp_path):
    bundle = _with_runs(_fleet_bundle(tmp_path / "bundle"), _runs(120, errored={("triton", 70)}))
    _extract_gpu(tmp_path, bundle)
    assert set(pd.read_csv(_thoras(tmp_path) / "compare.csv").policy) == {
        "replicas_as_recorded",
        "hpa_inference",
        "thoras",
    }


def test_thoras_skips_a_workload_without_forecasts_at_its_forecast_blocks(tmp_path):
    run = _thoras(tmp_path, blocks="60")
    assert pd.read_csv(run / "compare_skipped.csv").values.tolist() == [
        ["dev/ml/deployment/triton", "no balanced forecast at forecast_blocks 60m"]
    ]


# --- GPU tuning ---------------------------------------------------------------


def _hourly_spikes_bundle(path, spike=20, serving=6):
    """Six hours of a deployment asked for 10 inferences a second, `spike` in
    minutes 40 to 59 of each hour, on two replicas the cluster ran
    throughout, each on its own 1-GPU g5.xlarge node. Every recorded node
    took 1 minute to Launched, 3 to Initialized and `serving` to its pod
    turning Ready (Serving), every pod 3 from PodScheduled to Ready."""
    owner = "ReplicaSet/triton-7d9f8c6b5"
    pods = ("triton-7d9f8c6b5-aaaaa", "triton-7d9f8c6b5-bbbbb")
    transitions, nodes, triton = [], [], []
    per_pod = [spike / 2 if k % 12 >= 8 else 5 for k in range(72)]
    for pod, node in zip(pods, ("node-a", "node-b")):
        transitions += _nodeclaim(
            f"gpu-{node}",
            "gpu-preferred",
            "g5.xlarge",
            node=node,
            created=-4 - serving,
            launched=-3 - serving,
            registered=-2 - serving,
            initialized=-1 - serving,
        )
        transitions += _pod(pod, owner, node=node, created=-4 - serving, scheduled=-7, ready=[(-4, "True")])
        nodes.append(_inventory("Node", node, "g5.xlarge", 1, "gpu-preferred", node=node))
        triton += _triton(pod, per_pod, start=0)
    nodepools = [_nodepool("gpu-preferred", 50, ["g5.xlarge"])]
    return _gpu_bundle(path, transitions, triton, minutes=360, nodes=nodes, nodepools=nodepools)


def _tuned(tmp_path, *flags, spike=20, serving=6):
    """compare --tune-days 0.125 (the first three hours) on
    _hourly_spikes_bundle, with peak forecasts over 15 and 30 minutes made
    every 15, and empty GPU nodes kept 10 minutes."""
    _, usage = _extract_gpu(tmp_path, _hourly_spikes_bundle(tmp_path / "bundle", spike, serving))
    out = tmp_path / "run"
    spec = f"{__name__}:peak_forecaster"
    common = ["--data", str(usage), "--out", str(out), "--workers", "1"]
    _cli("forecast", *common, "--forecaster", spec, "--horizon-min", "15,30", "--version", "peak-1")
    _cli("compare", *common, "--tune-days", "0.125", "--node-scale-down-delay-min", "10", *flags)
    return out


_PICKS = [
    "mode",
    "forecast_blocks",
    "forecast_interval",
    "forecast_buffer_percentage",
    "min_replicas",
    "hpa_target_per_replica",
]


def test_gpu_tuning_picks_each_profiles_settings_on_the_observed_hours_and_scores_the_rest(tmp_path):
    run = _tuned(tmp_path)
    rows = pd.read_csv(run / "compare.csv").set_index("policy")
    assert list(rows.index) == [
        "replicas_as_recorded",
        "hpa_inference",
        "thoras",
        "thoras_reliability",
        "thoras_balanced",
        "thoras_savings",
    ]
    assert set(rows.days) == {180 / 1440}
    # Over the observed hours, the HPA at 100% of the per-replica throughput
    # with no buffer keeps a second replica only for the spike: it sees each
    # spike end in the sample at 65 and drops the replica at 71. A forecast
    # over 30 minutes made at 15 asks for it again at 20, while its node,
    # kept 10 minutes empty, is still there, so it costs as much as
    # minReplicas 2, the replicas the cluster ran, which the first of the
    # cheapest that miss nothing takes, at forecasts over 15 minutes. Over 15
    # minutes, or made every 30, a forecast is made at 30 and serves from 41,
    # leaving 10 of the 2400 inferences a second asked for unmet in each of
    # three spikes (1.25%), within the savings profile's 2% only, and its node
    # goes between spikes. Both modes forecast alike.
    picks = rows.loc[["thoras_reliability", "thoras_balanced", "thoras_savings"], _PICKS]
    assert picks.reset_index().values.tolist() == [
        ["thoras_reliability", "balanced", "15m", "15m", "0%", 2, 10.0],
        ["thoras_balanced", "balanced", "15m", "15m", "0%", 2, 10.0],
        ["thoras_savings", "balanced", "15m", "15m", "0%", 1, 10.0],
    ]
    # Scored on the last three hours: at 15 minutes and minReplicas 1 the
    # second node is billed from 36 to 80 of each hour, so for 135 of the 180
    # minutes, beside node-a throughout; at minReplicas 2 and as recorded,
    # two nodes throughout.
    hour = _G5_XLARGE * 8760 / 180
    assert rows.loc["replicas_as_recorded", "cost_per_year"] == pytest.approx(360 * hour)
    assert rows.loc["thoras_reliability", "cost_per_year"] == pytest.approx(360 * hour)
    assert rows.loc["thoras_balanced", "cost_per_year"] == pytest.approx(360 * hour)
    assert rows.loc["thoras_savings", "cost_per_year"] == pytest.approx(315 * hour)
    assert rows.loc["thoras_reliability", "unmet_demand_pct"] == 0.0
    assert rows.loc["thoras_savings", "unmet_demand_pct"] == pytest.approx(30 / 2400)
    assert rows.loc["thoras_savings", "unmet_demand_at_peak_pct"] == pytest.approx(30 / 1200)


def test_gpu_tuning_writes_each_profiles_settings_at_the_ast_paths_with_their_forecaster(tmp_path):
    run = _tuned(tmp_path, "--thoras-group", "triton-pool")
    config = json.loads((run / "tuning" / "dev__ml__deployment__triton.json").read_text())
    assert config["workload"] == "dev/ml/deployment/triton"
    assert list(config["profiles"]) == ["reliability", "balanced", "savings"]
    assert config["profiles"]["reliability"] == {
        "profile": "reliability",
        "forecaster": f"{__name__}:peak_forecaster",
        "forecaster_version": "peak-1",
        "spec": {
            "horizontal": {
                "mode": "autonomous",
                "minReplicas": 2,
                "model": {
                    "mode": "balanced",
                    "forecast_blocks": "15m",
                    "forecast_interval": "15m",
                    "forecast_buffer_percentage": "0%",
                    "group": "triton-pool",
                },
            }
        },
        "hpa": {
            "metric": "inference rate per replica",
            "target": {"type": "AverageValue", "averageValue": "10"},
            "target_utilization": 1.0,
            "per_replica_throughput": 10.0,
        },
    }
    assert config["profiles"]["balanced"]["spec"]["horizontal"]["minReplicas"] == 2


def test_gpu_tuning_with_no_candidate_within_the_limit_takes_the_cheapest_that_misses_least(tmp_path):
    run = _tuned(tmp_path, "--thoras-max-replicas", "2", "--per-replica-throughput", "10", spike=30)
    rows = pd.read_csv(run / "compare.csv").set_index("policy")
    # maxReplicas 2 serves 20 of the 30 asked for in each spike, so every
    # candidate leaves at least 600 of the 3000 observed unmet (20%), over
    # every profile's limit. Those that serve 2 replicas from the start of
    # each spike miss that least. Each keeps two nodes throughout, as a node
    # kept 10 minutes empty after a spike is still there for the next
    # request; the first of them holds two replicas from an HPA target of 9
    # a replica. The savings profile no longer takes the cheaper 15 minutes
    # at a target of 10, which serves a minute late.
    picks = rows.loc[["thoras_reliability", "thoras_balanced", "thoras_savings"], _PICKS]
    assert picks.values.tolist() == [["balanced", "15m", "15m", "0%", 1, 9.0]] * 3
    assert rows.loc["thoras_savings", "unmet_demand_pct"] == pytest.approx(600 / 3000)
    config = json.loads((run / "tuning" / "dev__ml__deployment__triton.json").read_text())
    assert config["profiles"]["savings"]["spec"]["horizontal"]["maxReplicas"] == 2


def test_gpu_summary_gives_the_savings_of_each_tuned_profile_against_replicas_as_recorded(tmp_path):
    run = _tuned(tmp_path)
    md = (run / "compare.md").read_text()
    # The costs of test_gpu_tuning_picks_each_profiles_settings_on_the_observed_hours_and_scores_the_rest:
    # 360, 360 and 315 node-minutes of the 360 recorded in the last three hours.
    assert (
        "## Savings estimate\n\n"
        "| policy | cost per year | replicas_as_recorded cost per year | savings per year | savings "
        "| unmet demand at peak | replicas_as_recorded unmet demand at peak |\n"
        "|---|---|---|---|---|---|---|\n"
        "| thoras_reliability | $17,625 | $17,625 | $0 | 0.0% | 0.0% | 0.0% |\n"
        "| thoras_balanced | $17,625 | $17,625 | $0 | 0.0% | 0.0% | 0.0% |\n"
        "| thoras_savings | $15,422 | $17,625 | $2,203 | 12.5% | 2.5% | 0.0% |\n"
    ) in md
    assert "1 workloads scored (days 0.125 on), 0 skipped." in md
    assert (
        "Tuning costs a tuned minReplicas from the first minute Thoras or the HPA changes the replicas, "
        "as the operator applies it, so over the observed days its cost is a lower bound.\n"
    ) in md
    hour = _G5_XLARGE * 8760 / 180
    savings = json.loads((run / "compare.json").read_text())["summary"]["savings"]
    assert savings == [
        {
            "policy": f"thoras_{profile}",
            "cost_per_year": pytest.approx(minutes * hour),
            "replicas_as_recorded_cost_per_year": pytest.approx(360 * hour),
            "savings_per_year": pytest.approx((360 - minutes) * hour),
            "savings_pct": pytest.approx(1 - minutes / 360),
            "unmet_demand_at_peak_pct": pytest.approx(unmet),
            "replicas_as_recorded_unmet_demand_at_peak_pct": 0.0,
        }
        for profile, minutes, unmet in (
            ("reliability", 360, 0.0),
            ("balanced", 360, 0.0),
            ("savings", 315, 30 / 1200),
        )
    ]


def test_gpu_tuning_reads_the_recorded_fleet_only_from_before_the_cutoff(tmp_path):
    # Three NodeClaims created after the observed hours take 40 minutes to
    # Initialized, which would make the time to serving capacity 43 minutes
    # and leave forecasts over 30 minutes the only candidates.
    bundle = _hourly_spikes_bundle(tmp_path / "bundle")
    late = [
        row
        for k in range(3)
        for row in _nodeclaim(
            f"gpu-late-{k}", "gpu-preferred", "g5.xlarge", created=200, launched=201, initialized=240
        )
    ]
    with (bundle / "gpu" / "gpu_object_transitions.jsonl").open("a") as f:
        f.write("".join(json.dumps(r) + "\n" for r in late))
    _, usage = _extract_gpu(tmp_path, bundle)
    out = tmp_path / "run"
    common = ["--data", str(usage), "--out", str(out), "--workers", "1"]
    spec = f"{__name__}:peak_forecaster"
    _cli("forecast", *common, "--forecaster", spec, "--horizon-min", "15,30", "--version", "peak-1")
    _cli("compare", *common, "--tune-days", "0.125", "--node-scale-down-delay-min", "10")
    rows = pd.read_csv(out / "compare.csv").set_index("policy")
    picks = rows.loc[["thoras_reliability", "thoras_balanced", "thoras_savings"], _PICKS]
    assert picks.values.tolist() == [
        ["balanced", "15m", "15m", "0%", 2, 10.0],
        ["balanced", "15m", "15m", "0%", 2, 10.0],
        ["balanced", "15m", "15m", "0%", 1, 10.0],
    ]


def test_gpu_tuning_by_another_rule_than_replay_is_refused(tmp_path):
    _, usage = _extract_gpu(tmp_path, _hourly_spikes_bundle(tmp_path / "bundle"))
    out = tmp_path / "run"
    argv = ["compare", "--data", str(usage), "--out", str(out), "--workers", "1", "--baselines-only"]
    with pytest.raises(SystemExit, match="--tuning coverage is for cpu workloads; gpu tunes by replay"):
        _cli(*argv, "--tune-days", "0.125", "--tuning", "coverage")
    assert not out.exists()


def test_gpu_tuning_takes_forecast_blocks_no_shorter_than_the_recorded_time_to_serving(tmp_path):
    # Nodes took 3 minutes to Initialized but 24 to their pod serving, so a
    # 15-minute forecast is too short to be a candidate. The simulated nodes
    # and pods take as long as in the 6-minute bundle; the savings profile
    # takes forecasts over 30 minutes made every 30, as late and as cheap as
    # its 15-minute pick there.
    rows = pd.read_csv(_tuned(tmp_path, serving=24) / "compare.csv").set_index("policy")
    picks = rows.loc[["thoras_reliability", "thoras_balanced", "thoras_savings"], _PICKS]
    assert picks.values.tolist() == [
        ["balanced", "30m", "15m", "0%", 1, 10.0],
        ["balanced", "30m", "15m", "0%", 1, 10.0],
        ["balanced", "30m", "30m", "0%", 1, 10.0],
    ]
