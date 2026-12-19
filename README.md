# Autoscaling benchmark

Replays recorded per-pod usage from public cluster traces through Thoras and
the Kubernetes and cloud autoscaling options, minute by minute, and scores
each on CPU throttling, OOM kills and cost, on AWS and GCP prices.

Built by [Thoras](https://thoras.ai). Thoras's forecasting models are not in
this repository: the Thoras policies replay stored forecasts, published with
the dataset at
[thoras-ai/autoscaling-benchmark](https://huggingface.co/datasets/thoras-ai/autoscaling-benchmark)
on Hugging Face. Every other policy runs from the code here.

## Run

```bash
uv sync
B="uv run python -m autoscaling_benchmark"

# 1. data: extract the selected services from a trace
$B extract-alibaba     --trace-dir ~/alibaba-trace-v2018 --out data/alibaba-2018 --apps 40
$B extract-google-2019 --trace-dir traces/google-2019 --out data/google-2019   # see traces/google-2019
$B extract-savings-preview --file savings-preview.otlp.json --out data/my-cluster  # see Your own cluster
$B extract-gpu-collector --bundle diagnostics/ --cluster my-cluster --out data/my-gpu-cluster  # GPU inference

# 2. Thoras forecasts from the dataset
$B unpack-forecasts DATASET/forecasts/alibaba-2018/growth.parquet --out DIR

# 3. score every option
$B compare    --data data/alibaba-2018 --out DIR --scenario growth --tune-days 3
$B compare    --data data/google-2019 --out DIR --scenario spikes --tune-days 14 --observe-days 14
$B cost-curve --data SOURCE --out DIR
$B matched    --data SOURCE --out DIR

# baselines only, no forecasts needed
$B compare --data SOURCE --out DIR --scenario growth --tune-days 3 --baselines-only

# 4. one report over CPU and GPU runs, a section per run
$B report CPU_DIR GPU_DIR --out report.md
```

Use a separate `--out` per scenario. Each command writes `DIR/<command>.csv`
(one row per workload, cloud and policy), `DIR/<command>.md` (summary),
`DIR/<command>_skipped.csv` and `DIR/<command>.json` (its settings). `report`
takes two or more `compare` directories and writes each run's summary under a
heading of its workload type and source, never adding runs together.

Tests: `uv run pytest`.

### Forecasts

`DIR/forecasts/<workload>.<mode>.parquet` holds one row per forecast and
metric (`metric`, `timestamp`, `prediction`, `buffered`, `actual`); the JSON
beside it records the usage and settings it was made from, and the
comparisons refuse forecasts made from other usage. To score your own
forecaster, write files in this format, or pass a function to `forecast`:

```bash
$B forecast --data SOURCE --out DIR --scenario growth --forecaster mypkg.mod:forecast
```

It is called as `forecast(series, metric, mode, schedule=, horizon_min=,
every_min=)` per workload and metric, with `series` a 1-minute DataFrame with
a `target` column, and returns the columns above except `metric`.

The JSON beside each forecast also records the forecaster's version: `--version`,
or else the module's `VERSION`. `forecast` refuses an `--out` holding forecasts
recorded with another version; forecasts stored without one, such as the
published ones, count as no version. `compare` writes the version in a
`forecaster_version` column and stops when workloads differ in it.

Forecasts come in two modes, `balanced` and `assurance_optimized`. The
dataset card states the schedule the published ones were made with.

### Layout

| Module | Role |
|---|---|
| `__main__.py` | Command line |
| `harness.py` | Workload types and the per-workload runner they share |
| `cpu.py` | The CPU and memory workload type: its extract commands and summaries |
| `workloads.py` | `Workload`, loading an extract, and the workload type a source records |
| `alibaba.py` | Extracting the Alibaba 2018, Alibaba 2022 and Google 2019 data into one format |
| `scenarios.py` | Load scenarios applied to every policy |
| `forecasts.py` | Stored Thoras forecasts |
| `policies.py` | Thoras and the baselines as per-minute allocations |
| `tuning.py` | Per-workload Thoras tuning from an observation window |
| `scoring.py` | Scores, prices and summaries |
| `comparisons.py` | `compare`, `cost-curve` and `matched` |

## Data

| Source | Length | Resolution | Requests and limits |
|---|---|---|---|
| Alibaba cluster-trace-v2018 | 8 days | ~30 s readings on a 1-minute grid | from the trace |
| Alibaba cluster-trace-microservices-v2022 | 13 days | 1 minute | none: 1 core and 4 GiB per pod assumed |
| Google cluster data 2019, cell a | 31 days | 5-minute windows, per-instance peak | requests from the trace, normalized to the largest machine (100 cores, 512 GiB assumed); no limits in the trace, so limits are set equal to requests |

Services are a seeded random sample of those with at least 4 replicas running
for the whole trace (Google: production tier, priority 120-359). Usage is
the mean across a service's pods. Google's 2019 data is pulled from BigQuery
with the queries in `traces/google-2019/`.

### Your own cluster

[savings-preview](https://github.com/thoras-ai/savings-preview) reads 14
days of per-container usage, requests and limits from a cluster's
Prometheus-compatible store (or Datadog, or by polling metrics-server) with
read-only access, and writes `savings-preview.otlp.json`:

```bash
savings-preview check --context my-cluster
savings-preview --context my-cluster
$B extract-savings-preview --file savings-preview.otlp.json --out data/my-cluster
$B compare --data data/my-cluster/usage/savings-preview.parquet --out DIR --tune-days 3 --baselines-only
```

Use the full-resolution file, not `savings-preview.compact.otlp.json` or the
zip: those hold 15-minute steps. When polling metrics-server, pass
`--keep-raw 336h` so all 14 days stay at the poll interval; files with rolled-up
steps (`thoras.step_spans`) are not read yet. The file is read whole into
memory, about 35 GB per 1,000 containers for 14 days at 1-minute steps.

Each container of a deployment or statefulset is a workload, named
`cluster/namespace/kind/name/container`. Its request and limit are the values
held longest while it ran (a limit set for under half that time counts as
none); replicas are the median. Over steps longer than a minute, usage is the
step's peak where the export has it. A step without both CPU and memory usage
means the container was not running; it stays empty and is counted in the
workload table's `gap_pct` (a fraction). Every policy is charged for every
minute, so containers with under a day of usage (`--min-days`) or not running
for over 5% of their window are skipped. Readings more often than once a minute are averaged
per minute. Skipped containers (also: no request set, no or zero replicas,
mixed steps) are listed with the reason, as are clusters savings-preview could
not read. Leave out `--scenario` to replay the usage as
recorded. Thoras forecasts for the workloads come from Thoras.

The export also records what the cluster ran each minute, which
`requests_as_recorded` replays. When an autoscaler already manages the
cluster, that policy is the autoscaler as it ran, at the same replica count as
the other policies so cost compares requests. Recorded usage never exceeds the
limit it ran under, so its OOM kills and throttled minutes come from the
recording: the kills the cluster recorded and the minutes at 95% or more of
its CPU limit. Its usage is also the usage every other policy is replayed
against, which is fair to all of them except where the autoscaler capped it: a
container held at its CPU limit records what the limit allowed, not what it
wanted. `compare` reports per workload the share of minutes with CPU at 95%
or more of the recorded limit (`cpu_capped_pct`) and the OOM kills the cluster
recorded (`recorded_oom_kills`), and counts the workloads capped in over 1% of
minutes in its summary. An export without `thoras.container.oom_kills` has no
kill counts: its replayed OOM kills and restarts read "not recorded". A `--scenario` changes the load, so it drops
`requests_as_recorded` and these columns.

## Scenarios (`--scenario`)

Every scenario starts from `sized`: CPU load scaled so the busiest minute of
days 0-3 uses 70% of the request. Then, identically for every policy:

| Scenario | Change to CPU load |
|---|---|
| `sized` | none |
| `growth` | linear rise from day 3 to 1.5x |
| `seasonal` | daily busy period (09:00-17:00), up to 1.6x |
| `spikes` | 30-minute 2x spike at 14:00 every day |
| `random-spikes` | three 30-minute 2x spikes a day at random times |

Memory is left as recorded.

## Policies

Each policy is scored on both clouds except the managed options.

A reading at minute t covers [t, t + resolution) (1 minute, 5 for Google), so
a Thoras forecast made from it applies from t + resolution.

| Policy | What it does |
|---|---|
| `thoras` | Forecasts applied as per-pod requests, default settings: no scaling thresholds, OOM remediation off, memory limit lowered with the request. |
| `thoras_reliability`, `thoras_balanced`, `thoras_savings` | Tuned Thoras at three profiles; see below. |
| `requests_as_set` | The requests teams set: vanilla EKS, EKS Auto Mode without resource optimization, GKE Standard. |
| `requests_as_recorded` | Savings-preview exports only. The requests and limits the cluster ran, minute by minute: another autoscaler's decisions when one manages the workload. |
| `native_vpa` | Upstream VPA recommender and updater defaults, `updateMode: Auto`. |
| `hpa_cpu` | HPA on CPU at 70% utilization, minReplicas 1. |
| `eks_resource_optimization` | AWS only. EKS Auto Mode resource optimization, Balanced profile. |
| `gke_autopilot` | GCP only. Requests as set, raised to Autopilot's minimums and CPU:memory ratio, at Autopilot pod prices. |

### Thoras as the operator runs it

- A forecast is applied when it is higher than the request by more than the
  AST's `scale_up` percent, or lower by more than `scale_down` (default 0).
- With a memory limit, lowering it restarts the pods
  (`AllowRestartOnMemoryLimitDecrease`); lowering only the request does not.
- OOM remediation (opt-in): after a kill, memory goes to 1.2x for the
  stabilization window (max(forecast interval, 4h)); a further kill after
  2 minutes compounds it.

### Tuned Thoras (`--tune-days N`)

Observation mode until day N (requests as set), then per-service settings
chosen from the observed days only. Every policy is scored on the days after
N. `--observe-days` limits tuning to that many days before the cutoff.

| `--tuning` | Rule |
|---|---|
| `replay` (default) | Replay each candidate (balanced x buffer 0-100%, assurance_optimized x buffer 0-50%, historical p90/p95/p99) against the observed minutes; take the cheapest whose CPU and memory requests stay above usage in all but a profile's share of them: 0.1% (`thoras_reliability`), 0.5% (`thoras_balanced`) or 2% (`thoras_savings`). The memory limit stays as the deployment set it and OOM remediation is on, as in customer configurations. |
| `playbook` (one `thoras_tuned` policy) | The customer configuration as written: 20% minimum buffer, 4h forecasts every hour (forecast with `--horizon-min 240 --every-min 60`), scale up over 10%, scale down over 30%. |
| `coverage` | >= 95% peak coverage, then lowest overshoot. |

### EKS resource optimization model

From the AWS docs: CPU request 1.15x the 95th percentile of per-minute CPU,
memory 1.43x the 95th percentile of per-minute peak memory; bounded by half
the declared request and twice the declared limit; first recommendation after
~12h; resized in place; a memory decrease is held while the new limit would
be under 1.1x recent use; memory raised after an OOM kill. Not documented and
assumed: a 7-day window and a 15-minute resize interval.

### VPA model

- CPU: per-minute usage samples weighted by the request, 24h half-life.
  Target P90, lower bound P50, upper bound P95.
- Memory: peak per 24h window, 24h half-life. Same percentiles.
- 15% safety margin, minimums 25m CPU and 250Mi memory.
- Bounds widen with little history: upper x (1 + 1/days), lower x (1 + 0.001/days)^-2.
- The updater checks every minute and evicts when the running request is
  outside [lower, upper], or when the pod is over 12h old and its requests
  differ from the target by a summed relative change of 10% or more. The new
  pod gets the target.
- An OOM records max(1.2x usage, usage + 100Mi) as a memory sample.

### HPA model

- Demand is per-pod usage x observed replicas.
- Metrics lag 1 minute, new pods serve 1 minute after scale-up, scale-down
  uses the 5-minute stabilization window, 10% tolerance.
- Memory per pod is assumed not to change with the replica count.

## Scores and prices

Limits keep the workload's limit:request ratio unless a policy sets the
limit itself.

| Score | Meaning |
|---|---|
| CPU throttled | Share of minutes with CPU above the limit. |
| OOM kills | Episodes of memory above the limit. |
| Restarts | OOM kills plus evictions (VPA evictions, Thoras memory limit decreases). |
| CPU / memory above request | Share of minutes above the request. |
| Cost per year | Mean (CPU request x rate + memory request x rate) x replicas. |

| Prices | CPU per core-hour | Memory per GiB-hour |
|---|---|---|
| AWS: EC2 m5.xlarge on-demand, us-east-1 ($0.192/h for 4 vCPU, 16 GiB, split in N2's CPU:memory price ratio) | $0.031247 | $0.004188 |
| GCP: Compute Engine N2 on-demand, us-central1 | $0.031611 | $0.004237 |
| GKE Autopilot general-purpose pods, us-central1 | $0.0445 | $0.0049225 |

GPU workloads are costed per GPU node: billed node-hours (Launched until the
NodeClaim is deleted) at the instance type's EC2 on-demand price in us-east-1,
from `src/autoscaling_benchmark/gpu_prices.json` (g4dn, g5, g6, g6e, p3, p4d
and p5, as the Thoras product prices nodes). Spot and reserved nodes are
priced on-demand and counted. `compare --gpu-prices FILE` replaces the prices
of the instance types it lists, by cloud, in the same layout:
`{"aws": {"types": {"g5.xlarge": 1.006}}}`. A workload on an unpriced instance
type is skipped.

On GPU sources `compare` also scores `hpa_inference`, which replays an
HPA/KEDA-style scaler on inference rate on a GPU fleet simulated minute by
minute from the recording: nodes from the highest-weight pool that fits,
lead times and pod start times drawn from the recorded ones (`--seed`),
capacity errors replayed per pool in the minutes the cluster recorded them,
with fallback to the next pool by weight, and empty nodes removed after the
recorded node scale-down delay (`--node-scale-down-delay-min` to override).
Its nodes per minute go to `DIR/nodes/`, and both policies are scored the
same way. `--per-replica-throughput` and `--per-replica-throughput-file`
(CSV `workload,per_replica_throughput`) replace the estimate; the `--hpa-*`
options set the scaler, and `--policies` picks the policies scored.

`thoras` models Thoras horizontal autoscaling (`spec.horizontal` of the
AIScaleTarget) as the operator applies it, over an HPA set by the `--hpa-*`
options, on the same simulated fleet. It needs demand forecasts: `forecast`
on a GPU source stores one set per mode and horizon, so `--horizon-min
15,30,60` stores three, and `compare` reads the ones `--thoras-forecast-blocks`
and `--thoras-mode` name. A suggestion, ceil(forecast peak x (1 +
`--thoras-forecast-buffer-percentage`) / the HPA's target per replica), is
made every `--thoras-forecast-interval` and applies a resolution later. Thoras
only scales up; the HPA's own changes are raised to the suggestion. Both are
bounded by `--thoras-min-replicas`, `--thoras-max-replicas` and
`--thoras-multiple-of`, and a suggestion moves the replicas only when the
change passes `--thoras-scale-up-percent` or `--thoras-scale-down-percent`
(the mode's defaults when neither is given). By default `thoras` is scored
when `DIR/forecasts/` holds forecasts; asking for it without them is refused
unless `--baselines-only`.

With `--tune-days N`, a GPU source is scored on the days after N, the
per-replica throughput is estimated from the observed days, and Thoras is
tuned per workload on them by replay, at the same profiles as CPU. A
profile's limit is the share of demand left unmet over the observed minutes:
0.1% (`thoras_reliability`), 0.5% (`thoras_balanced`) or 2% (`thoras_savings`).
Each candidate is simulated to the cutoff on the same fleet; the cheapest
within the limit wins, or with none, the cheapest of those that leave the
least unmet. Candidates are each stored `forecast_blocks` at or above the
recorded time to serving capacity (NodeClaim created to its first pod
Ready) with each `forecast_interval` the forecasts allow up to it,
`forecast_buffer_percentage` 0-50%, `minReplicas` at the HPA's and at the
median and most replicas ready, and the HPA target per replica at 50-100% of
the per-replica throughput. As the operator does, a tuned `minReplicas`
applies once Thoras or the HPA first changes the replicas. `scaling_behavior.scale_down` is not one, as
Thoras never scales down. The picks are columns of `compare.csv`, and
`DIR/tuning/<workload>.json` holds each profile's settings at the
AIScaleTarget's `spec.horizontal` paths, the HPA target apart, with the
forecaster and its version. The summary's savings estimate is each profile's
cost per year against `replicas_as_recorded`, beside its unmet demand at peak.

## Equal-cost and equal-size comparisons

- `cost-curve`: Thoras at uniform buffers 0-300%, with and without VPA's
  minimum requests, against the fixed baselines.
- `matched`: Thoras scaled per workload and resource to a baseline's average
  cores and GiB, next to `flat_cut` (one fixed request at that size).

## Limits of this version

- Usage is the mean across a workload's pods, so one hot pod is invisible.
- Only Thoras is tuned per workload; the other options run at their defaults.
- Tuned Thoras keeps the deployment's memory limit, so a low memory forecast
  shows as memory above request rather than an OOM kill; VPA's and EKS's limits
  follow their requests.
- Node-level effects (bin-packing, consolidation, Auto Mode's management fee)
  are not modeled. Cost is pod requests only, so EKS and GKE Standard assume
  fully packed nodes while Autopilot's pod prices include node overhead.
- In the Alibaba 2018 trace memory usage never exceeds the container size,
  and recorded CPU never exceeds the original request for most services.
- Workloads with no requests set are skipped.
- HPA is applied to every workload, including singletons that would not run one.

## License

Code: Apache-2.0. The traces keep their own terms: Google cluster data 2019
is CC-BY 4.0; see Alibaba's clusterdata repository for its traces.
