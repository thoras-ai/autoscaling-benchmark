---
license: cc-by-4.0
pretty_name: Autoscaling Benchmark
tags:
  - kubernetes
  - autoscaling
  - time-series
  - cloud-cost
  - benchmark
size_categories:
  - 1M<n<10M
configs:
{{CONFIGS}}
---

# Autoscaling Benchmark

Recorded per-pod CPU and memory usage from public cluster traces, replayed
minute by minute through Thoras and the Kubernetes and cloud autoscaling
options. Each option is scored on CPU throttling, OOM kills and cost, on AWS
and GCP prices.

Full disclosure: this benchmark was built by [Thoras](https://thoras.ai).

## Options

| Option | Cloud | What it does |
|---|---|---|
| Thoras (reliability-tuned) | AWS, GCP | Thoras forecasts as per-pod requests, tuned per service on the observed days only: the cheapest settings whose requests stay above usage in all but 0.1% of observed minutes |
| Thoras (balanced-tuned) | AWS, GCP | As above, 0.5% of observed minutes |
| Thoras (savings-tuned) | AWS, GCP | As above, 2% of observed minutes |
| Thoras (default) | AWS, GCP | Thoras forecasts as per-pod requests, default settings |
| EKS Auto Mode resource optimization | AWS | Balanced profile |
| GKE Autopilot | GCP | Requests raised to Autopilot's minimums and ratio, at Autopilot pod prices |
| Kubernetes VPA | AWS, GCP | Upstream recommender and updater defaults, `updateMode: Auto` |
| Kubernetes HPA | AWS, GCP | CPU at 70% utilization |
| Requests as set | AWS, GCP | The requests the services ran with |

## Results

### All options, averaged

CPU throttled is the share of minutes with CPU above the limit, averaged over
all services and dataset and scenario runs. Cost is the yearly cost of pod
requests against requests as set, at AWS prices (GKE Autopilot at GCP prices).

{{AVERAGES}}

### By scenario

Thoras (reliability-tuned) against each cloud's own option. CPU throttled is the share of
minutes with CPU above the limit; saved is the cost cut against requests as
set.

{{RESULTS}}

Per-service scores for every option are in `results/`.

## Limits

- Only Thoras is tuned per service; the other options run at their defaults.
- Usage is the mean across a service's pods, so one hot pod is invisible.
- Cost is pod requests only: bin-packing, consolidation and Auto Mode's
  management fee are not modeled.

## Files

| Path | Contents |
|---|---|
| `workloads/<trace>.parquet` | One row per service: requests, limits, replicas, reading resolution |
| `usage/<trace>.parquet` | Per-pod CPU (cores) and memory (bytes) per minute, as recorded |
| `forecasts/<trace>/<scenario>.parquet` | The Thoras forecasts the results were scored with |
| `results/<trace>/<scenario>.parquet` | Scores per service, cloud and option |

{{TRACES}}

## Scenarios

Every scenario first scales CPU so the busiest minute of the first days uses
70% of the request. Memory is left as recorded.

| Scenario | Change to CPU load |
|---|---|
| Stable (`sized`) | none |
| Growth (`growth`) | linear rise to 1.5x |
| Busy hours (`seasonal`) | daily busy period (09:00-17:00), up to 1.6x |
| Daily spike (`spikes`) | 30-minute 2x spike at 14:00 every day |
| Random spikes (`random-spikes`) | three 30-minute 2x spikes a day at random times |

## Reproduce

Code, method and model details: [thoras-ai/autoscaling-benchmark](https://github.com/thoras-ai/autoscaling-benchmark).

```bash
B="uv run python -m autoscaling_benchmark"
$B unpack-forecasts forecasts/google-2019/spikes.parquet --out out/google-spikes
$B compare --data usage/google-2019.parquet --out out/google-spikes --scenario spikes --tune-days 14 --observe-days 14
```

Thoras's forecasting models are not published; the stored forecasts are.
They were made on the Thoras operator's production schedule: the model is
retrained adaptively and chosen per service from six candidates (`schedule`
column in `forecasts/`). The `forecaster_version` column names the forecaster
version where one was recorded.

## Sources

{{SOURCES}}
