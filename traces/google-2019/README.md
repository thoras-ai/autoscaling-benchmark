# Google cluster data 2019, cell a

`extract-google-2019` reads `usage.csv`, `requests.csv` and `picked.txt` from
this directory. Pull them from BigQuery:

```bash
bq query --use_legacy_sql=false --format=csv --max_rows=100000000 < q2.sql > requests.csv
bq query --use_legacy_sql=false --format=csv --max_rows=100000000 < q3.sql > usage.csv
```

- `q1.sql` lists candidate services: at least 4 instances running from day 1
  to day 30.
- `picked.txt` is the 40 services sampled from them in the production tier
  (priority 120-359).
- `q2.sql` and `q3.sql` pull their requests and 5-minute usage.

Data: [Google cluster data](https://github.com/google/cluster-data), CC-BY 4.0.
