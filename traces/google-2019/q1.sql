WITH u AS (
  SELECT collection_id, COUNT(DISTINCT instance_index) n, MIN(start_time) t0, MAX(end_time) t1
  FROM `google.com:google-cluster-data`.clusterdata_2019_a.instance_usage GROUP BY collection_id),
c AS (
  SELECT collection_id, MIN(priority) priority, MIN(scheduling_class) sc, ANY_VALUE(collection_type) ct
  FROM `google.com:google-cluster-data`.clusterdata_2019_a.collection_events GROUP BY collection_id)
SELECT u.collection_id, n, t0, t1, priority, sc, ct FROM u JOIN c USING (collection_id)
WHERE n >= 4 AND t0 < 600e6 + 86400e6 AND t1 > 600e6 + 30 * 86400e6
