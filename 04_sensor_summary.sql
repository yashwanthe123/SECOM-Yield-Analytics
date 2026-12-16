-- One row per sensor: how different are its readings in failed vs passed runs?
-- effect_size is the gap between the two means in units of standard deviation.
WITH stats AS (
    SELECT
        d.sensor,
        COUNT(*)                                        AS readings,
        AVG(CASE WHEN r.is_fail = 1 THEN d.value END)   AS mean_fail,
        AVG(CASE WHEN r.is_fail = 0 THEN d.value END)   AS mean_pass,
        STDDEV(d.value)                                 AS std_all
    FROM readings d
    JOIN runs r ON r.run_id = d.run_id
    GROUP BY d.sensor
),
excursions AS (
    SELECT
        sensor,
        COUNT(*)     AS excursions,
        SUM(is_fail) AS failed_excursions
    FROM sensor_excursions
    GROUP BY sensor
)
SELECT
    s.sensor,
    s.readings,
    c.null_pct,
    s.mean_pass,
    s.mean_fail,
    (s.mean_fail - s.mean_pass) / s.std_all                                AS effect_size,
    COALESCE(e.excursions, 0)                                              AS excursions,
    COALESCE(e.failed_excursions, 0)                                       AS failed_excursions,
    e.failed_excursions / e.excursions                                     AS fail_rate_when_out,
    RANK() OVER (ORDER BY ABS((s.mean_fail - s.mean_pass) / s.std_all) DESC) AS effect_rank
FROM stats s
JOIN sensor_catalog c ON c.sensor = s.sensor
LEFT JOIN excursions e ON e.sensor = s.sensor
ORDER BY effect_rank
