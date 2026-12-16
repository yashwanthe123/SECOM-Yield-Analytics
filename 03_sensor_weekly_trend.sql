-- Per-sensor failure trend by week: how often does each sensor go out of range,
-- is that getting worse, and how many of those runs failed?
WITH weekly_readings AS (
    SELECT
        d.sensor,
        CAST(DATE_TRUNC('week', r.run_date) AS DATE) AS week_start,
        COUNT(*) AS readings
    FROM readings d
    JOIN runs r ON r.run_id = d.run_id
    GROUP BY d.sensor, CAST(DATE_TRUNC('week', r.run_date) AS DATE)
),
weekly_excursions AS (
    SELECT
        sensor,
        CAST(DATE_TRUNC('week', run_date) AS DATE) AS week_start,
        COUNT(*)     AS excursions,
        SUM(is_fail) AS failed_excursions
    FROM sensor_excursions
    GROUP BY sensor, CAST(DATE_TRUNC('week', run_date) AS DATE)
),
joined AS (
    SELECT
        w.sensor,
        w.week_start,
        w.readings,
        COALESCE(e.excursions, 0)              AS excursions,
        COALESCE(e.failed_excursions, 0)       AS failed_excursions,
        COALESCE(e.excursions, 0) / w.readings AS excursion_rate
    FROM weekly_readings w
    LEFT JOIN weekly_excursions e
           ON e.sensor = w.sensor
          AND e.week_start = w.week_start
)
SELECT
    *,
    excursion_rate - LAG(excursion_rate) OVER (PARTITION BY sensor ORDER BY week_start) AS change_vs_prev_week,
    AVG(excursion_rate) OVER (
        PARTITION BY sensor ORDER BY week_start
        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
    )                                                                                   AS rolling_4wk_rate,
    RANK() OVER (PARTITION BY week_start ORDER BY excursion_rate DESC)                  AS rank_in_week
FROM joined
