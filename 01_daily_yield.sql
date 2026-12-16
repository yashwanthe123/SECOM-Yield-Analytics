-- Daily yield with a rolling window and drift limits (p-chart style).
-- drift_status compares the rolling fail rate with the long-run average:
-- the limit widens when few runs were made, so a quiet day does not raise an alarm.
WITH daily AS (
    SELECT
        run_date,
        COUNT(*)                AS runs,
        SUM(is_fail)            AS fails,
        1 - AVG(is_fail)        AS daily_yield
    FROM runs
    GROUP BY run_date
),
baseline AS (
    SELECT AVG(is_fail) AS p_bar FROM runs
),
rolling AS (
    SELECT
        d.*,
        SUM(runs)  OVER w AS rolling_runs,
        SUM(fails) OVER w AS rolling_fails,
        LAG(daily_yield) OVER (ORDER BY run_date) AS prev_day_yield
    FROM daily d
    WINDOW w AS (
        ORDER BY run_date
        RANGE BETWEEN INTERVAL {rolling_days_back} DAYS PRECEDING AND CURRENT ROW
    )
),
limits AS (
    SELECT
        r.*,
        r.rolling_fails / r.rolling_runs                       AS rolling_fail_rate,
        b.p_bar,
        SQRT(b.p_bar * (1 - b.p_bar) / r.rolling_runs)         AS sigma
    FROM rolling r
    CROSS JOIN baseline b
)
SELECT
    run_date,
    runs,
    fails,
    daily_yield,
    1 - daily_yield                         AS fail_rate,
    daily_yield - prev_day_yield            AS yield_change,
    rolling_runs,
    rolling_fails,
    1 - rolling_fail_rate                   AS rolling_yield,
    rolling_fail_rate,
    p_bar                                   AS baseline_fail_rate,
    p_bar + {warn_sigma}  * sigma           AS warn_limit,
    p_bar + {alarm_sigma} * sigma           AS alarm_limit,
    CASE
        WHEN rolling_fail_rate > p_bar + {alarm_sigma} * sigma THEN 'ALARM'
        WHEN rolling_fail_rate > p_bar + {warn_sigma}  * sigma THEN 'WARN'
        ELSE 'OK'
    END                                     AS drift_status
FROM limits
ORDER BY run_date
