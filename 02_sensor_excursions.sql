-- Every reading that sits far outside its sensor's normal range.
-- Quartiles are used instead of mean/std because many sensors have huge spikes
-- and a 3-sigma limit gets pulled out by the very points it should catch.
WITH quartiles AS (
    SELECT
        sensor,
        PERCENTILE(value, 0.25) AS q1,
        PERCENTILE(value, 0.75) AS q3
    FROM readings
    GROUP BY sensor
),
limits AS (
    SELECT
        sensor,
        q1 - {iqr_multiplier} * (q3 - q1) AS lower_limit,
        q3 + {iqr_multiplier} * (q3 - q1) AS upper_limit
    FROM quartiles
    WHERE q3 > q1          -- skip sensors that barely move
)
SELECT
    d.run_id,
    r.run_ts,
    r.run_date,
    r.is_fail,
    d.sensor,
    d.value,
    l.lower_limit,
    l.upper_limit,
    CASE WHEN d.value > l.upper_limit THEN 'HIGH' ELSE 'LOW' END AS direction
FROM readings d
JOIN limits l ON l.sensor = d.sensor
JOIN runs   r ON r.run_id = d.run_id
WHERE d.value < l.lower_limit
   OR d.value > l.upper_limit
