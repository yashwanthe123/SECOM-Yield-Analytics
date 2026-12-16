"""Silver: typed, de-duplicated, with the useless sensors removed.

Outputs
  runs            one row per production run (timestamp, label)
  readings_wide   run_id + the sensors we kept
  readings_long   run_id, sensor, value (for SQL)
  sensor_catalog  all 590 sensors and why each was kept or dropped
"""
from pyspark.sql import functions as F

from src.utils import sensor_cols


def fix_timestamp(col):
    """Undo the day/month swap in the source CSV.

    UCI publishes dd/mm/yyyy. Whoever made the CSV parsed it as mm/dd/yyyy, which
    silently swaps day and month whenever the day is 12 or less (1 Aug became 8 Jan).
    Days 13-31 cannot be read as a month, so those rows are already right.
    """
    ts = F.try_to_timestamp(col, F.lit("yyyy-MM-dd HH:mm:ss"))
    swapped = F.try_to_timestamp(F.date_format(ts, "yyyy-dd-MM HH:mm:ss"), F.lit("yyyy-MM-dd HH:mm:ss"))
    return F.when(F.dayofmonth(ts) <= 12, swapped).otherwise(ts)


def cast_types(bronze):
    sensors = sensor_cols(bronze)
    return bronze.select(
        "run_id",
        fix_timestamp(F.col("time_raw")).alias("run_ts"),
        # source: -1 = pass, 1 = fail
        F.when(F.trim("label_raw") == "1", 1).when(F.trim("label_raw") == "-1", 0).alias("is_fail"),
        *[F.col(c).try_cast("double").alias(c) for c in sensors],
    )


def drop_duplicate_runs(df):
    """Same timestamp, label and readings = same run logged twice. Keep the first one."""
    keys = [c for c in df.columns if c != "run_id"]
    first = df.groupBy(F.xxhash64(*keys).alias("_h")).agg(F.min("run_id").alias("run_id")).select("run_id")
    return df.join(first, "run_id", "left_semi")


def profile_sensors(df, max_null_pct):
    """One pass over the data -> a keep/drop decision for every sensor."""
    sensors = sensor_cols(df)
    aggs = [F.count("*").alias("n")]
    for c in sensors:
        aggs += [
            F.count(c).alias(f"{c}_cnt"),
            F.min(c).alias(f"{c}_min"),
            F.max(c).alias(f"{c}_max"),
            # order-independent fingerprint: two columns with the same value in
            # every run end up with the same number
            F.bit_xor(F.xxhash64("run_id", c)).alias(f"{c}_fp"),
        ]
    row = df.agg(*aggs).first()

    catalog, seen = [], {}
    for c in sensors:
        null_pct = 1 - row[f"{c}_cnt"] / row["n"]
        fp = row[f"{c}_fp"]
        if null_pct > max_null_pct:
            status = "dropped_missing"
        elif row[f"{c}_min"] == row[f"{c}_max"]:
            status = "dropped_constant"
        elif fp in seen:
            status = "dropped_duplicate"
        else:
            status = "kept"
            seen[fp] = c
        catalog.append((c, round(null_pct, 5), row[f"{c}_min"], row[f"{c}_max"], status))
    return catalog


def run(spark, cfg, log):
    out = cfg["paths"]["silver"]
    bronze = spark.read.parquet(f"{cfg['paths']['bronze']}/secom_raw")

    typed = drop_duplicate_runs(cast_types(bronze)).cache()
    log.info("silver: %d duplicate runs removed", bronze.count() - typed.count())

    catalog = profile_sensors(typed, cfg["silver"]["max_null_pct"])
    kept = [r[0] for r in catalog if r[4] == "kept"]
    for status in ("kept", "dropped_missing", "dropped_constant", "dropped_duplicate"):
        log.info("silver: %-18s %d sensors", status, sum(r[4] == status for r in catalog))

    typed.select("run_id", "run_ts", F.to_date("run_ts").alias("run_date"), "is_fail").coalesce(1).write.mode(
        "overwrite"
    ).parquet(f"{out}/runs")

    # nulls are left in place here on purpose. Filling them with a median now would use
    # test rows to fill training rows; the model pipeline imputes after the split.
    wide = typed.select("run_id", *kept)
    wide.coalesce(1).write.mode("overwrite").parquet(f"{out}/readings_wide")
    wide.unpivot("run_id", kept, "sensor", "value").where("value is not null").write.mode("overwrite").parquet(
        f"{out}/readings_long"
    )
    spark.createDataFrame(
        catalog, "sensor string, null_pct double, min_value double, max_value double, status string"
    ).coalesce(1).write.mode("overwrite").parquet(f"{out}/sensor_catalog")
    typed.unpersist()
    log.info("silver written: %s", out)
