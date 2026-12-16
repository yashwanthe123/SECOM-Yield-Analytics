"""Data-quality checks that run after each layer.

Each check records PASS / WARN / FAIL. A FAIL stops the pipeline, a WARN is only logged.
Results are saved to reports/dq_results.csv so there is a record of every run.
"""
from datetime import datetime
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

from src.utils import sensor_cols


class DataQualityError(Exception):
    pass


class QualityChecker:
    def __init__(self, log):
        self.log = log
        self.results = []

    def check(self, layer, name, ok, detail, severity="FAIL"):
        status = "PASS" if ok else severity
        self.results.append(
            {
                "checked_at": datetime.now().isoformat(timespec="seconds"),
                "layer": layer,
                "check": name,
                "status": status,
                "detail": detail,
            }
        )
        write = {"PASS": self.log.info, "WARN": self.log.warning, "FAIL": self.log.error}[status]
        write("DQ %-4s | %-6s | %-24s | %s", status, layer, name, detail)
        return ok

    def stop_if_failed(self):
        failed = [r["check"] for r in self.results if r["status"] == "FAIL"]
        if failed:
            raise DataQualityError("failed checks: " + ", ".join(failed))

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.results).to_csv(f"{folder}/dq_results.csv", index=False)


def null_fraction(df, cols):
    row = df.agg(F.count("*").alias("n"), *[F.count(c).alias(c) for c in cols]).first()
    per_col = {c: 1 - row[c] / row["n"] for c in cols}
    return sum(per_col.values()) / len(cols), per_col


def count_csv_rows(path):
    """Plain line count, so reconciliation does not depend on Spark reading the file right."""
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip()) - 1


def check_bronze(spark, cfg, qc):
    df = spark.read.parquet(f"{cfg['paths']['bronze']}/secom_raw")
    exp, sensors = cfg["expected"], sensor_cols(df)

    wanted = [f"s{i:03d}" for i in range(exp["sensors"])]
    qc.check("bronze", "schema_sensors", sensors == wanted, f"{len(sensors)} sensor columns, expected {exp['sensors']}")
    missing = {"time_raw", "label_raw", "run_id"} - set(df.columns)
    qc.check("bronze", "schema_key_columns", not missing, f"missing: {sorted(missing) or 'none'}")

    in_file, in_bronze = count_csv_rows(cfg["paths"]["raw"]), df.count()
    qc.check("bronze", "rowcount_file_vs_bronze", in_file == in_bronze, f"file={in_file} bronze={in_bronze}")
    qc.check("bronze", "rowcount_expected", in_bronze == exp["rows"], f"{in_bronze} rows, expected {exp['rows']}", "WARN")

    pct, _ = null_fraction(df, sensors)
    limit = cfg["quality"]["bronze_null_pct_fail"]
    qc.check("bronze", "null_threshold", pct <= limit, f"{pct:.2%} missing, limit {limit:.0%}")

    bad = df.where(~F.trim("label_raw").isin("-1", "1") | F.col("label_raw").isNull()).count()
    qc.check("bronze", "label_values", bad == 0, f"{bad} rows with a label other than -1/1")

    # text that is not a number would silently become null in silver, so catch it here
    row = df.agg(
        *[F.count_if(F.col(c).isNotNull() & F.col(c).try_cast("double").isNull()).alias(c) for c in sensors]
    ).first()
    not_numeric = sum(row)
    qc.check("bronze", "values_numeric", not_numeric == 0, f"{not_numeric} non-numeric sensor values")
    qc.stop_if_failed()


def check_silver(spark, cfg, qc):
    silver = cfg["paths"]["silver"]
    bronze = spark.read.parquet(f"{cfg['paths']['bronze']}/secom_raw")
    runs = spark.read.parquet(f"{silver}/runs")
    wide = spark.read.parquet(f"{silver}/readings_wide")
    long = spark.read.parquet(f"{silver}/readings_long")
    catalog = spark.read.parquet(f"{silver}/sensor_catalog")
    sensors = sensor_cols(wide)

    types = dict(runs.dtypes)
    want = {"run_id": "int", "run_ts": "timestamp", "run_date": "date", "is_fail": "int"}
    qc.check("silver", "schema_runs", types == want, ", ".join(f"{k}:{v}" for k, v in types.items()))

    n_bronze, n_runs, n_wide = bronze.count(), runs.count(), wide.count()
    n_dupes = n_bronze - bronze.drop("run_id", "_ingested_at").distinct().count()
    qc.check(
        "silver",
        "rowcount_bronze_vs_silver",
        n_bronze - n_dupes == n_runs == n_wide,
        f"bronze={n_bronze} - duplicates={n_dupes} -> runs={n_runs} wide={n_wide}",
    )

    ids = runs.select("run_id").distinct().count()
    qc.check("silver", "run_id_unique", ids == n_runs, f"{ids} distinct ids in {n_runs} rows")

    nulls = runs.where("run_ts is null or is_fail is null").count()
    qc.check("silver", "no_null_keys", nulls == 0, f"{nulls} rows without timestamp or label")

    lo, hi = runs.agg(F.min("run_date"), F.max("run_date")).first()
    in_range = cfg["expected"]["date_min"] <= str(lo) and str(hi) <= cfg["expected"]["date_max"]
    qc.check("silver", "date_range", in_range, f"{lo} to {hi}")

    # the source file is in production order, so fixed timestamps must never go backwards
    stamps = [r[0] for r in runs.orderBy("run_id").select(F.unix_timestamp("run_ts")).collect()]
    back = sum(b < a for a, b in zip(stamps, stamps[1:]))
    qc.check("silver", "timestamps_in_order", back == 0, f"{back} runs go back in time")

    keep_min = cfg["quality"]["min_sensors_kept"]
    qc.check("silver", "sensors_kept", len(sensors) >= keep_min, f"{len(sensors)} kept, minimum {keep_min}")
    accounted = catalog.count()
    qc.check("silver", "sensor_reconciliation", accounted == cfg["expected"]["sensors"], f"{accounted} sensors in catalog")

    pct, per_col = null_fraction(wide, sensors)
    limit = cfg["quality"]["silver_null_pct_fail"]
    qc.check("silver", "null_threshold", pct <= limit, f"{pct:.2%} missing, limit {limit:.0%}")
    warn = cfg["quality"]["sensor_null_pct_warn"]
    sparse = [c for c, p in per_col.items() if p > warn]
    qc.check("silver", "sparse_sensors", not sparse, f"{len(sparse)} kept sensors over {warn:.0%} missing", "WARN")

    n_long, want_long = long.count(), round(n_wide * len(sensors) * (1 - pct))
    qc.check("silver", "rowcount_wide_vs_long", n_long == want_long, f"long={n_long} non-null cells={want_long}")
    qc.stop_if_failed()


def check_gold(spark, cfg, qc):
    runs = spark.read.parquet(f"{cfg['paths']['silver']}/runs")
    daily = spark.read.parquet(f"{cfg['paths']['gold']}/daily_yield")

    n_runs, n_fails = runs.agg(F.count("*"), F.sum("is_fail")).first()
    g_runs, g_fails = daily.agg(F.sum("runs"), F.sum("fails")).first()
    qc.check(
        "gold",
        "daily_totals_reconcile",
        (n_runs, n_fails) == (g_runs, g_fails),
        f"runs {n_runs}={g_runs}, fails {n_fails}={g_fails}",
    )
    bad = daily.where("daily_yield not between 0 and 1 or rolling_yield not between 0 and 1").count()
    qc.check("gold", "yield_between_0_and_1", bad == 0, f"{bad} bad rows")
    qc.stop_if_failed()
