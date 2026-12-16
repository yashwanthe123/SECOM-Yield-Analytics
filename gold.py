"""Gold: run the SQL files in /sql against the silver tables."""
from pathlib import Path

from src.utils import ROOT

# sql file -> gold table, in the order they depend on each other
QUERIES = [
    ("01_daily_yield.sql", "daily_yield"),
    ("02_sensor_excursions.sql", "sensor_excursions"),
    ("03_sensor_weekly_trend.sql", "sensor_weekly_trend"),
    ("04_sensor_summary.sql", "sensor_summary"),
]


def sql_params(cfg):
    return {
        "rolling_days_back": cfg["drift"]["rolling_days"] - 1,
        "warn_sigma": cfg["drift"]["warn_sigma"],
        "alarm_sigma": cfg["drift"]["alarm_sigma"],
        "iqr_multiplier": cfg["excursion"]["iqr_multiplier"],
    }


def load_sql(name, params):
    text = (Path(ROOT) / "sql" / name).read_text(encoding="utf-8")
    for key, value in params.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def run(spark, cfg, log):
    silver, gold = cfg["paths"]["silver"], cfg["paths"]["gold"]
    spark.read.parquet(f"{silver}/runs").createOrReplaceTempView("runs")
    spark.read.parquet(f"{silver}/readings_long").createOrReplaceTempView("readings")
    spark.read.parquet(f"{silver}/sensor_catalog").createOrReplaceTempView("sensor_catalog")

    params = sql_params(cfg)
    for file, table in QUERIES:
        out = f"{gold}/{table}"
        spark.sql(load_sql(file, params)).coalesce(1).write.mode("overwrite").parquet(out)
        df = spark.read.parquet(out)
        df.createOrReplaceTempView(table)
        log.info("gold: %-20s %6d rows  (%s)", table, df.count(), file)
