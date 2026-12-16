"""Write the small CSV files that the Power BI report reads."""
from pathlib import Path

import pandas as pd


def run(cfg, log):
    gold = Path(cfg["paths"]["gold"])
    out = Path(cfg["paths"]["powerbi"])
    out.mkdir(parents=True, exist_ok=True)

    daily = pd.read_parquet(gold / "daily_yield")
    runs = pd.read_parquet(gold / "runs_scored.parquet")
    ranking = pd.read_parquet(gold / "sensor_ranking.parquet").head(cfg["model"]["top_sensors"])
    weekly = pd.read_parquet(gold / "sensor_weekly_trend")
    summary = pd.read_parquet(gold / "sensor_summary")

    # only the top sensors are needed, all 446 would just slow the report down
    ranking = ranking.merge(summary[["sensor", "excursions", "failed_excursions", "fail_rate_when_out"]], on="sensor")
    weekly = weekly[weekly.sensor.isin(ranking.sensor)].sort_values(["sensor", "week_start"])
    # plain yyyy-MM-dd HH:mm:ss, otherwise the timezone suffix trips up Power BI
    runs["run_ts"] = pd.to_datetime(runs["run_ts"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d %H:%M:%S")

    tables = {"daily_yield": daily, "runs_scored": runs, "sensor_ranking": ranking, "sensor_weekly_trend": weekly}
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
        log.info("power bi: %-20s %5d rows", name, len(df))
