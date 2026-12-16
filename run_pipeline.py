"""Run the whole pipeline: python run_pipeline.py

  --stage etl      only bronze / silver / gold
  --stage model    only models, exports and figures (needs etl to have run once)
"""
import argparse
import sys
import time

from src.quality import DataQualityError
from src.utils import get_logger, get_spark, load_config


def run_etl(cfg, log):
    from src import bronze, gold, quality, silver

    spark = get_spark()
    qc = quality.QualityChecker(log)
    try:
        bronze.run(spark, cfg, log)
        quality.check_bronze(spark, cfg, qc)
        silver.run(spark, cfg, log)
        quality.check_silver(spark, cfg, qc)
        gold.run(spark, cfg, log)
        quality.check_gold(spark, cfg, qc)
    finally:
        qc.save(cfg["paths"]["reports"])  # saved even when a check stops the run
        spark.stop()
    counts = {s: sum(r["status"] == s for r in qc.results) for s in ("PASS", "WARN", "FAIL")}
    log.info("data quality: %(PASS)d passed, %(WARN)d warnings, %(FAIL)d failed", counts)


def run_model(cfg, log):
    from src import export_powerbi, plots, train

    train.run(cfg, log)
    export_powerbi.run(cfg, log)
    plots.run(cfg, log)


def main():
    parser = argparse.ArgumentParser(description="SECOM yield analytics pipeline")
    parser.add_argument("--stage", choices=["all", "etl", "model"], default="all")
    args = parser.parse_args()

    cfg = load_config()
    log = get_logger(cfg["paths"]["logs"])
    start = time.time()
    try:
        if args.stage in ("all", "etl"):
            run_etl(cfg, log)
        if args.stage in ("all", "model"):
            run_model(cfg, log)
    except DataQualityError as e:
        log.error("pipeline stopped: %s", e)
        sys.exit(1)
    log.info("done in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
