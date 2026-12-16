"""Small helpers shared by every stage: config, logging, Spark session."""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    with open(path or ROOT / "config" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # make every path absolute so the scripts work from any folder
    cfg["paths"] = {k: str(ROOT / v) for k, v in cfg["paths"].items()}
    return cfg


def get_logger(log_dir=None):
    log = logging.getLogger("secom")
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    log.addHandler(console)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("pipeline_%Y%m%d_%H%M%S.log")
        to_file = logging.FileHandler(Path(log_dir) / name, encoding="utf-8")
        to_file.setFormatter(fmt)
        log.addHandler(to_file)
    return log


def get_spark(app_name="secom-yield"):
    from pyspark.sql import SparkSession

    # the workers must use the same interpreter as the driver (matters on Windows / venvs)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "3g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        # 590 columns makes very long plans, no need to print them
        .config("spark.sql.debug.maxToStringFields", "50")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def sensor_cols(df):
    """Sensor columns are named s000 ... s589."""
    return [c for c in df.columns if len(c) == 4 and c[0] == "s" and c[1:].isdigit()]
