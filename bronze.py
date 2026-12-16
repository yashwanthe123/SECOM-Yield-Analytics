"""Bronze: land the raw CSV as-is. Everything stays a string, nothing is cleaned."""
from pyspark.sql import Window
from pyspark.sql import functions as F


def rename_raw(df):
    """Time -> time_raw, 0..589 -> s000..s589, Pass/Fail -> label_raw."""
    names = []
    for c in df.columns:
        if c == "Time":
            names.append("time_raw")
        elif c == "Pass/Fail":
            names.append("label_raw")
        else:
            names.append(f"s{int(c):03d}")
    return df.toDF(*names)


def build_bronze(spark, raw_path):
    df = rename_raw(spark.read.option("header", True).csv(raw_path))
    # keep the original file order: it is the only ordering we can trust,
    # and silver uses it to prove that the date fix worked
    df = df.withColumn("_pos", F.monotonically_increasing_id())
    df = df.withColumn("run_id", F.row_number().over(Window.orderBy("_pos"))).drop("_pos")
    return df.withColumn("_source_file", F.lit(raw_path.replace("\\", "/").split("/")[-1])).withColumn(
        "_ingested_at", F.current_timestamp()
    )


def run(spark, cfg, log):
    df = build_bronze(spark, cfg["paths"]["raw"])
    out = f"{cfg['paths']['bronze']}/secom_raw"
    df.write.mode("overwrite").parquet(out)
    log.info("bronze written: %s", out)
    return spark.read.parquet(out)
