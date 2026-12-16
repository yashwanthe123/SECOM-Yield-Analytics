from datetime import date

import pytest
from pyspark.sql import functions as F

from src.bronze import rename_raw
from src.gold import load_sql
from src.quality import DataQualityError, QualityChecker
from src.silver import cast_types, drop_duplicate_runs, fix_timestamp, profile_sensors
from src.utils import get_logger


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2008-07-19 11:55:00", "2008-07-19 11:55:00"),  # day > 12, was read correctly
        ("2008-01-08 02:02:00", "2008-08-01 02:02:00"),  # 1 Aug stored as 8 Jan
        ("2008-12-09 23:10:00", "2008-09-12 23:10:00"),
        ("2008-08-08 08:08:00", "2008-08-08 08:08:00"),  # same either way
    ],
)
def test_fix_timestamp(spark, raw, expected):
    df = spark.createDataFrame([(raw,)], ["t"])
    # compare as text: collect() would convert to the local timezone of the laptop
    fixed = F.date_format(fix_timestamp(F.col("t")), "yyyy-MM-dd HH:mm:ss")
    assert df.select(fixed).first()[0] == expected


def test_rename_raw(spark):
    df = spark.createDataFrame([("t", "1", "2", "-1")], ["Time", "0", "589", "Pass/Fail"])
    assert rename_raw(df).columns == ["time_raw", "s000", "s589", "label_raw"]


def test_cast_types_maps_labels(spark):
    df = spark.createDataFrame(
        [(1, "2008-07-19 11:55:00", "1.5", "-1"), (2, "2008-07-19 12:00:00", None, "1")],
        "run_id int, time_raw string, s000 string, label_raw string",
    )
    rows = cast_types(df).orderBy("run_id").collect()
    assert [r.is_fail for r in rows] == [0, 1]
    assert rows[0].s000 == 1.5 and rows[1].s000 is None


def test_duplicate_runs_keep_first(spark):
    df = spark.createDataFrame([(1, "a", 1.0), (2, "a", 1.0), (3, "a", 2.0)], ["run_id", "t", "s000"])
    assert sorted(r.run_id for r in drop_duplicate_runs(df).collect()) == [1, 3]


def test_profile_sensors(spark):
    rows = [(i, float(i), 5.0, float(i), None if i < 3 else 1.0 * i) for i in range(4)]
    df = spark.createDataFrame(rows, "run_id int, s000 double, s001 double, s002 double, s003 double")
    status = {r[0]: r[4] for r in profile_sensors(df, max_null_pct=0.5)}
    assert status == {
        "s000": "kept",
        "s001": "dropped_constant",
        "s002": "dropped_duplicate",
        "s003": "dropped_missing",
    }


def test_daily_yield_sql(spark):
    # day 1: 1 fail in 2, day 2: 0 in 2, day 10: outside the 7-day window
    rows = [(date(2008, 8, 1), 1), (date(2008, 8, 1), 0), (date(2008, 8, 2), 0), (date(2008, 8, 2), 0), (date(2008, 8, 10), 0)]
    spark.createDataFrame(rows, "run_date date, is_fail int").createOrReplaceTempView("runs")
    sql = load_sql("01_daily_yield.sql", {"rolling_days_back": 6, "warn_sigma": 2, "alarm_sigma": 3})
    out = spark.sql(sql).collect()
    assert [r.daily_yield for r in out] == [0.5, 1.0, 1.0]
    assert [r.rolling_yield for r in out] == [0.5, 0.75, 1.0]
    assert out[1].yield_change == 0.5


def test_failed_check_stops_pipeline():
    qc = QualityChecker(get_logger())
    qc.check("silver", "only_a_warning", False, "", severity="WARN")
    qc.stop_if_failed()  # warnings do not stop anything
    qc.check("silver", "broken", False, "")
    with pytest.raises(DataQualityError, match="broken"):
        qc.stop_if_failed()
