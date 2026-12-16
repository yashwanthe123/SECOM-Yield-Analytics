"""Figures used in the README and the project report."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

BLUE, RED, ORANGE, GREY, INK = "#257de0", "#dc3c3d", "#f47230", "#8a8985", "#2b2b29"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c9c8c3",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "text.color": INK,
        "figure.dpi": 150,
    }
)


def plot_drift(daily, out):
    d = daily.copy()
    d["run_date"] = pd.to_datetime(d["run_date"])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(d.run_date, d.alarm_limit * 100, color=RED, lw=1.2, ls="--", label="alarm limit (3 sigma)")
    ax.plot(d.run_date, d.warn_limit * 100, color=ORANGE, lw=1.2, ls=":", label="warning limit (2 sigma)")
    ax.plot(d.run_date, d.rolling_fail_rate * 100, color=BLUE, lw=2, label="7-day fail rate")
    alarm = d[d.drift_status == "ALARM"]
    ax.scatter(alarm.run_date, alarm.rolling_fail_rate * 100, color=RED, s=30, zorder=3, label="ALARM day")
    ax.axhline(d.baseline_fail_rate.iloc[0] * 100, color=GREY, lw=1)
    ax.text(pd.Timestamp("2008-09-10"), d.baseline_fail_rate.iloc[0] * 100 + 0.4, "average", color=GREY, ha="center")
    ax.set_ylabel("fail rate (%)")
    ax.set_ylim(0)
    ax.set_title("7-day fail rate against drift limits")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "yield_drift.png")
    plt.close(fig)


def plot_top_sensors(ranking, out, n=10):
    top = ranking.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(top.sensor, top.forest_importance * 100, color=BLUE, height=0.6)
    for i, v in enumerate(top.forest_importance * 100):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlabel("share of Random Forest importance (%)")
    ax.set_title(f"Top {n} sensors linked to failed runs (best combined rank on top)")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(out / "top_sensors.png")
    plt.close(fig)


def plot_precision_recall(runs, out):
    test = runs[runs.split == "test"]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for col, color, name in [
        ("fail_probability", BLUE, "classifier"),
        ("anomaly_score", ORANGE, "Isolation Forest (no labels)"),
    ]:
        p, r, _ = precision_recall_curve(test.is_fail, test[col])
        ax.plot(r, p, color=color, lw=2, label=name)
    ax.axhline(test.is_fail.mean(), color=GREY, lw=1, ls="--", label="random guessing")
    ax.set_xlabel("recall (share of failed runs caught)")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision and recall on the test set")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "precision_recall.png")
    plt.close(fig)


def run(cfg, log):
    gold, out = Path(cfg["paths"]["gold"]), Path(cfg["paths"]["reports"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plot_drift(pd.read_parquet(gold / "daily_yield"), out)
    plot_top_sensors(pd.read_parquet(gold / "sensor_ranking.parquet"), out)
    plot_precision_recall(pd.read_parquet(gold / "runs_scored.parquet"), out)
    log.info("figures written: %s", out)
