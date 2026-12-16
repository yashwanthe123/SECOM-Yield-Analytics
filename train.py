"""Models: Isolation Forest for anomalies, a classifier for pass/fail, and a sensor ranking.

Evaluation rules used here, because 104 fails in 1,567 runs makes it easy to fool yourself:
  * the test set is split off first and only used once, at the end
  * imputing and scaling are fitted inside the sklearn pipeline (training rows only)
  * the model and its threshold are chosen from out-of-fold predictions on the training set
  * accuracy is not reported as a goal: always saying "pass" already scores 93%
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_data(cfg):
    silver = cfg["paths"]["silver"]
    runs = pd.read_parquet(f"{silver}/runs").sort_values("run_id")
    wide = pd.read_parquet(f"{silver}/readings_wide")
    df = runs.merge(wide, on="run_id", validate="one_to_one").reset_index(drop=True)
    sensors = [c for c in wide.columns if c != "run_id"]
    return df, sensors


def candidates(seed):
    """Each model with and without class weights, so the effect of weighting is visible."""

    def logreg(weight):
        return make_pipeline(
            SimpleImputer(strategy="median"),
            VarianceThreshold(),  # a few sensors can be flat inside a single fold
            StandardScaler(),
            SelectKBest(f_classif, k=40),
            LogisticRegression(C=0.05, class_weight=weight, max_iter=2000),
        )

    def forest(weight):
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=500, min_samples_leaf=5, class_weight=weight, n_jobs=-1, random_state=seed
            ),
        )

    return {
        "logreg_unweighted": logreg(None),
        "logreg_weighted": logreg("balanced"),
        "forest_unweighted": forest(None),
        "forest_weighted": forest("balanced_subsample"),
    }


def best_f1_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[f1[:-1].argmax()])


def scores_at(y, flag):
    p, r, f, _ = precision_recall_fscore_support(y, flag, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def compare_models(X, y, X_test, y_test, cfg):
    seed = cfg["model"]["seed"]
    cv = StratifiedKFold(cfg["model"]["cv_folds"], shuffle=True, random_state=seed)
    rows, fitted = [], {}
    for name, model in candidates(seed).items():
        oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        threshold = best_f1_threshold(y, oof)
        model.fit(X, y)
        test = model.predict_proba(X_test)[:, 1]
        fitted[name] = {"model": model, "oof": oof, "test": test, "threshold": threshold}
        rows.append(
            {
                "model": name,
                "cv_avg_precision": average_precision_score(y, oof),
                "cv_roc_auc": roc_auc_score(y, oof),
                "threshold": threshold,
                "test_avg_precision": average_precision_score(y_test, test),
                "test_roc_auc": roc_auc_score(y_test, test),
                "f1_at_0.5": scores_at(y_test, test >= 0.5)["f1"],
                "recall_at_0.5": scores_at(y_test, test >= 0.5)["recall"],
                **scores_at(y_test, test >= threshold),
            }
        )
    return pd.DataFrame(rows), fitted


def bootstrap_f1(y, flag, seed, n=2000):
    """95% interval for F1. With so few fails in the test set one number is not enough."""
    rng = np.random.default_rng(seed)
    y, flag = np.asarray(y), np.asarray(flag)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        tp = (y[i] & flag[i]).sum()
        out.append(2 * tp / max(y[i].sum() + flag[i].sum(), 1))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def fit_anomaly_detector(X_train, X_all, cfg):
    """Unsupervised: never sees the labels. Higher score = stranger run."""
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        IsolationForest(
            n_estimators=500, contamination=cfg["model"]["contamination"], random_state=cfg["model"]["seed"], n_jobs=-1
        ),
    )
    model.fit(X_train)
    return model, -model.decision_function(X_all), model.predict(X_all) == -1


def time_split_check(df, sensors, name, cfg):
    """Train on the first 75% of runs, test on the last 25%: closer to real use than a random split."""
    cut = int(len(df) * (1 - cfg["model"]["test_size"]))
    past, future = df.iloc[:cut], df.iloc[cut:]
    seed = cfg["model"]["seed"]
    cv = StratifiedKFold(cfg["model"]["cv_folds"], shuffle=True, random_state=seed)
    model = candidates(seed)[name]
    oof = cross_val_predict(model, past[sensors], past.is_fail, cv=cv, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(past.is_fail, oof)
    score = model.fit(past[sensors], past.is_fail).predict_proba(future[sensors])[:, 1]
    return {
        "train_fail_rate": float(past.is_fail.mean()),
        "test_fail_rate": float(future.is_fail.mean()),
        "test_roc_auc": float(roc_auc_score(future.is_fail, score)),
        "test_avg_precision": float(average_precision_score(future.is_fail, score)),
        **scores_at(future.is_fail, score >= threshold),
    }


def rank_sensors(X, y, forest):
    """Average of two ranks: Random Forest importance and a Mann-Whitney test per sensor.

    The forest can pick up combinations but is noisy with few fails; the test looks at one
    sensor at a time but comes with a p-value. Sensors that both agree on are more believable.
    """
    fail, ok = X[y == 1], X[y == 0]
    rows = []
    for c in X.columns:
        a, b = fail[c].dropna(), ok[c].dropna()
        u, p = mannwhitneyu(a, b)
        rows.append({"sensor": c, "auc": u / (len(a) * len(b)), "p_value": p})
    out = pd.DataFrame(rows)
    out["q_value"] = false_discovery_control(out["p_value"])  # 446 tests, so correct for that
    out["separation"] = (out["auc"] - 0.5).abs() * 2
    out["direction"] = np.where(out["auc"] > 0.5, "higher in fails", "lower in fails")
    out["forest_importance"] = forest[-1].feature_importances_
    out["avg_rank"] = (
        out["forest_importance"].rank(ascending=False) + out["separation"].rank(ascending=False)
    ) / 2
    out = out.sort_values(["avg_rank", "p_value"]).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    return out


def run(cfg, log):
    df, sensors = load_data(cfg)
    X, y = df[sensors], df["is_fail"]
    m = cfg["model"]
    train_idx, test_idx = train_test_split(df.index, test_size=m["test_size"], stratify=y, random_state=m["seed"])
    X_train, y_train, X_test, y_test = X.loc[train_idx], y.loc[train_idx], X.loc[test_idx], y.loc[test_idx]
    log.info("train: %d runs (%d fails), test: %d runs (%d fails)", len(y_train), y_train.sum(), len(y_test), y_test.sum())

    comparison, fitted = compare_models(X_train, y_train, X_test, y_test, cfg)
    best = comparison.sort_values("cv_avg_precision", ascending=False).iloc[0]["model"]
    chosen = fitted[best]
    flag_test = chosen["test"] >= chosen["threshold"]
    final = comparison.set_index("model").loc[best]
    log.info(
        "classifier: %s | test precision %.3f recall %.3f F1 %.3f ROC-AUC %.3f",
        best, final.precision, final.recall, final.f1, final.test_roc_auc,
    )

    _, anomaly_score, anomaly_flag = fit_anomaly_detector(X_train, X, cfg)
    anomaly_score, anomaly_flag = pd.Series(anomaly_score, df.index), pd.Series(anomaly_flag, df.index)
    anomaly = {
        "alerts_all_runs": int(anomaly_flag.sum()),
        "fail_rate_in_alerts": float(y[anomaly_flag].mean()),
        "fail_rate_in_rest": float(y[~anomaly_flag].mean()),
        "test_roc_auc": float(roc_auc_score(y_test, anomaly_score[test_idx])),
        **scores_at(y_test, anomaly_flag[test_idx]),
    }
    log.info("isolation forest: test precision %.3f recall %.3f F1 %.3f", *[anomaly[k] for k in ("precision", "recall", "f1")])

    in_time = time_split_check(df, sensors, best, cfg)
    log.info("time-based split: ROC-AUC %.3f F1 %.3f", in_time["test_roc_auc"], in_time["f1"])

    forest = fitted["forest_weighted"]["model"]
    ranking = rank_sensors(X_train, y_train, forest)
    log.info("top sensors: %s", ", ".join(ranking.sensor.head(5)))

    # every run gets a score from a model that did not train on it
    scored = df[["run_id", "run_ts", "run_date", "is_fail"]].copy()
    scored["split"] = np.where(scored.index.isin(test_idx), "test", "train")
    scored["fail_probability"] = pd.concat([pd.Series(chosen["oof"], train_idx), pd.Series(chosen["test"], test_idx)])
    scored["predicted_fail"] = (scored["fail_probability"] >= chosen["threshold"]).astype(int)
    scored["anomaly_score"] = anomaly_score
    scored["anomaly_alert"] = anomaly_flag.astype(int)

    metrics = {
        "best_model": best,
        "train_runs": len(y_train),
        "train_fails": int(y_train.sum()),
        "test_runs": len(y_test),
        "test_fails": int(y_test.sum()),
        "classifier": {k: (v if isinstance(v, str) else float(v)) for k, v in final.items()},
        "classifier_f1_95ci": bootstrap_f1(y_test, flag_test.astype(int), m["seed"]),
        "flag_everything_f1": float(2 * y_test.mean() / (1 + y_test.mean())),
        "isolation_forest": anomaly,
        "time_split": in_time,
        "sensors_significant_fdr_10pct": int((ranking.q_value < 0.10).sum()),
        "sensors_significant_fdr_5pct": int((ranking.q_value < 0.05).sum()),
    }

    gold, reports = Path(cfg["paths"]["gold"]), Path(cfg["paths"]["reports"])
    gold.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(gold / "runs_scored.parquet", index=False)
    ranking.to_parquet(gold / "sensor_ranking.parquet", index=False)
    comparison.round(4).to_csv(reports / "model_comparison.csv", index=False)
    ranking.head(m["top_sensors"]).to_csv(reports / "top_sensors.csv", index=False, float_format="%.4g")
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
