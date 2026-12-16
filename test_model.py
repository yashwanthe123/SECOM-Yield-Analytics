import numpy as np
import pandas as pd
import pytest

from src.train import best_f1_threshold, rank_sensors, scores_at


def test_scores_at():
    s = scores_at([1, 1, 0, 0, 0], np.array([True, False, True, False, False]))
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 1, 2)
    assert s["precision"] == s["recall"] == s["f1"] == 0.5


def test_best_f1_threshold_separates_classes():
    y, score = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert best_f1_threshold(y, score) == pytest.approx(0.8)


def test_rank_sensors_finds_the_real_one():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline

    rng = np.random.default_rng(0)
    y = pd.Series(np.repeat([0, 1], [180, 20]))
    X = pd.DataFrame(rng.normal(size=(200, 5)), columns=[f"s00{i}" for i in range(5)])
    X.loc[y == 1, "s003"] += 3
    forest = make_pipeline(RandomForestClassifier(50, random_state=0)).fit(X, y)
    top = rank_sensors(X, y, forest).iloc[0]
    assert top.sensor == "s003" and top.direction == "higher in fails" and top.q_value < 0.01
