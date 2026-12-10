"""Tests for Day 8 — Fraud Detection."""

import numpy as np

from fraud_detection import (
    anomaly_scores,
    evaluate,
    feature_matrix,
    flag_transactions,
    make_transactions,
    train_detector,
)


def test_make_transactions_shape_and_labels():
    X, y = make_transactions(n_normal=950, n_fraud=50)
    assert X.shape == (1000, 4)
    assert y.sum() == 50
    assert np.all(X >= 0)


def test_fraud_looks_different_on_average():
    X, y = make_transactions()
    # Fraud spends more and happens further from home, on average.
    assert X[y == 1, 0].mean() > X[y == 0, 0].mean()
    assert X[y == 1, 2].mean() > X[y == 0, 2].mean()


def test_feature_matrix_logs_amount_and_distance_only():
    X = np.array([[99.0, 13.0, 9.0, 1.0]])
    out = feature_matrix(X)
    assert np.isclose(out[0, 0], np.log(100))
    assert out[0, 1] == 13.0
    assert np.isclose(out[0, 2], np.log(10))
    assert out[0, 3] == 1.0


def test_detector_catches_most_fraud():
    X, y = make_transactions()
    model = train_detector(X)
    flagged = flag_transactions(model, X)
    precision, recall = evaluate(y, flagged)
    # The fraud pattern is strong, so both should be high.
    assert recall >= 0.8
    assert precision >= 0.8


def test_obvious_fraud_scores_more_suspicious_than_normal():
    X, _ = make_transactions()
    model = train_detector(X)
    normal = np.array([[40.0, 13.0, 3.0, 1.0]])     # lunch near home
    dodgy = np.array([[900.0, 3.0, 2000.0, 8.0]])   # 3am, far away, rapid
    assert anomaly_scores(model, dodgy)[0] < anomaly_scores(model, normal)[0]
    assert flag_transactions(model, dodgy)[0]
    assert not flag_transactions(model, normal)[0]
