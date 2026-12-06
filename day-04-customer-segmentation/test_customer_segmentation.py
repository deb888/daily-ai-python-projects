"""Tests for Day 4 — Customer Segmentation."""

import numpy as np

from customer_segmentation import make_customers, predict_segment, train_model


def test_make_customers_shape_and_positive():
    customers = make_customers()
    assert customers.shape == (180, 2)
    assert (customers > 0).all()


def test_kmeans_finds_three_segments():
    model, scaler, names = train_model()
    assert len(names) == 3
    assert set(names.values()) == {
        "Bargain Hunters",
        "Regular Shoppers",
        "Big Spenders",
    }
    # Each hidden group had 60 customers, so each cluster should be
    # roughly that size — none tiny, none swallowing the others.
    _, counts = np.unique(model.labels_, return_counts=True)
    assert (counts > 40).all()


def test_big_spender_lands_in_big_spenders():
    model, scaler, names = train_model()
    assert predict_segment(model, scaler, names, 950, 3) == "Big Spenders"


def test_bargain_hunter_lands_in_bargain_hunters():
    model, scaler, names = train_model()
    assert predict_segment(model, scaler, names, 150, 14) == "Bargain Hunters"
