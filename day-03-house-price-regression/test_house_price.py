"""Tests for the Day 3 house price regression."""

import subprocess
import sys

import house_price
import numpy as np


def test_dataset_shape():
    x, y = house_price.make_houses()
    assert x.shape == (200, 4)
    assert y.shape == (200,)


def test_model_learns_sensible_weights():
    model = house_price.train_model()
    weights = dict(zip(house_price.FEATURES, model.coef_))
    # Bigger area and more bedrooms raise the price; older and further lower it.
    assert weights["area_sqm"] > 0
    assert weights["bedrooms"] > 0
    assert weights["age_years"] < 0
    assert weights["distance_km"] < 0
    # Weights should be close to the true rule (within the noise).
    assert 2000 < weights["area_sqm"] < 4000
    assert 10000 < weights["bedrooms"] < 30000


def test_bigger_house_costs_more():
    model = house_price.train_model()
    small = house_price.predict_price(model, 80, 2, 10, 10)
    big = house_price.predict_price(model, 250, 4, 10, 10)
    assert big > small


def test_closer_house_costs_more():
    model = house_price.train_model()
    far = house_price.predict_price(model, 150, 3, 10, 25)
    near = house_price.predict_price(model, 150, 3, 10, 2)
    assert near > far


def test_cli_one_shot_output_shape():
    result = subprocess.run(
        [sys.executable, "house_price.py", "150", "3", "10", "5"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0
    assert "R-squared:" in result.stdout
    assert "Average error:" in result.stdout
    assert "about $" in result.stdout
