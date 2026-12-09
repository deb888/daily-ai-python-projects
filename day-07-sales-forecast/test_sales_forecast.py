"""Tests for Day 7 — Sales Forecast."""

import numpy as np

from sales_forecast import (
    evaluate_holdout,
    make_sales,
    month_label,
    moving_average_forecast,
    regression_forecast,
    time_features,
)


def test_make_sales_shape_and_growth():
    sales = make_sales(months=36)
    assert len(sales) == 36
    # The trend means year 3 sells more than year 1 on average.
    assert sales[-12:].mean() > sales[:12].mean()


def test_month_label():
    assert month_label(0) == "Year 1 Jan"
    assert month_label(11) == "Year 1 Dec"
    assert month_label(12) == "Year 2 Jan"


def test_moving_average_on_flat_sales():
    sales = np.array([10.0, 10.0, 10.0, 10.0])
    forecast = moving_average_forecast(sales, horizon=3, window=3)
    assert np.allclose(forecast, [10.0, 10.0, 10.0])


def test_time_features_shape():
    features = time_features([0, 1, 2])
    assert features.shape == (3, 3)


def test_regression_beats_moving_average_on_holdout():
    sales = make_sales()
    ma_mae, reg_mae = evaluate_holdout(sales, holdout=6)
    # With a real trend + season in the data, regression should win.
    assert reg_mae < ma_mae
    assert reg_mae < 8.0  # reasonably close in $k


def test_forecast_length_and_sanity():
    sales = make_sales()
    forecast = regression_forecast(sales, horizon=6)
    assert len(forecast) == 6
    assert np.all(forecast > 0)
