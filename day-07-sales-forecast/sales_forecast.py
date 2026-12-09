"""Day 7 — Sales Forecast (Time Series).

Can we guess next month's sales from the months before it? This
project makes up 36 months of shop sales with three ingredients:
a slow upward trend, a yearly season (December busy, winter quiet),
and random noise. Then it forecasts two ways and compares them:

1. Moving average — "next month will look like the last 3 months".
2. Linear regression — learns the trend and the season separately.

The last 6 months are hidden first, so both methods are scored
honestly on months they never saw. Then the winner's idea is
retrained on all 36 months to forecast the next 6.

Run it:
    python sales_forecast.py        # forecast the next 6 months
    python sales_forecast.py 12     # forecast the next 12 months
"""

import sys

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def make_sales(months=36, seed=42):
    """Build `months` of made-up monthly sales (in thousands of $).

    Sales = base + trend + season + noise. The trend adds about
    $1.2k every month as the shop slowly grows. The season is a
    smooth yearly wave peaking in December. The noise is the part
    nobody can predict — weather, luck, a viral post.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(months)
    base = 80.0
    trend = 1.2 * t
    season = 18.0 * np.sin(2 * np.pi * (t - 8) / 12)  # peak in Dec
    noise = rng.normal(0, 4.0, size=months)
    return base + trend + season + noise


def month_label(t):
    """Label for month index t, e.g. t=0 -> 'Year 1 Jan'."""
    return f"Year {t // 12 + 1} {MONTHS[t % 12]}"


def moving_average_forecast(sales, horizon=6, window=3):
    """Forecast by averaging the last `window` months.

    Each forecast month is then fed back in, so the average slowly
    drifts. Simple, but it cannot see a trend or a season coming —
    it always predicts 'more of the recent same'.
    """
    history = list(sales)
    forecast = []
    for _ in range(horizon):
        nxt = float(np.mean(history[-window:]))
        forecast.append(nxt)
        history.append(nxt)
    return np.array(forecast)


def time_features(t_values):
    """Turn month numbers into features the regression can learn from.

    - t itself: lets the model learn the upward trend.
    - sin/cos of the position in the year: lets it learn the season
      as a smooth wave (Decembers high, winters low) without needing
      a separate column for every month.
    """
    t = np.asarray(t_values, dtype=float)
    angle = 2 * np.pi * t / 12
    return np.column_stack([t, np.sin(angle), np.cos(angle)])


def regression_forecast(sales, horizon=6, start=0):
    """Fit linear regression on `sales` (starting at month `start`)
    and forecast the next `horizon` months after it."""
    t_train = np.arange(start, start + len(sales))
    model = LinearRegression()
    model.fit(time_features(t_train), sales)
    t_future = np.arange(start + len(sales), start + len(sales) + horizon)
    return model.predict(time_features(t_future))


def evaluate_holdout(sales, holdout=6):
    """Hide the last `holdout` months and score both methods on them.

    Returns (moving_average_mae, regression_mae). MAE = mean absolute
    error: on average, how many $k the forecast was wrong by.
    Lower is better.
    """
    train, actual = sales[:-holdout], sales[-holdout:]
    ma_forecast = moving_average_forecast(train, horizon=holdout)
    reg_forecast = regression_forecast(train, horizon=holdout)
    return (mean_absolute_error(actual, ma_forecast),
            mean_absolute_error(actual, reg_forecast))


def main():
    horizon = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    sales = make_sales()

    print(f"Sales history: {len(sales)} months "
          f"({month_label(0)} to {month_label(len(sales) - 1)})")
    print(f"  First month: ${sales[0]:.1f}k   "
          f"Last month: ${sales[-1]:.1f}k   "
          f"Best month: ${sales.max():.1f}k\n")

    ma_mae, reg_mae = evaluate_holdout(sales, holdout=6)
    print("Honest test — hide the last 6 months, forecast them, compare:")
    print(f"  Moving average (last 3 months): wrong by ${ma_mae:.1f}k on average")
    print(f"  Regression (trend + season):    wrong by ${reg_mae:.1f}k on average")
    winner = "regression" if reg_mae < ma_mae else "moving average"
    print(f"  Winner: {winner}\n")

    forecast = regression_forecast(sales, horizon=horizon)
    print(f"Forecast for the next {horizon} months (regression, "
          f"trained on all {len(sales)} months):")
    for i, value in enumerate(forecast):
        print(f"  {month_label(len(sales) + i)}: ${value:.1f}k")


if __name__ == "__main__":
    main()
