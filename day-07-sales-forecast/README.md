# Day 7 — Sales Forecast (Time Series)

Can we guess next month's sales from the months before it? This project makes up 36 months of shop sales (no download needed) with three ingredients: a slow upward **trend** as the shop grows, a yearly **season** (December busy, winter quiet), and random **noise** nobody can predict. Then it forecasts two ways — a simple moving average and a linear regression — and scores both honestly on 6 months they never saw.

## How to run

```bash
pip install -r requirements.txt
python sales_forecast.py
```

It prints the honest test first (how wrong each method was on the hidden last 6 months), then a forecast for the next 6 months. Want a full year? `python sales_forecast.py 12`.

## How it works (in 5 lines)

1. The code builds 36 months of sales: base $80k + $1.2k growth per month + a smooth yearly wave peaking in December + random noise.
2. The last 6 months are hidden, and both methods must forecast them from the first 30 months only.
3. The **moving average** just says "next month looks like the last 3 months" — simple, but blind to trend and season.
4. The **regression** gets the month number (to learn the trend) plus sine/cosine of the position in the year (to learn the season as a smooth wave).
5. Both are scored by MAE — on average, how many $k they were wrong by — then regression is retrained on all 36 months to forecast ahead.

## Try it yourself

Change `window=3` in `moving_average_forecast` to `window=12` and re-run. A 12-month average smooths out the season, so the honest-test error changes — see if it gets closer to regression. Then try removing the season from the data (set `18.0` to `0.0` in `make_sales`): with no season to learn, the gap between the two methods shrinks a lot. That is the lesson — a fancier model only wins when there is a real pattern for it to learn.
