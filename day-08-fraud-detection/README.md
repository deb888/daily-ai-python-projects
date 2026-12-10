# Day 8 — Fraud Detection (Anomaly Detection, Isolation Forest)

Most card transactions are boring: a modest amount, in the daytime, near home. Fraud looks different — a big amount, at 3am, far away, with several other transactions in the same hour. This project makes up 1000 transactions (950 normal, 50 fraud, no download needed) and catches the fraud **without ever showing the model the labels** — it only learns what "normal" looks like and flags the odd ones out.

## How to run

```bash
pip install -r requirements.txt
python fraud_detection.py
```

It prints how many transactions were flagged, the precision and recall of those flags (checked against the hidden true labels), and the 5 most suspicious transactions.

## How it works (in 5 lines)

1. Each transaction is 4 numbers: amount, hour of day, distance from home, and transactions in the last hour.
2. An **Isolation Forest** builds 200 random decision trees that keep splitting the data until each transaction sits alone.
3. A normal transaction is surrounded by similar ones, so it takes many splits to isolate; an odd one gets separated in very few splits — few splits means suspicious.
4. `contamination=0.05` tells the model to flag roughly the most suspicious 5% — our guess at how much fraud there is.
5. The hidden labels then score the flags: **precision** = how many flags were real fraud (false alarms annoy customers), **recall** = how much real fraud we caught (misses cost money).

## Try it yourself

Change `contamination=0.05` in `train_detector` to `0.01`, then to `0.15`, and re-run. Flagging less raises precision but lets fraud through; flagging more catches more fraud but annoys more real customers. That trade-off is the whole game in fraud detection — there is no setting that wins both, so banks pick based on which mistake costs them more.
