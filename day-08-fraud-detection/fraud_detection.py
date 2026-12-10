"""Day 8 — Fraud Detection (Anomaly Detection, Isolation Forest).

Most card transactions are boring: a modest amount, in the daytime,
near home. Fraud looks different — a big amount, at 3am, far away,
with several other transactions in the same hour.

We never tell the model which transactions are fraud. Instead an
Isolation Forest learns what "normal" looks like and flags the
transactions that are easiest to isolate from the crowd — the odd
ones out. The true labels are kept hidden and only used afterwards
to check how well the flags did.

Run it:
    python fraud_detection.py
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score

# Each transaction is described by 4 numbers, in this order.
FEATURES = ["amount ($)", "hour of day", "distance from home (km)",
            "transactions in the last hour"]


def make_transactions(n_normal=950, n_fraud=50, seed=42):
    """Build made-up transactions. Returns (X, y).

    X has one row per transaction with the 4 FEATURES above.
    y is 1 for fraud, 0 for normal — hidden from the model and
    only used to score it afterwards.
    """
    rng = np.random.default_rng(seed)

    normal = np.column_stack([
        rng.lognormal(mean=np.log(45), sigma=0.6, size=n_normal),   # ~$45
        np.clip(rng.normal(13, 3.5, size=n_normal), 6, 22),          # daytime
        rng.exponential(scale=8, size=n_normal),                     # near home
        rng.poisson(1, size=n_normal),                               # calm pace
    ])
    fraud = np.column_stack([
        rng.lognormal(mean=np.log(500), sigma=0.7, size=n_fraud),    # ~$500
        rng.uniform(0, 5, size=n_fraud),                             # middle of night
        rng.uniform(200, 3000, size=n_fraud),                        # far from home
        rng.poisson(6, size=n_fraud) + 2,                            # rapid fire
    ])

    X = np.vstack([normal, fraud])
    y = np.array([0] * n_normal + [1] * n_fraud)
    order = rng.permutation(len(X))  # shuffle so fraud is not all at the end
    return X[order], y[order]


def feature_matrix(X):
    """Squash the two very wide-ranging columns with log1p.

    Amounts and distances run from tiny to thousands; the log keeps
    one huge value from dominating, so "10x bigger" counts the same
    whether it is $5 -> $50 or $50 -> $500.
    """
    X = np.asarray(X, dtype=float).copy()
    X[:, 0] = np.log1p(X[:, 0])  # amount
    X[:, 2] = np.log1p(X[:, 2])  # distance
    return X


def train_detector(X, contamination=0.05):
    """Fit an Isolation Forest on transactions X (no labels used).

    contamination is our guess at what fraction of transactions are
    odd — here 5%, matching the 50 frauds in 1000 transactions.
    The forest builds random decision trees; an odd transaction gets
    separated from the rest in very few splits, a normal one needs
    many. Few splits = suspicious.
    """
    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=42)
    model.fit(feature_matrix(X))
    return model


def flag_transactions(model, X):
    """Return a boolean array: True where the model flags fraud."""
    return model.predict(feature_matrix(X)) == -1  # -1 means anomaly


def anomaly_scores(model, X):
    """Suspicion score per transaction — lower means more suspicious."""
    return model.score_samples(feature_matrix(X))


def evaluate(y_true, flagged):
    """Score the flags against the hidden true labels.

    Returns (precision, recall):
    - precision: of the transactions we flagged, how many were fraud?
      Low precision = annoying false alarms for real customers.
    - recall: of the real frauds, how many did we catch?
      Low recall = fraud slipping through.
    """
    return (precision_score(y_true, flagged, zero_division=0),
            recall_score(y_true, flagged, zero_division=0))


def main():
    X, y = make_transactions()
    print(f"Transactions: {len(X)} ({y.sum()} hidden frauds, "
          f"{len(X) - y.sum()} normal)\n")

    model = train_detector(X)          # labels never shown to the model
    flagged = flag_transactions(model, X)
    precision, recall = evaluate(y, flagged)

    print(f"Flagged as suspicious: {flagged.sum()}")
    print(f"  Precision: {precision:.0%} of flags were real fraud")
    print(f"  Recall:    {recall:.0%} of real fraud was caught\n")

    scores = anomaly_scores(model, X)
    print("5 most suspicious transactions:")
    for i in np.argsort(scores)[:5]:
        amount, hour, distance, pace = X[i]
        truth = "FRAUD" if y[i] == 1 else "normal (false alarm)"
        print(f"  ${amount:7.0f} at {int(hour):02d}:00, "
              f"{distance:6.0f} km from home, {int(pace)} txns/hour "
              f"-> {truth}")


if __name__ == "__main__":
    main()
