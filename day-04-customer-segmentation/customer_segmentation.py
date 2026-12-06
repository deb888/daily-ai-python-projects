"""Day 4 — Customer Segmentation (K-Means Clustering).

A shop has 180 customers but no labels — nobody told us who is who.
K-Means groups them by behaviour: how much they spend each month and
how often they visit. This is unsupervised learning: the model finds
the groups by itself.

Run it:
    python customer_segmentation.py 900 3    # spends $900/month, 3 visits
    python customer_segmentation.py          # interactive mode
"""

import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURES = ["monthly_spend", "visits_per_month"]

# The three hidden customer types in our fake data:
# (average monthly spend $, average visits per month)
HIDDEN_GROUPS = [
    (150, 14),   # bargain hunters: little money, come often
    (450, 8),    # regular shoppers: middle of everything
    (950, 3),    # big spenders: lots of money, rarely come
]

# Names we give the clusters afterwards, ordered by average spend.
SEGMENT_NAMES = ["Bargain Hunters", "Regular Shoppers", "Big Spenders"]


def make_customers(n_per_group=60, seed=42):
    """Build 180 fake customers from the three hidden groups.

    Nobody gives the model these group labels — it only sees the
    spend and visit numbers, and has to find the groups itself.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for spend, visits in HIDDEN_GROUPS:
        group_spend = rng.normal(spend, 60, size=n_per_group)
        group_visits = rng.normal(visits, 1.5, size=n_per_group)
        rows.append(np.column_stack([group_spend, group_visits]))
    customers = np.vstack(rows)
    rng.shuffle(customers)  # mix the groups together, like real data
    return np.clip(customers, 1, None)  # no negative spend or visits


def train_model(k=3):
    """Group the customers into k clusters with K-Means.

    Spend is in hundreds of dollars, visits are small numbers, so we
    scale both to the same size first — otherwise spend would shout
    over visits and the grouping would ignore visits completely.
    """
    customers = make_customers()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers)

    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(scaled)

    # Cluster numbers (0, 1, 2) mean nothing by themselves, so we name
    # each cluster by its average spend: lowest = Bargain Hunters, etc.
    centres = scaler.inverse_transform(model.cluster_centers_)
    order = np.argsort(centres[:, 0])  # cluster ids sorted by spend
    names = {cluster: SEGMENT_NAMES[rank] for rank, cluster in enumerate(order)}

    print(f"Customers in the data: {len(customers)}")
    print(f"K-Means found {k} segments:\n")
    for cluster in order:
        members = customers[labels == cluster]
        print(f"  {names[cluster]:<18} {len(members):>3} customers, "
              f"avg spend ${members[:, 0].mean():>6,.0f}/month, "
              f"avg {members[:, 1].mean():.1f} visits/month")
    return model, scaler, names


def predict_segment(model, scaler, names, monthly_spend, visits_per_month):
    """Which segment does one new customer belong to?"""
    customer = np.array([[monthly_spend, visits_per_month]], dtype=float)
    cluster = model.predict(scaler.transform(customer))[0]
    return names[cluster]


def main():
    model, scaler, names = train_model()

    if len(sys.argv) == 3:
        spend, visits = (float(v) for v in sys.argv[1:])
    else:
        if len(sys.argv) > 1:
            print("Usage: python customer_segmentation.py <monthly_spend> <visits_per_month>")
            return
        print("\nDescribe a customer and I will put them in a segment:")
        spend = float(input("  Monthly spend ($): "))
        visits = float(input("  Visits per month: "))

    segment = predict_segment(model, scaler, names, spend, visits)
    print(f"\nSpends ${spend:,.0f}/month, {visits:.0f} visits/month -> {segment}")


if __name__ == "__main__":
    main()
