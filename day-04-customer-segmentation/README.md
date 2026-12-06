# Day 4 — Customer Segmentation (K-Means Clustering)

A shop has 180 customers, but nobody labelled them. This project groups them into **3 segments** by behaviour — monthly spend and visits per month — using **K-Means clustering**. The model finds the groups by itself; this is called *unsupervised learning*.

## How to run

```bash
pip install -r requirements.txt
python customer_segmentation.py 900 3
```

That means: a customer who spends $900 a month and visits 3 times. The program prints the 3 segments it found, then tells you which segment this customer belongs to.

Or interactive mode (it asks you the questions):

```bash
python customer_segmentation.py
```

## How it works (in 5 lines)

1. The code makes up 180 fake customers from 3 hidden types — bargain hunters (low spend, many visits), regular shoppers (middle), and big spenders (high spend, few visits) — then shuffles them together and hides the labels.
2. Spend is in hundreds of dollars but visits are small numbers, so both are scaled to the same size first; otherwise spend would drown out visits completely.
3. **K-Means** picks 3 centre points, puts every customer in the group whose centre is closest, moves each centre to the middle of its group, and repeats until the groups stop changing.
4. Cluster numbers like 0, 1, 2 mean nothing, so we name each cluster by its average spend: lowest becomes "Bargain Hunters", highest becomes "Big Spenders".
5. A new customer is placed in whichever segment's centre they are closest to.

## Try it yourself

Change `k=3` to `k=2` or `k=5` in `train_model()` and re-run — with 2 clusters, which two groups get merged? With 5, which group gets split in half? Real shops don't know the right number of segments either; trying a few values of *k* and seeing which grouping makes sense is exactly how it's done in practice.
