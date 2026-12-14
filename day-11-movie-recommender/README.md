# Day 11 — Movie Recommender

Recommend movies the way Netflix does at its simplest: **collaborative
filtering** — "people who liked the same movies as you also liked…".

## What it does

It keeps a small built-in table of 8 users and their 1–5 star ratings
for 12 movies. It finds the users whose taste is closest to yours
using **cosine similarity**, then predicts how much you would like the
movies you have not seen yet, as a weighted average of what those
similar users thought. It prints the top 3 recommendations for Asha,
shows her closest "taste neighbours", and then does the same for you
from a few ratings you give it.

## How to run it

```bash
pip install -r requirements.txt
python movie_recommender.py
```

To run the tests:

```bash
pytest test_movie_recommender.py -v
```

## How it works (in a few lines)

- Each user is a row of 12 numbers — their star ratings, with 0 for
  movies they never rated.
- **Cosine similarity** measures the angle between two users' rating
  rows: 1.0 means identical taste, 0 means nothing in common. Only
  movies both users rated are compared.
- To predict your rating for an unseen movie, take the ratings your
  3 closest neighbours gave it and average them, weighted by how
  similar each neighbour is to you.
- The movies with the highest predicted stars — that you have not
  already rated — are your recommendations.

## Try it yourself

Open `movie_recommender.py` and change the `my_ratings` dictionary at
the bottom of `main()` — rate the movies you actually love and hate
(1–5 stars) — then run it again and see what it recommends for you.
Try rating only comedies, or only sci-fi: how do the recommendations
and your taste neighbours change?
