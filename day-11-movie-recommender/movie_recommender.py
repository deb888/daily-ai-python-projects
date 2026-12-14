"""
Day 11 — Movie Recommender (collaborative filtering)

What it does
------------
Recommends movies the way Netflix does at its simplest: "people who
liked the same movies as you also liked...". It keeps a small built-in
table of users and their 1-5 star ratings for 12 movies, finds the
users most similar to you with cosine similarity, and predicts how
much you would like the movies you have not seen yet.

How to run it
-------------
    pip install -r requirements.txt
    python movie_recommender.py

It prints the top recommendations for one user, shows who their
closest "taste neighbours" are, and lets you rate a few movies
yourself to get personal recommendations.
"""

import numpy as np

# 12 movies. Keep the list small so the whole idea fits on one screen.
MOVIES = [
    "The Shawshank Redemption",
    "The Dark Knight",
    "Inception",
    "Interstellar",
    "Pulp Fiction",
    "Forrest Gump",
    "The Matrix",
    "Toy Story",
    "Spirited Away",
    "Parasite",
    "Dune",
    "La La Land",
]

# Short 4-letter codes used in the printed table.
CODES = ["SHAW", "DARK", "INCP", "INTR", "PULP", "FORR", "MATR", "TOY", "SPIR", "PARA", "DUNE", "LALA"]

# Users and their ratings, 1-5 stars. 0 means "not watched / not rated".
# Each row is one user, each column is one movie, in the order above.
# Nobody has seen everything — the gaps are what we recommend into.
USERS = ["Asha", "Ravi", "Meera", "Arjun", "Priya", "Karan", "Sara", "Vikram"]

RATINGS = np.array(
    [
        # Shaw, Dark, Incep, Inter, Pulp, Forr, Matr, Toy, Spir, Para, Dune, LaLa
        [5, 5, 4, 5, 3, 4, 4, 0, 3, 4, 4, 0],  # Asha
        [4, 5, 5, 4, 2, 3, 5, 1, 0, 3, 5, 0],  # Ravi
        [5, 3, 3, 4, 4, 5, 0, 5, 5, 4, 2, 5],  # Meera
        [3, 4, 5, 5, 3, 2, 5, 2, 1, 0, 5, 0],  # Arjun
        [4, 2, 2, 3, 5, 5, 1, 4, 5, 5, 0, 4],  # Priya
        [5, 4, 4, 4, 4, 3, 3, 3, 2, 4, 3, 3],  # Karan
        [2, 3, 3, 2, 4, 4, 2, 5, 5, 3, 0, 5],  # Sara
        [4, 5, 4, 5, 2, 2, 4, 0, 2, 2, 5, 0],  # Vikram
    ],
    dtype=float,
)


def cosine_similarity(vec_a, vec_b):
    """How alike two rating rows are: 1 = identical taste, 0 = nothing in common.

    Only movies both users rated count; unrated movies (0) are ignored.
    """
    both_rated = (vec_a > 0) & (vec_b > 0)
    if not both_rated.any():
        return 0.0
    a = vec_a[both_rated]
    b = vec_b[both_rated]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def similar_users(ratings, user_index, top_n=3):
    """Return the `top_n` most similar other users as (name, similarity) pairs."""
    target = ratings[user_index]
    scores = [
        (USERS[i], cosine_similarity(target, ratings[i]))
        for i in range(len(USERS))
        if i != user_index
    ]
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:top_n]


def predict_ratings(ratings, user_index, neighbours=None):
    """Predict a rating (1-5) for every movie the user has not rated.

    Each prediction is a weighted average of the neighbours' ratings,
    weighted by how similar each neighbour is to the user. Movies the
    user already rated get a prediction of 0 (no need to recommend them).
    """
    if neighbours is None:
        neighbours = similar_users(ratings, user_index, top_n=3)
    neighbour_rows = [USERS.index(name) for name, _ in neighbours]
    weights = np.array([score for _, score in neighbours])

    predicted = np.zeros(len(MOVIES))
    for movie in range(len(MOVIES)):
        if ratings[user_index, movie] > 0:
            continue  # already watched — nothing to predict
        neighbour_ratings = ratings[neighbour_rows, movie]
        rated = neighbour_ratings > 0
        if not rated.any() or weights[rated].sum() == 0:
            continue
        predicted[movie] = float(
            np.dot(weights[rated], neighbour_ratings[rated]) / weights[rated].sum()
        )
    return predicted


def recommend(ratings, user_index, top_n=3):
    """Return the `top_n` best unseen movies as (title, predicted stars) pairs."""
    predicted = predict_ratings(ratings, user_index)
    ranked = sorted(
        ((MOVIES[i], predicted[i]) for i in range(len(MOVIES)) if predicted[i] > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_n]


def recommend_for_new_user(my_ratings, top_n=3):
    """Recommend movies for a brand-new user from their own ratings.

    `my_ratings` is a dict like {"Inception": 5, "Toy Story": 2}.
    The new user's row is added to the table, then the same
    collaborative-filtering steps run on top of it.
    """
    row = np.zeros(len(MOVIES))
    for title, stars in my_ratings.items():
        if title in MOVIES:
            row[MOVIES.index(title)] = stars
    extended_ratings = np.vstack([RATINGS, row])
    extended_users = USERS + ["You"]

    target = extended_ratings[-1]
    scores = [
        (extended_users[i], cosine_similarity(target, extended_ratings[i]))
        for i in range(len(USERS))
    ]
    scores.sort(key=lambda item: item[1], reverse=True)
    neighbours = scores[:3]

    neighbour_rows = [USERS.index(name) for name, _ in neighbours]
    weights = np.array([score for _, score in neighbours])
    predicted = np.zeros(len(MOVIES))
    for movie in range(len(MOVIES)):
        if row[movie] > 0:
            continue
        neighbour_ratings = RATINGS[neighbour_rows, movie]
        rated = neighbour_ratings > 0
        if rated.any() and weights[rated].sum() > 0:
            predicted[movie] = float(
                np.dot(weights[rated], neighbour_ratings[rated]) / weights[rated].sum()
            )
    ranked = sorted(
        ((MOVIES[i], predicted[i]) for i in range(len(MOVIES)) if predicted[i] > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_n], neighbours


def show_ratings_table():
    """Print the whole ratings table so the data is visible."""
    print("Ratings (1-5 stars, - = not rated):\n")
    print("User".ljust(8) + "".join(code.ljust(6) for code in CODES))
    for name, row in zip(USERS, RATINGS):
        cells = "".join((f"{int(v)}" if v > 0 else "-").ljust(6) for v in row)
        print(name.ljust(8) + cells)
    print()
    for code, title in zip(CODES, MOVIES):
        print(f"  {code} = {title}")


def main():
    show_ratings_table()

    # Pick one user and recommend movies for them.
    user = "Asha"
    user_index = USERS.index(user)
    print(f"\nRecommendations for {user}:")
    neighbours = similar_users(RATINGS, user_index)
    print("  Closest taste neighbours:")
    for name, score in neighbours:
        print(f"    {name}: similarity {score:.2f}")
    for title, stars in recommend(RATINGS, user_index):
        print(f"  -> {title}  (predicted {stars:.1f} stars)")

    # Now try it with your own ratings — change these and re-run!
    my_ratings = {"Inception": 5, "Interstellar": 5, "Toy Story": 1, "Dune": 4}
    print("\nYour ratings:", my_ratings)
    recommendations, neighbours = recommend_for_new_user(my_ratings)
    print("  Your closest taste neighbours:")
    for name, score in neighbours:
        print(f"    {name}: similarity {score:.2f}")
    print("  Recommended for you:")
    for title, stars in recommendations:
        print(f"  -> {title}  (predicted {stars:.1f} stars)")


if __name__ == "__main__":
    main()
