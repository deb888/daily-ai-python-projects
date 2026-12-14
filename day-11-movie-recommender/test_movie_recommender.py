"""Tests for Day 11 — Movie Recommender (collaborative filtering)."""

import numpy as np

from movie_recommender import (
    MOVIES,
    RATINGS,
    USERS,
    cosine_similarity,
    predict_ratings,
    recommend,
    recommend_for_new_user,
    similar_users,
)


def test_cosine_similarity_identical_taste():
    """A user compared with themselves scores a perfect 1.0."""
    assert cosine_similarity(RATINGS[0], RATINGS[0]) == 1.0


def test_cosine_similarity_in_range():
    """Similarity between any two users is between 0 and 1 (allowing float error)."""
    for i in range(len(USERS)):
        for j in range(len(USERS)):
            score = cosine_similarity(RATINGS[i], RATINGS[j])
            assert -1e-9 <= score <= 1.0 + 1e-9


def test_similar_users_excludes_self():
    """Your own name never appears in your list of similar users."""
    neighbours = similar_users(RATINGS, 0, top_n=3)
    assert len(neighbours) == 3
    assert all(name != "Asha" for name, _ in neighbours)
    # Sorted most similar first.
    scores = [score for _, score in neighbours]
    assert scores == sorted(scores, reverse=True)


def test_recommendations_are_unseen_movies():
    """Recommended movies are ones the user has not rated yet."""
    for user_index, name in enumerate(USERS):
        for title, _ in recommend(RATINGS, user_index):
            assert RATINGS[user_index, MOVIES.index(title)] == 0, (
                f"{title} was already rated by {name}"
            )


def test_predicted_ratings_in_range():
    """Every predicted rating stays inside the 1-5 star scale."""
    predicted = predict_ratings(RATINGS, 0)
    rated = predicted[predicted > 0]
    assert len(rated) > 0
    assert rated.min() >= 1.0
    assert rated.max() <= 5.0


def test_predictions_are_zero_for_rated_movies():
    """Movies already rated get a prediction of 0 (no recommendation needed)."""
    predicted = predict_ratings(RATINGS, 0)
    for movie, value in enumerate(predicted):
        if RATINGS[0, movie] > 0:
            assert value == 0.0


def test_new_user_gets_recommendations():
    """A brand-new user who rates a few movies gets sensible suggestions."""
    recommendations, neighbours = recommend_for_new_user(
        {"Inception": 5, "Interstellar": 5, "Dune": 4}
    )
    assert len(recommendations) == 3
    assert len(neighbours) == 3
    titles = [title for title, _ in recommendations]
    # None of the movies they already rated should be recommended back.
    assert "Inception" not in titles
    assert "Interstellar" not in titles
    assert "Dune" not in titles
    # A sci-fi fan should be pointed at the other big sci-fi titles.
    assert any(t in titles for t in ("The Matrix", "The Dark Knight"))


def test_new_user_with_no_ratings_gets_nothing():
    """With no ratings at all there is no taste to match — no recommendations."""
    recommendations, _ = recommend_for_new_user({})
    assert recommendations == []


def test_ratings_table_shape():
    """The built-in table is 8 users x 12 movies, stars 1-5 (0 = unrated)."""
    assert RATINGS.shape == (len(USERS), len(MOVIES))
    assert set(np.unique(RATINGS)) <= {0, 1, 2, 3, 4, 5}
