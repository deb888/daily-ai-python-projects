"""Tests for Day 6 — Titanic Survival (Random Forest)."""

from titanic import make_passengers, predict_survival, train_model


def test_data_shape_and_labels():
    passengers, survived = make_passengers()
    assert passengers.shape == (891, 5)
    assert set(survived) <= {0, 1}
    # Roughly a third survived historically; keep a wide, safe band.
    assert 0.25 < survived.mean() < 0.55


def test_model_learns_the_pattern():
    model = train_model()
    # A first-class young girl should look far safer to the model
    # than a third-class adult man travelling alone on a cheap fare.
    _, girl_chance = predict_survival(model, 1, "female", 8, 80, 2)
    _, man_chance = predict_survival(model, 3, "male", 35, 8, 1)
    assert girl_chance > 0.7
    assert man_chance < 0.3
    assert girl_chance > man_chance


def test_prediction_label_matches_probability():
    model = train_model()
    label, probability = predict_survival(model, 2, "female", 28, 21, 1)
    assert 0.0 <= probability <= 1.0
    assert label == ("Survived" if probability >= 0.5 else "Did not survive")
