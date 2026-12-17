"""Tests for Day 15 — News Category Classifier."""

import news_classifier as nc


def test_data_has_four_balanced_categories():
    assert len(nc.DATA) == 160
    from collections import Counter
    counts = Counter(label for _, label in nc.DATA)
    assert set(counts) == set(nc.CATEGORIES)
    assert all(count == 40 for count in counts.values())


def test_model_predicts_each_category():
    model, _, _ = nc.train(split=False)
    examples = {
        "sport": "Striker scores a late winner in the cup final",
        "technology": "New smartphone chip doubles battery life",
        "business": "Shares rise as bank reports record profit",
        "entertainment": "Pop star announces world tour dates",
    }
    for expected, headline in examples.items():
        assert model.predict([headline])[0] == expected


def test_accuracy_is_high_on_held_out_headlines():
    model, test_x, test_y = nc.train()
    score = (model.predict(test_x) == test_y).mean()
    assert score >= 0.7


def test_probabilities_add_up_to_one():
    model, _, _ = nc.train(split=False)
    probs = model.predict_proba(["Actor wins best actress award"])[0]
    assert abs(sum(probs) - 1.0) < 1e-6
    assert all(0.0 <= p <= 1.0 for p in probs)
