"""Tests for the Day 1 sentiment classifier."""

import subprocess
import sys

import sentiment


def test_clearly_positive_is_positive():
    vectorizer, model = sentiment.train_model()
    label, confidence = sentiment.classify(vectorizer, model, "I love this, it is amazing")
    assert label == "positive"
    assert confidence > 0.5


def test_clearly_negative_is_negative():
    vectorizer, model = sentiment.train_model()
    label, confidence = sentiment.classify(vectorizer, model, "I hate this, it is terrible")
    assert label == "negative"
    assert confidence > 0.5


def test_classify_returns_label_and_confidence():
    vectorizer, model = sentiment.train_model()
    label, confidence = sentiment.classify(vectorizer, model, "The food was great")
    assert label in ("positive", "negative")
    assert 0.0 <= confidence <= 1.0


def test_cli_one_shot_output_shape():
    result = subprocess.run(
        [sys.executable, "sentiment.py", "I love this movie"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0
    assert "Test accuracy:" in result.stdout
    assert "positive" in result.stdout
    assert "confident" in result.stdout
