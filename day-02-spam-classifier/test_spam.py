"""Tests for the Day 2 spam classifier."""

import subprocess
import sys

import spam


def test_obvious_spam_is_spam():
    vectorizer, model = spam.train_model()
    label, confidence = spam.classify(
        vectorizer, model, "WINNER! You won $1000 cash, click the link to claim now"
    )
    assert label == "spam"
    assert confidence > 0.5


def test_normal_message_is_ham():
    vectorizer, model = spam.train_model()
    label, confidence = spam.classify(
        vectorizer, model, "Hey, are we still meeting for lunch tomorrow?"
    )
    assert label == "ham"
    assert confidence > 0.5


def test_classify_returns_label_and_confidence():
    vectorizer, model = spam.train_model()
    label, confidence = spam.classify(vectorizer, model, "Can you pick up milk?")
    assert label in ("spam", "ham")
    assert 0.0 <= confidence <= 1.0


def test_cli_one_shot_output_shape():
    result = subprocess.run(
        [sys.executable, "spam.py", "WINNER!! You have won a free holiday, call now"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0
    assert "Test accuracy:" in result.stdout
    assert "SPAM" in result.stdout
    assert "confident" in result.stdout
