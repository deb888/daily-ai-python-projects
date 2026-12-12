"""Tests for Day 10 — Handwritten Digit Classifier (SVM)."""

import numpy as np

from digit_classifier import IMAGE_SIZE, load_data, show_picture, train_model


def test_model_is_accurate():
    """An SVM on the digits data should get over 95% right."""
    _, x_train, x_test, y_train, y_test = load_data()
    model = train_model(x_train, y_train)
    accuracy = model.score(x_test, y_test)
    assert accuracy > 0.95, f"accuracy too low: {accuracy:.1%}"


def test_predictions_are_valid_digits():
    """Every prediction must be a digit from 0 to 9."""
    _, x_train, x_test, y_train, _ = load_data()
    model = train_model(x_train, y_train)
    predictions = model.predict(x_test[:20])
    assert len(predictions) == 20
    assert all(0 <= p <= 9 for p in predictions)


def test_known_digit_is_recognised():
    """A training picture shown to the model should come back right."""
    _, x_train, _, y_train, _ = load_data()
    model = train_model(x_train, y_train)
    prediction = model.predict([x_train[0]])[0]
    assert prediction == y_train[0]


def test_picture_shape():
    """Each picture is 8x8 = 64 numbers, values between 0 and 16."""
    digits, _, _, _, _ = load_data()
    assert digits.data.shape[1] == IMAGE_SIZE * IMAGE_SIZE
    assert digits.data.min() >= 0
    assert digits.data.max() <= 16
    assert set(np.unique(digits.target)) == set(range(10))


def test_show_picture_runs(capsys):
    """The text-art drawing prints without crashing."""
    pixels = [0] * 64
    pixels[10] = 16
    show_picture(pixels, label=1, guess=1)
    output = capsys.readouterr().out
    assert "Real digit: 1" in output
    assert "correct!" in output
