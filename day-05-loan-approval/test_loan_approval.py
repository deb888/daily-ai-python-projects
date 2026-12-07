"""Tests for Day 5 — Loan Approval."""

from loan_approval import make_applicants, predict_approval, train_model


def test_make_applicants_shape_and_labels():
    applicants, approved = make_applicants()
    assert applicants.shape == (400, 4)
    assert set(approved) == {0, 1}
    # Both decisions should be common, not a rare edge case.
    assert 50 < approved.sum() < 350


def test_strong_applicant_is_approved():
    model = train_model()
    assert predict_approval(model, 120_000, 780, 20_000, 8) == "Approved"


def test_weak_applicant_is_rejected():
    model = train_model()
    assert predict_approval(model, 25_000, 520, 60_000, 0) == "Rejected"


def test_tree_stays_small_and_readable():
    model = train_model()
    assert model.get_depth() <= 3
