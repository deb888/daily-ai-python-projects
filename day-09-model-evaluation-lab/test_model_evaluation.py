import numpy as np

from model_evaluation import evaluate, load_data, threshold_table, train_model


def test_perfect_predictions_score_one():
    y = np.array([0, 0, 1, 1])
    m = evaluate(y, y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 0, 0, 2)
    assert m["accuracy"] == m["precision"] == m["recall"] == m["f1"] == 1.0
    assert m["roc_auc"] == 1.0


def test_known_confusion_matrix_and_metrics():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])  # tp=3, fn=1, fp=1, tn=3
    m = evaluate(y_true, y_pred, y_pred.astype(float))
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 1, 3)
    assert m["precision"] == 0.75
    assert m["recall"] == 0.75
    assert m["accuracy"] == 0.75


def test_lower_threshold_never_lowers_recall():
    y = np.array([0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.6, 0.3, 0.55, 0.9])
    rows = threshold_table(y, scores, thresholds=(0.8, 0.5, 0.2))
    recalls = [r["recall"] for r in rows]
    assert recalls == sorted(recalls)
    assert rows[-1]["flagged"] >= rows[0]["flagged"]


def test_real_model_ranks_well():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    y_score = model.predict_proba(X_test)[:, 1]
    m = evaluate(y_test, (y_score >= 0.5).astype(int), y_score)
    assert m["roc_auc"] > 0.95
    assert m["recall"] > 0.9
