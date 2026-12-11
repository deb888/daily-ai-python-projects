"""Day 9 — Model Evaluation Lab.

Train a simple classifier, then judge it properly: confusion matrix,
precision, recall, F1 and ROC-AUC — and see how moving the decision
threshold trades precision against recall.

Uses scikit-learn's built-in breast cancer dataset (no download needed).
Label 1 here means "malignant" so the positive class is the one we
must not miss.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_data():
    """Return train/test split. y=1 means malignant (the positive class)."""
    data = load_breast_cancer()
    # sklearn encodes 0=malignant, 1=benign; flip so 1 = malignant.
    y = 1 - data.target
    return train_test_split(data.data, y, test_size=0.25, random_state=42, stratify=y)


def train_model(X_train, y_train):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    return model


def evaluate(y_true, y_pred, y_score):
    """All the headline metrics for one set of predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def threshold_table(y_true, y_score, thresholds=(0.2, 0.35, 0.5, 0.65, 0.8)):
    """Precision/recall/F1 at several decision thresholds."""
    rows = []
    for t in thresholds:
        pred = (y_score >= t).astype(int)
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "flagged": int(pred.sum()),
        })
    return rows


def main():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)
    m = evaluate(y_test, y_pred, y_score)

    print(f"Test patients: {len(y_test)}  (malignant: {int(y_test.sum())})")
    print("\nConfusion matrix (threshold = 0.50)")
    print(f"                 predicted benign   predicted malignant")
    print(f"actually benign        {m['tn']:>4}                {m['fp']:>4}   <- false alarms")
    print(f"actually malignant     {m['fn']:>4}                {m['tp']:>4}   <- missed cancers = {m['fn']}")
    print(f"\nAccuracy : {m['accuracy']:.3f}  (can mislead when classes are unbalanced)")
    print(f"Precision: {m['precision']:.3f}  (of flagged patients, how many were malignant)")
    print(f"Recall   : {m['recall']:.3f}  (of malignant patients, how many we caught)")
    print(f"F1       : {m['f1']:.3f}  (one number balancing precision and recall)")
    print(f"ROC-AUC  : {m['roc_auc']:.3f}  (ranking quality over ALL thresholds; 0.5 = coin flip)")

    print("\nMoving the threshold (lower = flag more patients):")
    print(f"{'threshold':>9} {'precision':>10} {'recall':>8} {'F1':>6} {'flagged':>8}")
    for row in threshold_table(y_test, y_score):
        print(f"{row['threshold']:>9.2f} {row['precision']:>10.3f} "
              f"{row['recall']:>8.3f} {row['f1']:>6.3f} {row['flagged']:>8}")
    print("\nLower threshold -> recall up (fewer missed cancers), precision down (more false alarms).")
    print("Which mistake costs more decides the threshold — the model only gives probabilities.")


if __name__ == "__main__":
    main()
