"""Day 5 — Loan Approval (Decision Tree).

A bank has records of 400 past loan applicants and whether each loan
was approved. A decision tree learns simple yes/no rules from those
records — like "credit score above 650?" — and uses them to judge a
new applicant. Unlike most models, you can read its rules.

Run it:
    python loan_approval.py 90000 740 30000 6
    # income $90,000, credit score 740, loan $30,000, 6 years at job
    python loan_approval.py          # interactive mode
"""

import sys

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURES = ["annual_income", "credit_score", "loan_amount", "years_at_job"]


def make_applicants(n=400, seed=42):
    """Build 400 fake applicants and their approval labels.

    The hidden rule behind the labels: a loan is approved when the
    credit score is at least 650, the income is at least $50,000, and
    the loan is at most $40,000. A few labels are flipped at
    random, because real bank decisions are never perfectly clean.
    The model never sees this rule — it has to learn it from examples.
    """
    rng = np.random.default_rng(seed)
    income = rng.uniform(25_000, 150_000, size=n)
    credit_score = rng.uniform(480, 850, size=n)
    loan_amount = rng.uniform(5_000, 80_000, size=n)
    years_at_job = rng.uniform(0, 15, size=n)
    applicants = np.column_stack([income, credit_score, loan_amount, years_at_job])

    approved = (
        (credit_score >= 650)
        & (income >= 50_000)
        & (loan_amount <= 40_000)
    ).astype(int)

    # Flip about 5% of labels — real decisions have exceptions.
    flip = rng.random(n) < 0.05
    approved[flip] = 1 - approved[flip]
    return applicants, approved


def train_model(max_depth=3):
    """Train a small decision tree and print its accuracy and rules.

    max_depth=3 keeps the tree to at most 3 questions in a row, so a
    human can still read every rule it learned.
    """
    applicants, approved = make_applicants()
    x_train, x_test, y_train, y_test = train_test_split(
        applicants, approved, test_size=0.25, random_state=42
    )

    model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    model.fit(x_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(x_test))
    print(f"Applicants in the data: {len(applicants)} "
          f"({approved.sum()} approved, {len(approved) - approved.sum()} rejected)")
    print(f"Accuracy on unseen applicants: {accuracy:.0%}\n")
    print("The rules the tree learned:")
    print(export_text(model, feature_names=FEATURES))
    return model


def predict_approval(model, annual_income, credit_score, loan_amount, years_at_job):
    """Will one new applicant be approved? Returns 'Approved' or 'Rejected'."""
    applicant = np.array(
        [[annual_income, credit_score, loan_amount, years_at_job]], dtype=float
    )
    return "Approved" if model.predict(applicant)[0] == 1 else "Rejected"


def main():
    model = train_model()

    if len(sys.argv) == 5:
        income, credit, loan, years = (float(v) for v in sys.argv[1:])
    else:
        if len(sys.argv) > 1:
            print("Usage: python loan_approval.py "
                  "<annual_income> <credit_score> <loan_amount> <years_at_job>")
            return
        print("Describe an applicant and I will judge the loan:")
        income = float(input("  Annual income ($): "))
        credit = float(input("  Credit score (480-850): "))
        loan = float(input("  Loan amount ($): "))
        years = float(input("  Years at current job: "))

    decision = predict_approval(model, income, credit, loan, years)
    print(f"\nIncome ${income:,.0f}, credit score {credit:.0f}, "
          f"loan ${loan:,.0f}, {years:.0f} years at job -> {decision}")


if __name__ == "__main__":
    main()
