# Day 5 — Loan Approval (Decision Tree)

A bank has records of 400 past loan applicants and whether each loan was approved. This project trains a **decision tree** on those records: the model learns simple yes/no rules — like "credit score above 650?" — and uses them to judge a new applicant. Best part: unlike most models, you can read every rule it learned.

## How to run

```bash
pip install -r requirements.txt
python loan_approval.py 90000 740 30000 6
```

That means: annual income $90,000, credit score 740, loan amount $30,000, 6 years at the current job. The program prints its accuracy on applicants it never saw, the rules it learned, then the decision for this applicant.

Or interactive mode (it asks you the questions):

```bash
python loan_approval.py
```

## How it works (in 5 lines)

1. The code makes up 400 fake applicants — income, credit score, loan amount, years at job — labelled by a hidden rule (credit score at least 650, income at least $50,000, loan at most $40,000), with about 5% of labels flipped because real decisions have exceptions.
2. The data is split: 300 applicants train the model, 100 are kept aside to test it honestly on people it has never seen.
3. A **decision tree** asks one yes/no question at a time — it tries every feature and every split point, and keeps the question that separates approved from rejected most cleanly.
4. `max_depth=3` limits it to 3 questions in a row, so the whole model stays small enough to print and read like a flowchart.
5. A new applicant walks down the tree answering those questions until they land on "Approved" or "Rejected".

## Try it yourself

Change `max_depth=3` to `max_depth=None` in `train_model()` and re-run — the tree grows much bigger and the accuracy on unseen applicants usually gets *worse*, because a huge tree memorises the training applicants (including the flipped labels) instead of learning the real rule. That problem is called overfitting, and limiting depth is one simple way to fight it.
