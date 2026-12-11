# Day 9 — Model Evaluation Lab (confusion matrix, ROC, F1, precision/recall)

"My model is 95% accurate" can hide a useless model — if only 5% of patients are sick, guessing "healthy" for everyone is already 95% accurate and catches nobody. This project trains a simple classifier on scikit-learn's built-in breast cancer data (no download needed) and then judges it properly, the way you would in a real job interview or a real hospital.

## How to run

```bash
pip install -r requirements.txt
python model_evaluation.py
```

It prints the confusion matrix, accuracy / precision / recall / F1 / ROC-AUC, and a table showing what happens when you move the decision threshold.

## How it works (in 5 lines)

1. A logistic regression model gives every test patient a probability of being malignant — the model never says just "yes/no".
2. Picking a threshold (say 0.50) turns probabilities into decisions, and the **confusion matrix** counts the four outcomes: true/false positives and true/false negatives.
3. **Precision** = of the patients we flagged, how many were really malignant (low precision = false alarms); **recall** = of the malignant patients, how many we caught (low recall = missed cancers).
4. **F1** balances precision and recall into one number; **ROC-AUC** scores the probability ranking over *all* thresholds at once (1.0 = perfect ranking, 0.5 = coin flip).
5. Lowering the threshold flags more patients: recall goes up, precision goes down. There is no free win — you choose based on which mistake costs more.

## Try it yourself

In `main()`, change the threshold from `0.5` to `0.2` and re-run, then try `0.8`. Watch the "missed cancers" count in the confusion matrix. For a cancer screen you would accept many false alarms to miss almost nobody; for spam filtering you would do the opposite. Same model, same probabilities — only the threshold, and the cost of each mistake, changes.
