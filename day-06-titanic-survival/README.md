# Day 6 — Titanic Survival (Random Forest)

Could a model guess who survived the Titanic from a few passenger details — ticket class, sex, age, fare and family size? This project trains a **random forest**: a crowd of 200 decision trees that each vote, and the majority wins. The passenger data is made up in code (no download needed), but it follows the well-known historical pattern: women, children and first-class passengers survived far more often.

## How to run

```bash
pip install -r requirements.txt
python titanic.py 1 female 8 80 2
```

That means: 1st class, female, age 8, fare 80, family of 2 on board. The program prints its accuracy on passengers it never saw, which details mattered most to the forest, then this passenger's survival chance. Try the opposite end too: `python titanic.py 3 male 35 8 1`.

Or interactive mode (it asks you the questions):

```bash
python titanic.py
```

## How it works (in 5 lines)

1. The code makes up 891 fake passengers — the same count as the famous Titanic dataset — each with a class, sex, age, fare and family size.
2. Survival is decided by a hidden weighted coin: being female, being a child and travelling first class raise the chance a lot, so outcomes follow the historical pattern but are never perfectly predictable.
3. The data is split: about 668 passengers train the model, the rest are kept aside to test it honestly on people it has never seen.
4. A **random forest** grows 200 decision trees (Day 5), each on a random slice of the passengers and random subsets of features, so the trees make different mistakes and cancel each other out.
5. A new passenger is run through all 200 trees; the share of trees voting "survived" becomes the survival chance, and `feature_importances_` shows which details the forest relied on most.

## Try it yourself

Change `n_estimators=200` in `train_model()` to `n_estimators=1` and re-run a few times — with a single tree the accuracy and the survival chances jump around, because one tree is easily swayed by its random slice of data. Then try `n_estimators=500`: the numbers settle down. That stabilising effect is the whole point of a forest — many weak, varied voters beat one confident voter.
