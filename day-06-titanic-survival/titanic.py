"""Day 6 — Titanic Survival (Random Forest).

Could a model guess who survived the Titanic from a few passenger
details? This project trains a random forest — a crowd of decision
trees that vote — on 891 made-up passengers whose survival follows
the well-known historical pattern: women, children and first-class
passengers survived far more often. The data is synthetic (generated
in code, no download needed), but the pattern it teaches is real.

Run it:
    python titanic.py 1 female 8 80 2
    # 1st class, female, age 8, fare 80, family size 2
    python titanic.py          # interactive mode
"""

import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

FEATURES = ["ticket_class", "is_female", "age", "fare", "family_size"]


def make_passengers(n=891, seed=42):
    """Build n fake passengers and whether each one survived.

    Survival chance follows the historical pattern: being female,
    being a child and travelling first class all help a lot, a
    higher fare helps a little, and a very large family hurts.
    Each passenger then survives (or not) by a coin weighted with
    that chance — so the outcome is never perfectly predictable,
    just like the real disaster. The model never sees this formula.
    """
    rng = np.random.default_rng(seed)
    ticket_class = rng.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
    is_female = rng.integers(0, 2, size=n)
    age = np.clip(rng.normal(30, 14, size=n), 0.5, 80)
    # Fare depends mostly on class, with some randomness.
    base_fare = np.choose(ticket_class - 1, [85, 21, 14])
    fare = np.clip(rng.normal(base_fare, base_fare * 0.4), 5, 300)
    family_size = rng.choice([1, 2, 3, 4, 5, 6], size=n,
                             p=[0.60, 0.18, 0.10, 0.06, 0.04, 0.02])
    passengers = np.column_stack(
        [ticket_class, is_female, age, fare, family_size]
    ).astype(float)

    # Log-odds of survival: start low, then add the known effects.
    score = -2.1
    score = score + 2.4 * is_female
    score = score + np.choose(ticket_class - 1, [1.4, 0.6, 0.0])
    score = score + np.where(age < 12, 1.2, 0.0)
    score = score + 0.002 * fare
    score = score - np.where(family_size >= 5, 0.8, 0.0)
    chance = 1 / (1 + np.exp(-score))
    survived = (rng.random(n) < chance).astype(int)
    return passengers, survived


def train_model(n_estimators=200):
    """Train a random forest and print accuracy + feature importance.

    A random forest is many decision trees, each trained on a random
    slice of the passengers and allowed only random subsets of the
    features at each question. Their votes are averaged, which is
    usually more accurate than one tree on its own (Day 5).
    """
    passengers, survived = make_passengers()
    x_train, x_test, y_train, y_test = train_test_split(
        passengers, survived, test_size=0.25, random_state=42
    )

    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(x_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(x_test))
    print(f"Passengers in the data: {len(passengers)} "
          f"({survived.sum()} survived, {len(survived) - survived.sum()} did not)")
    print(f"Accuracy on unseen passengers: {accuracy:.0%}\n")
    print("Which details mattered most to the forest:")
    for name, importance in sorted(
        zip(FEATURES, model.feature_importances_),
        key=lambda pair: pair[1], reverse=True,
    ):
        print(f"  {name:<14} {importance:.0%}")
    return model


def predict_survival(model, ticket_class, sex, age, fare, family_size):
    """Survival chance for one passenger. Returns (label, probability)."""
    is_female = 1 if str(sex).strip().lower() in ("female", "f", "woman") else 0
    passenger = np.array(
        [[ticket_class, is_female, age, fare, family_size]], dtype=float
    )
    probability = float(model.predict_proba(passenger)[0][1])
    label = "Survived" if probability >= 0.5 else "Did not survive"
    return label, probability


def main():
    model = train_model()

    if len(sys.argv) == 6:
        ticket_class = int(sys.argv[1])
        sex = sys.argv[2]
        age, fare = float(sys.argv[3]), float(sys.argv[4])
        family_size = int(sys.argv[5])
    else:
        if len(sys.argv) > 1:
            print("Usage: python titanic.py "
                  "<class 1-3> <female|male> <age> <fare> <family_size>")
            return
        print("\nDescribe a passenger and I will estimate their chances:")
        ticket_class = int(input("  Ticket class (1, 2 or 3): "))
        sex = input("  Sex (female/male): ")
        age = float(input("  Age: "))
        fare = float(input("  Fare paid: "))
        family_size = int(input("  Family size on board (including them): "))

    label, probability = predict_survival(
        model, ticket_class, sex, age, fare, family_size
    )
    print(f"\nClass {ticket_class}, {sex}, age {age:.0f}, fare {fare:.0f}, "
          f"family of {family_size} -> {label} "
          f"(survival chance {probability:.0%})")


if __name__ == "__main__":
    main()
