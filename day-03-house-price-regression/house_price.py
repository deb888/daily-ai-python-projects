"""Day 3 — House Price Regression.

Guess a house price from its details: floor area, bedrooms, age and how far
it is from the city centre. Uses Linear Regression — the simplest model in
machine learning: it draws one straight-line formula through the data.

Run it:
    python house_price.py 150 3 10 5     # 150 sqm, 3 beds, 10 years old, 5 km out
    python house_price.py                # interactive mode, answer the questions
"""

import sys

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["area_sqm", "bedrooms", "age_years", "distance_km"]


def make_houses(n=200, seed=42):
    """Build a small fake housing market. Prices follow a simple rule plus noise.

    price = 50,000 + 3,000 x area + 20,000 x bedrooms
            - 1,000 x age - 5,000 x distance + random noise
    """
    rng = np.random.default_rng(seed)
    area = rng.integers(50, 301, size=n)          # floor area in sqm
    bedrooms = rng.integers(1, 6, size=n)         # 1-5 bedrooms
    age = rng.integers(0, 51, size=n)             # years since built
    distance = rng.integers(1, 31, size=n)        # km from city centre
    noise = rng.normal(0, 15000, size=n)          # real life is messy

    price = (
        50000
        + 3000 * area
        + 20000 * bedrooms
        - 1000 * age
        - 5000 * distance
        + noise
    )
    x = np.column_stack([area, bedrooms, age, distance])
    return x, price


def train_model():
    """Train on 80% of the houses, test on the other 20%, report the score."""
    x, y = make_houses()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(x_train, y_train)

    predicted = model.predict(x_test)
    print(f"Houses in the data: {len(y)}")
    print(f"R-squared: {r2_score(y_test, predicted):.3f}  (1.0 = perfect)")
    print(f"Average error: ${mean_absolute_error(y_test, predicted):,.0f}")
    print("\nWhat the model learned (each extra unit adds this much to the price):")
    for name, weight in zip(FEATURES, model.coef_):
        print(f"  {name:<12} ${weight:>10,.0f}")
    print(f"  {'base price':<12} ${model.intercept_:>10,.0f}")
    return model


def predict_price(model, area, bedrooms, age, distance):
    """Predict one house price from its four details."""
    house = np.array([[area, bedrooms, age, distance]], dtype=float)
    return float(model.predict(house)[0])


def main():
    model = train_model()

    if len(sys.argv) == 5:
        area, bedrooms, age, distance = (float(v) for v in sys.argv[1:])
    else:
        if len(sys.argv) > 1:
            print("Usage: python house_price.py <area_sqm> <bedrooms> <age_years> <distance_km>")
            return
        print("\nDescribe a house and I will guess its price:")
        area = float(input("  Floor area (sqm): "))
        bedrooms = float(input("  Bedrooms: "))
        age = float(input("  Age (years): "))
        distance = float(input("  Distance from city centre (km): "))

    price = predict_price(model, area, bedrooms, age, distance)
    print(
        f"\nA {area:.0f} sqm, {bedrooms:.0f}-bedroom house, {age:.0f} years old, "
        f"{distance:.0f} km out -> about ${price:,.0f}"
    )


if __name__ == "__main__":
    main()
