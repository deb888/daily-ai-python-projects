# Day 3 — House Price Regression

Give it a house's details — floor area, bedrooms, age, and distance from the city centre — and it guesses the **price**. It uses **Linear Regression**, the simplest model in machine learning.

## How to run

```bash
pip install -r requirements.txt
python house_price.py 150 3 10 5
```

That means: 150 sqm, 3 bedrooms, 10 years old, 5 km from the city centre.

Or interactive mode (it asks you the questions):

```bash
python house_price.py
```

## How it works (in 5 lines)

1. The code makes up 200 fake houses, with a simple hidden rule: price goes up with area and bedrooms, and down with age and distance from the city.
2. Real life is messy, so a bit of random noise is added to every price — no house follows the rule exactly.
3. **Linear Regression** looks at 80% of the houses and finds the straight-line formula that fits them best: one weight per detail, plus a base price.
4. We test it on the other 20% of houses it has never seen, and print two scores: **R-squared** (how much of the price it explains, 1.0 is perfect) and the **average error** in dollars.
5. Then it uses that formula to guess the price of any house you describe.

## Try it yourself

Change the hidden price rule in `make_houses` — for example, make distance matter twice as much, or make bedrooms worth $40,000 instead of $20,000. Re-run and watch the weights the model prints: do they follow your new rule? Now add a lot more noise (change `15000` to `80000`) — what happens to the R-squared and the average error?
