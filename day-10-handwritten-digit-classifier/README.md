# Day 10 — Handwritten Digit Classifier

Teach a computer to read handwritten numbers — 0 to 9 — using a
**Support Vector Machine (SVM)**.

## What it does

It loads 1,797 small pictures of handwritten digits (each one is just
8x8 pixels, in grey shades from 0 to 16). It trains an SVM on most of
them, then tests it on pictures it has never seen. It prints the
accuracy, a short report per digit, and draws a few test pictures as
text art so you can see what the model guessed. It also tries to read
one hand-drawn "3" that you can edit yourself.

## How to run it

```bash
pip install -r requirements.txt
python digit_classifier.py
```

To run the tests:

```bash
pytest test_digit_classifier.py -v
```

## How it works (in a few lines)

- Each 8x8 picture is flattened into 64 numbers — one per pixel.
- An SVM finds the best boundary lines between the 10 digit classes.
  The "RBF kernel" lets those boundaries bend, which suits picture data.
- The model is checked on a held-out test set, so the accuracy is an
  honest measure of how well it reads new handwriting.
- Expected result: around **98% accuracy** — only a handful of the 450
  test pictures are misread.

## Try it yourself

Open `digit_classifier.py` and change the numbers in `my_digit`
(0 = black, 16 = white) to draw your own digit in the 8x8 grid, then
run the script and see what the model guesses. Try a "7", a "1", or a
messy "8" — which ones does it get wrong, and why?
