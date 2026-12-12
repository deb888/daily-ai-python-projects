"""
Day 10 — Handwritten Digit Classifier (SVM)

What it does
------------
Reads a set of small handwritten digit pictures (the built-in sklearn
"digits" data — 1,797 pictures, each 8x8 pixels, grey values 0-16),
trains a Support Vector Machine (SVM) to recognise them, and checks how
well it does on pictures it has never seen.

How to run it
-------------
    pip install -r requirements.txt
    python digit_classifier.py

It prints the accuracy, a few example pictures as text art, and the
model's guess for each one.
"""

from sklearn import datasets, svm
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# The pictures are 8 rows x 8 columns of grey values (0 = black, 16 = white).
IMAGE_SIZE = 8


def load_data(test_size=0.25, random_state=42):
    """Load the digits pictures and split them into train and test sets."""
    digits = datasets.load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=test_size, random_state=random_state
    )
    return digits, x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    """Train an SVM. RBF kernel works well on small picture data."""
    model = svm.SVC(kernel="rbf", C=5, gamma="scale")
    model.fit(x_train, y_train)
    return model


def show_picture(pixels, label=None, guess=None):
    """Draw one 8x8 picture as text art, using # for dark pixels."""
    shades = " .:-=+*#%@"
    print("+--------+")
    for row in range(IMAGE_SIZE):
        line = "".join(
            shades[min(int(pixels[row * IMAGE_SIZE + col]) * len(shades) // 17, len(shades) - 1)]
            for col in range(IMAGE_SIZE)
        )
        print(f"|{line}|")
    print("+--------+")
    if label is not None:
        verdict = "correct!" if guess == label else f"wrong (guessed {guess})"
        print(f"Real digit: {label}  ->  {verdict}")


def main():
    digits, x_train, x_test, y_train, y_test = load_data()
    print(f"Pictures: {len(digits.data)} in total")
    print(f"Training on {len(x_train)}, testing on {len(x_test)}\n")

    model = train_model(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.1%} ({sum(p == t for p, t in zip(predictions, y_test))} of {len(y_test)} right)\n")
    print(classification_report(y_test, predictions, zero_division=0))

    print("Some test pictures and what the model guessed:\n")
    for i in range(5):
        show_picture(x_test[i], label=y_test[i], guess=predictions[i])
        print()

    # One picture the user can play with: a rough hand-drawn "3".
    # Change the numbers below (0-16) to draw your own digit!
    my_digit = [
        0, 0, 5, 13, 9, 0, 0, 0,
        0, 0, 0, 0, 14, 0, 0, 0,
        0, 0, 0, 0, 12, 0, 0, 0,
        0, 0, 3, 9, 14, 0, 0, 0,
        0, 0, 0, 0, 0, 7, 0, 0,
        0, 0, 0, 0, 0, 13, 0, 0,
        0, 0, 6, 12, 14, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
    ]
    print("My hand-drawn digit:")
    show_picture(my_digit)
    print(f"The model thinks it is: {model.predict([my_digit])[0]}")


if __name__ == "__main__":
    main()
