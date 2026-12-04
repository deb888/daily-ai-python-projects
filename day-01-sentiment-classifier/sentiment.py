"""Day 1 — Simple Sentiment Classifier.

A tiny text sentiment analyzer: positive or negative.
Uses TF-IDF (turns words into numbers) + Logistic Regression.

Run it:
    python sentiment.py "I love this movie"
    python sentiment.py            # interactive mode, type sentences, Ctrl+C to quit
"""

import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --- Small built-in labelled dataset (60 short sentences) ---
# Each key is a "feeling word" with 3 example sentences using it.
# 1 = positive, 0 = negative. Add your own words the same way!
POSITIVE_WORDS = {
    "love": [
        "I love this movie, the story is amazing",
        "I love sunny mornings, they make me happy",
        "We love our new house, it feels like home",
    ],
    "great": [
        "I feel great today, everything is going well",
        "Great news, I got the job I wanted",
        "A great match, both teams played well",
    ],
    "amazing": [
        "The fireworks were amazing, colours everywhere",
        "An amazing goal in the last minute",
        "Amazing views from the top of the hill",
    ],
    "wonderful": [
        "What a wonderful day at the beach",
        "She is a wonderful teacher, everyone likes her",
        "A wonderful dinner with old friends",
    ],
    "happy": [
        "I am so happy with my new bike",
        "The kids were happy playing in the park",
        "Happy birthday, hope your day is special",
    ],
    "beautiful": [
        "The sunset over the hills was beautiful",
        "A beautiful song, I keep humming it",
        "Beautiful flowers blooming in spring",
    ],
    "excellent": [
        "Excellent service at the cafe, very kind staff",
        "He gave an excellent talk, clear and funny",
        "Excellent exam results, all that hard work paid off",
    ],
    "fantastic": [
        "The biryani was fantastic, full of flavour",
        "A fantastic win for our team yesterday",
        "Fantastic weather for a picnic today",
    ],
    "delicious": [
        "The cake was delicious, soft and sweet",
        "Delicious coffee, just what I needed",
        "The mangoes are delicious this season",
    ],
    "lovely": [
        "A lovely walk in the park this morning",
        "The garden looks lovely after the rain",
        "Lovely to meet you, hope we talk again",
    ],
}

NEGATIVE_WORDS = {
    "hate": [
        "I hate this movie, it was terrible",
        "I hate waiting in long queues",
        "I hate Mondays when the alarm rings early",
    ],
    "terrible": [
        "Terrible traffic today, I was late for work",
        "The food was terrible, cold and tasteless",
        "A terrible storm damaged the roof",
    ],
    "awful": [
        "Awful weather, rain all day long",
        "The hotel room was awful, dirty and small",
        "Awful headache, I need to rest",
    ],
    "horrible": [
        "What a horrible day, nothing went right",
        "A horrible smell coming from the kitchen",
        "Horrible news about the accident",
    ],
    "boring": [
        "The lecture was boring, I almost fell asleep",
        "A boring book, I gave up after ten pages",
        "Boring meeting, nothing useful was said",
    ],
    "sad": [
        "I feel sad today, I miss my family",
        "Sad news, our team lost the final",
        "A sad film, I cried at the end",
    ],
    "angry": [
        "I am angry about the delay, no one told us",
        "He was angry and shouted at everyone",
        "Angry crowds blocked the road today",
    ],
    "disappointed": [
        "I am disappointed with the phone, the battery dies fast",
        "Disappointed by the movie, the story was weak",
        "Disappointed with the exam result, I studied so hard",
    ],
    "worst": [
        "This is the worst flight ever, delayed five hours",
        "The worst meal I have had in years",
        "Worst decision of my life, I regret it",
    ],
    "rude": [
        "The waiter was rude and ignored us",
        "Rude behaviour on the bus, no manners at all",
        "A rude email from the manager this morning",
    ],
}

LABELS = {1: "positive", 0: "negative"}


def grouped_split(seed=42):
    """Split so every feeling word appears in BOTH train and test.

    For each word we keep 2 sentences for training and 1 for testing.
    A plain random split could hide a whole word in the test set, and
    the model would have no way to know what that word means.
    """
    rng = np.random.RandomState(seed)
    X_train, y_train, X_test, y_test = [], [], [], []
    for word, sentences in list(POSITIVE_WORDS.items()) + list(NEGATIVE_WORDS.items()):
        label = 1 if word in POSITIVE_WORDS else 0
        order = rng.permutation(len(sentences))
        for i in order[:2]:
            X_train.append(sentences[i])
            y_train.append(label)
        for i in order[2:]:
            X_test.append(sentences[i])
            y_test.append(label)
    return X_train, X_test, y_train, y_test


def train_model():
    """Train TF-IDF + Logistic Regression.

    First we test on held-out sentences to see how good it is, then we
    train the real model on ALL sentences (more data = better model).
    """
    X_train, X_test, y_train, y_test = grouped_split()

    vectorizer = TfidfVectorizer(stop_words="english")
    model = LogisticRegression(max_iter=1000)
    model.fit(vectorizer.fit_transform(X_train), y_train)

    accuracy = accuracy_score(y_test, model.predict(vectorizer.transform(X_test)))
    print(f"Test accuracy: {accuracy:.0%} ({len(X_test)} test sentences)")

    # Re-train on everything for the model we actually use.
    all_texts = X_train + X_test
    all_labels = y_train + y_test
    model.fit(vectorizer.fit_transform(all_texts), all_labels)
    return vectorizer, model


def classify(vectorizer, model, text):
    """Return (label, confidence) for one sentence."""
    vec = vectorizer.transform([text])
    proba = model.predict_proba(vec)[0]
    label_idx = int(proba.argmax())
    return LABELS[label_idx], float(proba[label_idx])


def main():
    vectorizer, model = train_model()

    if len(sys.argv) > 1:
        # One-shot mode: python sentiment.py "I love this"
        text = " ".join(sys.argv[1:])
        label, confidence = classify(vectorizer, model, text)
        print(f'"{text}" -> {label} ({confidence:.0%} confident)')
        return

    # Interactive mode
    print("\nType a sentence and I will tell you if it is positive or negative.")
    print("Press Ctrl+C to quit.\n")
    try:
        while True:
            text = input("You: ").strip()
            if not text:
                continue
            label, confidence = classify(vectorizer, model, text)
            print(f"Sentiment: {label} ({confidence:.0%} confident)\n")
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    main()
