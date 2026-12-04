"""Day 2 — Simple Spam Classifier.

A tiny spam detector for text messages (SMS). Type a message and it tells
you SPAM or NOT SPAM — with how confident it is.

Uses TF-IDF (turns words into numbers) + Naive Bayes (counts which words
show up more in spam than in normal messages).

Run it:
    python spam.py "WINNER!! You have won a free holiday, call now"
    python spam.py            # interactive mode, type messages, Ctrl+C to quit
"""

import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# --- Small built-in labelled SMS dataset (48 messages) ---
# 1 = spam, 0 = ham (a normal, harmless message).
# Half of each class is "classic" spam/ham wording, so the model learns the
# pattern instead of memorising one exact message.
SPAM = [
    "WINNER!! You have won a free holiday, call now to claim",
    "Congratulations! You won $1000 cash, click the link to collect",
    "URGENT: your bank account is blocked, verify now or lose access",
    "Free ringtone! Text YES to 12345 to get it now",
    "You have won a brand new iPhone, claim your prize today",
    "Limited offer! 90% off designer watches, buy now",
    "Your package is waiting, click here to pay the delivery fee",
    "You are our lucky winner, reply WIN to claim your cash prize",
    "Get rich quick! Earn $5000 a week from home, no experience needed",
    "Your loan is approved, low interest, apply now, no credit check",
    "Claim your free gift card now, only today, act fast",
    "You have a missed delivery, click the link to reschedule now",
    "Double your money in 7 days, guaranteed returns, invest now",
    "Congratulations, you have been selected for a free cruise",
    "Your account will be closed today, update your details now",
    "Hot singles near you want to meet, click here now",
    "Win a free laptop! Enter the draw by texting WIN to 88888",
    "Your mobile number won the lottery, call now to collect",
    "Cheap medicines online, no prescription needed, order today",
    "Act now! Your subscription expires today, renew to avoid charges",
    "You won a shopping voucher worth $500, click to claim it",
    "Final notice: unpaid bill, pay now or face legal action",
    "Free money! Transfer $1000 to your account, just click here",
    "Your tax refund is ready, enter your bank details to receive it",
]

HAM = [
    "Hey, are we still meeting for lunch tomorrow?",
    "Can you pick up some milk on your way home please",
    "Happy birthday! Hope you have a great day",
    "The meeting moved to 3pm, see you in the office",
    "I left your book on the table, take it when you come",
    "Running late, the bus is stuck in traffic",
    "Thanks for the help yesterday, really appreciate it",
    "Mum called, she wants us to visit on Sunday",
    "Can we reschedule the doctor appointment to next week?",
    "The kids are asleep, I will call you in the morning",
    "Did you watch the match last night? What a game!",
    "Please send me the photos from the trip when you can",
    "I am at the station, where are you?",
    "Don't forget to bring your umbrella, it might rain",
    "Good luck for your exam tomorrow, you will do great",
    "The plumber is coming at 10am to fix the tap",
    "Let's order pizza tonight, I am too tired to cook",
    "Your parcel arrived, it is at the front desk",
    "I will be home by 7, save me some dinner",
    "The train is delayed by 20 minutes, sorry",
    "Can you check if the shop is still open?",
    "I found your keys, they were under the sofa",
    "See you at the gym tomorrow morning at 6",
    "The movie was really good, we should watch the sequel",
]

MESSAGES = SPAM + HAM
LABELS = [1] * len(SPAM) + [0] * len(HAM)


def train_model():
    """Split the data, train the model, print how well it did, return it."""
    x_train, x_test, y_train, y_test = train_test_split(
        MESSAGES, LABELS, test_size=0.25, random_state=42, stratify=LABELS
    )
    vectorizer = TfidfVectorizer(stop_words="english")
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    model = MultinomialNB()
    model.fit(x_train_vec, y_train)

    predicted = model.predict(x_test_vec)
    print(f"Test accuracy: {accuracy_score(y_test, predicted):.0%}")
    print("How often it confuses spam and ham:")
    print(classification_report(y_test, predicted, target_names=["ham", "spam"]))
    return vectorizer, model


def classify(vectorizer, model, message):
    """Predict spam or ham for one message. Returns (label, confidence)."""
    vec = vectorizer.transform([message])
    probs = model.predict_proba(vec)[0]
    label_index = int(probs.argmax())
    label = "spam" if label_index == 1 else "ham"
    return label, float(probs[label_index])


def main():
    vectorizer, model = train_model()

    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
        label, confidence = classify(vectorizer, model, message)
        print(f"\n'{message}'")
        print(f"-> {label.upper()} ({confidence:.0%} confident)")
        return

    print("\nType a message to check it (Ctrl+C to quit):")
    try:
        while True:
            message = input("> ").strip()
            if not message:
                continue
            label, confidence = classify(vectorizer, model, message)
            print(f"-> {label.upper()} ({confidence:.0%} confident)")
    except KeyboardInterrupt:
        print("\nBye!")


if __name__ == "__main__":
    main()
