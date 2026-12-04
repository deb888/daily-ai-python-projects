# Day 2 — Simple Spam Classifier

A tiny spam detector for text messages (SMS). Type a message, it tells you **SPAM** or **HAM** (a normal message) — with how confident it is.

## How to run

```bash
pip install -r requirements.txt
python spam.py "WINNER!! You have won a free holiday, call now to claim"
```

Or interactive mode (type messages, Ctrl+C to quit):

```bash
python spam.py
```

## How it works (in 5 lines)

1. We have 48 short SMS messages built into the code — 24 spam, 24 normal (ham).
2. **TF-IDF** turns each message into numbers — words that are rare and telling (like "winner", "free", "claim") get bigger numbers. Common words like "the" and "is" are ignored.
3. **Naive Bayes** counts how often each word shows up in spam vs ham, and learns which words are spammy. "Naive" just means it treats each word on its own, which works surprisingly well for spam.
4. We hold out 25% of the messages to test it, and print the accuracy — then the model is ready to use.
5. For a new message, it predicts spam or ham, and how confident it is.

## Try it yourself

Add your own messages to the `SPAM` and `HAM` lists in `spam.py` — try real spam texts you have received, or normal messages from your own chats (change the names first!). Then re-run and see if the accuracy changes. What happens if you add only spam messages and no ham? (Hint: the model starts thinking everything is spam — it needs both sides to learn the difference.)
