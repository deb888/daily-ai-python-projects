# Day 1 — Simple Sentiment Classifier

A tiny text sentiment analyzer. Type a sentence, it tells you **positive** or **negative** — with how confident it is.

## How to run

```bash
pip install -r requirements.txt
python sentiment.py "I love this movie"
```

Or interactive mode (type sentences, Ctrl+C to quit):

```bash
python sentiment.py
```

## How it works (in 5 lines)

1. We have 60 short sentences, grouped under 20 "feeling words" (love, great, hate, terrible...), each labelled positive or negative.
2. **TF-IDF** turns each sentence into numbers — important words get bigger numbers. Common words like "the" and "is" are ignored.
3. **Logistic Regression** learns which words push a sentence toward positive or negative.
4. We hold out 1 sentence per feeling word to test it, and print the accuracy — then train the real model on all 60 sentences.
5. For a new sentence, it predicts the label and how confident it is.

## Try it yourself

Add your own sentences to the `POSITIVE_WORDS` / `NEGATIVE_WORDS` dicts in `sentiment.py` — add a new feeling word with 3 example sentences, or slang, or sentences in Hinglish/Bengali written in English letters — then re-run and see if it still gets them right. What happens if you add only 1 sentence per new word instead of 3? (Hint: check the `grouped_split` function to see why 3 matters.)
