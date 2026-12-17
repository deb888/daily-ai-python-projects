# Day 15 — News Category Classifier

Open a newspaper and every headline sits in a section: sport,
technology, business, entertainment. How does the paper know where a
headline belongs? It reads the words. "Goal", "striker" and "final"
smell like sport; "chip", "software" and "battery" smell like
technology. This project teaches a computer to do the same thing, with
a Naive Bayes classifier — the same idea as Day 2's spam filter, but
with four categories instead of two.

## What it does

Train the model and see a demo:

```bash
pip install -r requirements.txt
python news_classifier.py
```

You will see the score on headlines it has never seen before — about
78% right — plus a full report of which categories it confuses, and
four example predictions:

```
'Star striker signs for champions in record deal'
  -> sport (41% sure)
'New phone battery lasts three days on one charge'
  -> technology (34% sure)
'Shares jump as bank reports strong profit'
  -> business (59% sure)
'Pop star sells out stadium tour in minutes'
  -> entertainment (42% sure)
```

## Classify your own headline

```bash
python news_classifier.py --headline "Local team wins the final in extra time"
```

It prints the probability for every category, not just the winner, so
you can see how sure it is — and where it gets confused.

## How to run the tests

```bash
pytest test_news_classifier.py -v
```

## How it works (in a few lines)

- **The data:** 160 short headlines written for this project, 40 in
  each category — sport, technology, business, entertainment. No
  download, no big dataset.
- **TF-IDF:** each headline becomes a list of numbers. Words that
  appear in many headlines ("new", "record") count for little; words
  that appear in only one category ("striker", "semiconductor") count
  for a lot.
- **Naive Bayes:** during training the model counts how often each
  word appears in each category. For a new headline it multiplies the
  word probabilities for every category and picks the highest total.
  A little smoothing stops unseen words from zeroing the score.
- **Train/test split:** 128 headlines train the model, 32 are held
  back to test it honestly. Sport is the hardest category — its words
  overlap with entertainment ("star", "show") and business ("record
  fee") — which is why the score is 78%, not 100%.

Training takes about a second on a normal laptop, and the seed is
fixed, so you get the same split and the same score every run.

## Try it yourself

Add your own headlines to `DATA` in `news_classifier.py` — try a
fifth category, like "health" or "politics" — retrain, and see if the
score goes up or down. Or try trickier headlines: "Apple unveils new
phone" is technology, but "Apple shares rise" is business — can the
model tell the difference when one word changes? Try changing
`MultinomialNB()` to `ComplementNB()` (made for uneven text data):
does the sport score improve?
