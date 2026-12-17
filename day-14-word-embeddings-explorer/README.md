# Day 14 — Word Embeddings Explorer

Words that appear in similar places mean similar things. "Cat" and
"dog" both show up next to "pet", "chases" and "eats", so the model
learns they are close cousins. This project trains a tiny Word2Vec
model from scratch — no big download, no pre-trained model — on 64
short sentences, then lets you explore what it learned.

## What it does

Train the model and see a demo:

```bash
pip install -r requirements.txt
python embeddings.py
```

You will see the words closest to "king", "cat", "paris" and "apple",
plus the famous word-analogy trick:

```
king - man + woman = queen (0.961)
paris - france + england = london (0.868)
prince - boy + girl = princess (0.878)
```

And a similarity score: `cat` and `dog` score 0.878, while `cat` and
`apple` score only 0.237 — the model knows pets belong together and
fruit belongs somewhere else.

## Ask your own questions

```bash
python embeddings.py --word queen
python embeddings.py --similar cat dog
python embeddings.py --analogy king man woman
```

## How to run the tests

```bash
pytest test_embeddings.py -v
```

## How it works (in a few lines)

- **Embeddings:** every word gets a list of 30 numbers — a point in
  30-dimensional space. Words with similar meanings end up pointing
  in almost the same direction.
- **Skip-gram:** for every word, the model looks at the words around
  it (its context window, 2 words each side) and nudges the word's
  numbers so it gets better at predicting those neighbours.
- **Negative sampling:** the model also sees a few random "wrong"
  words and learns to push away from them, so it cannot cheat by
  predicting everything.
- **Cosine similarity:** how close two words are is just the angle
  between their vectors — 1 means the same direction, 0 means
  unrelated, -1 means opposite.
- **Analogies:** word maths works because meaning becomes direction.
  The "royalty" direction plus the "female" direction lands right
  next to "queen": `king - man + woman = queen`.
- **Stopwords:** filler words like "the" and "is" are dropped before
  training, so the model focuses on the words that carry meaning.

Training takes about 3 seconds on a normal laptop, and the seed is
fixed, so you get the same vectors every run.

## Try it yourself

Add your own sentences to the `CORPUS` in `embeddings.py` — for
example, sentences about cricket, cooking or Melbourne — retrain, and
ask `--word` about your new words. What does the model think is most
similar to "cricket"? Try changing `dim=30` to `dim=10` or `dim=100`:
does a bigger vector learn better, or just memorise more slowly?
