# Day 12 — TF-IDF Search Engine

A tiny search engine, like Google in its simplest form. It holds 12 short
documents (Python, neural networks, cooking, space, sleep and more) and
ranks them for your query — most relevant first.

## What it does

Type a question or a few words, and it prints the best matching documents
with a score from 0 to 1. For example, `"neural network training weights"`
returns the Neural networks document first, and `"bake bread"` returns
Baking bread first.

## How to run it

```bash
pip install -r requirements.txt
python search_engine.py "neural network training weights"
```

Or run it without arguments for interactive mode — type a query, press
Enter, and keep searching until you enter a blank line:

```bash
python search_engine.py
```

To run the tests:

```bash
pytest test_search_engine.py -v
```

## How it works (in a few lines)

- **TF** (term frequency): how often a word appears in a document.
  A word that shows up a lot in one document probably matters there.
- **IDF** (inverse document frequency): how rare a word is across all
  documents. A rare word like "photosynthesis" counts more than a common
  word like "water", because matching it is stronger evidence.
- **TF-IDF** multiplies the two, so every document becomes a row of
  numbers — one number per word.
- **Cosine similarity** measures the angle between your query's numbers
  and each document's numbers: 1.0 means a perfect match, 0 means
  nothing in common. Documents are sorted by this score, best first.
- Filler words like "the" and "is" are dropped before scoring, so they
  do not push documents up the ranking.

## Try it yourself

Add your own document to the `DOCUMENTS` list in `search_engine.py`
— for example a short paragraph about cricket or Bollywood — then
search for words from it and see it climb to the top of the results.
