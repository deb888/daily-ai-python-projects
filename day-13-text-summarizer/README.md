# Day 13 — Text Summarizer

A tiny summarizer, like the "TL;DR" at the top of a long article. It
reads a piece of text and picks out its most important sentences —
no new writing, just the best of what is already there. The built-in
example is a short article about the Apollo 11 Moon landing.

## What it does

Give it a text and it prints a short summary made of the original
sentences. For example, the 12-sentence Moon landing article becomes
3 sentences: the touchdown in the Sea of Tranquility, Armstrong's
famous first step, and the two-and-a-half-hour moonwalk.

## How to run it

```bash
pip install -r requirements.txt
python summarizer.py
```

Summarise your own text — from a file, or straight on the command line:

```bash
python summarizer.py --file my_article.txt --sentences 2
python summarizer.py --text "First sentence. Second sentence. Third sentence. Fourth sentence."
```

To run the tests:

```bash
pytest test_summarizer.py -v
```

## How it works (in a few lines)

- **Split:** the text is cut into sentences at full stops, `!` and `?`.
- **TF** (term frequency): how many times a word appears in one sentence.
  A word repeated in a sentence probably matters there.
- **IDF** (inverse document frequency): how rare a word is across all
  sentences. A word in just one sentence (like "quokka") is a strong
  clue; a word in every sentence tells us nothing.
- **Score:** each sentence gets the sum of its words' count x IDF,
  divided by the square root of its length so long sentences do not
  win just by having more words. Filler words like "the" and "is" are
  dropped first.
- **Pick:** the top-scoring sentences are returned in their original
  order, so the summary still reads like the article.

This is called **extractive** summarization — it extracts sentences
instead of writing new ones. It uses only the Python standard library,
no machine learning model needed.

## Try it yourself

Copy a news article or a Wikipedia paragraph into a text file and run
`summarizer.py --file your_file.txt --sentences 3`. Then try
`--sentences 1` and `--sentences 5` — how much of the meaning survives
in a single sentence?
