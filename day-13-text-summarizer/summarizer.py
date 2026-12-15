"""Day 13 — Text Summarizer (extractive, TF-IDF).

Reads a piece of text and picks out its most important sentences.
"Extractive" means it does not write new sentences — it just chooses
the best ones from the original, in their original order.

How it scores a sentence: words that appear a lot in one sentence but
rarely in the rest of the text count the most (TF-IDF). A sentence full
of such words is probably carrying the main idea.

Run it with no arguments to summarise the built-in Moon landing article:

    python summarizer.py

Or summarise your own text:

    python summarizer.py --sentences 2 --file my_article.txt
    python summarizer.py --text "First sentence. Second sentence. Third sentence."
"""

import argparse
import math
import re
import sys

# Small filler words that carry almost no meaning. Dropping them keeps
# the scores focused on the words that actually say something.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "of", "to",
    "in", "on", "at", "by", "for", "with", "from", "as", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "he", "she", "they", "we", "you", "i", "his", "her", "their",
    "our", "your", "not", "no", "do", "does", "did", "have", "has", "had",
    "will", "would", "can", "could", "should", "there", "here", "when",
    "where", "who", "which", "what", "all", "also", "more", "most",
    "one", "two", "first", "after", "before", "over", "under", "into",
}

SAMPLE_TEXT = (
    "On 20 July 1969, Apollo 11 landed the first humans on the Moon. "
    "Astronauts Neil Armstrong and Buzz Aldrin touched down in the Sea of Tranquility while Michael Collins stayed in orbit aboard the command module. "
    "Armstrong stepped onto the lunar surface and spoke the famous words about one small step for a man and one giant leap for mankind. "
    "The two moonwalkers spent about two and a half hours outside, collecting rock samples and setting up scientific instruments. "
    "Their landing site was chosen because it was flat, smooth and lit by the Sun, which made the landing safer. "
    "Back on Earth, around 600 million people watched the landing on television, the largest audience in history at the time. "
    "The astronauts left behind a plaque, an American flag and a seismometer to measure moonquakes. "
    "They also left a small silicon disc carrying messages of goodwill from leaders of 73 countries. "
    "After 21 hours on the surface, Armstrong and Aldrin lifted off to rejoin Collins in orbit. "
    "The three astronauts splashed down safely in the Pacific Ocean on 24 July 1969. "
    "Apollo 11 proved that the technology for a crewed lunar landing worked, and it fulfilled the goal set by President Kennedy in 1961. "
    "The mission returned 21.5 kilograms of lunar rock, which scientists still study today."
)


def split_sentences(text):
    """Split text into sentences, keeping the full stop (or ! or ?)."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def tokenize(sentence):
    """Lowercase words of a sentence, minus stopwords."""
    words = re.findall(r"[a-z]+", sentence.lower())
    return [w for w in words if w not in STOPWORDS]


def score_sentences(sentences):
    """Give every sentence a TF-IDF score.

    TF (term frequency): how many times a word appears in this sentence.
    IDF (inverse document frequency): how rare the word is across all
    sentences — a word in every sentence tells us nothing, a word in
    just one sentence is a strong clue. The score is the sum of each
    word's count x IDF, divided by the square root of the sentence
    length so very long sentences do not win just by having more words.
    """
    tokenised = [tokenize(s) for s in sentences]
    n_sentences = len(sentences)

    # How many sentences contain each word?
    doc_freq = {}
    for words in tokenised:
        for word in set(words):
            doc_freq[word] = doc_freq.get(word, 0) + 1

    scores = []
    for words in tokenised:
        if not words:
            scores.append(0.0)
            continue
        score = 0.0
        for word in set(words):
            tf = words.count(word)
            idf = math.log((1 + n_sentences) / (1 + doc_freq[word])) + 1
            score += tf * idf
        scores.append(score / math.sqrt(len(words)))
    return scores


def summarize(text, n=3):
    """Return the n most important sentences, in their original order."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    if n >= len(sentences):
        return sentences

    scores = score_sentences(sentences)
    # Pick the top n by score, then put them back in reading order.
    top_indexes = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)[:n]
    return [sentences[i] for i in sorted(top_indexes)]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarise a text by picking its best sentences.")
    parser.add_argument("--sentences", "-n", type=int, default=3,
                        help="how many sentences the summary should have (default: 3)")
    parser.add_argument("--file", "-f", help="path to a text file to summarise")
    parser.add_argument("--text", "-t", help="text to summarise, in quotes")
    args = parser.parse_args(argv)

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        text = SAMPLE_TEXT

    sentences = split_sentences(text)
    summary = summarize(text, args.sentences)

    print(f"Original: {len(sentences)} sentences")
    print(f"Summary:  {len(summary)} sentences\n")
    for sentence in summary:
        print(f"- {sentence}")


if __name__ == "__main__":
    main(sys.argv[1:])
