"""Day 14 — Word Embeddings Explorer (tiny Word2Vec, from scratch).

Words that appear in similar places mean similar things. "Cat" and "dog"
both appear next to "pet", "chases" and "eats", so their vectors end up
close together. This project trains a small skip-gram Word2Vec model on
a tiny hand-written corpus — no big download, no pre-trained model — and
lets you explore what it learned:

- most_similar("king")  -> words with the closest meaning
- similarity("cat", "dog") -> a number from -1 to 1
- analogy("king", "man", "woman") -> "king is to man as woman is to ... ?"

Run it with no arguments to train and see a demo:

    python embeddings.py

Or ask your own questions:

    python embeddings.py --word cat
    python embeddings.py --similar cat dog
    python embeddings.py --analogy king man woman

How it learns (skip-gram with negative sampling): for every word, the
model looks at the words around it (its context) and nudges the word's
vector so it can predict those neighbours. It also sees a few random
"wrong" words and learns to push away from them. After many passes,
words that share neighbours — like "king" and "queen" — point in almost
the same direction. Similarity is then just the angle between two
vectors (cosine similarity), and analogies are vector maths:
king - man + woman lands right next to queen.
"""

import argparse
import math
import re
import sys
from collections import Counter

import numpy as np

# A tiny corpus of short, simple sentences. The patterns are deliberate:
# words that share a context (king/queen both "rule the kingdom") end up
# with similar vectors, and parallel sentences (Paris/France, London/
# England) teach the model the capital-of relationship.
CORPUS = """
The king rules the kingdom.
The queen rules the kingdom.
The prince is the son of the king.
The princess is the daughter of the queen.
The king lives in the palace.
The queen lives in the palace.
The prince lives in the palace.
The princess lives in the palace.
The man is a king.
The woman is a queen.
The boy is a prince.
The girl is a princess.
The man works in the field.
The woman works in the field.
The boy plays in the garden.
The girl plays in the garden.
Paris is the capital of France.
London is the capital of England.
Berlin is the capital of Germany.
Rome is the capital of Italy.
France is a country in Europe.
England is a country in Europe.
Germany is a country in Europe.
Italy is a country in Europe.
The cat is a pet.
The dog is a pet.
The cat chases the mouse.
The dog chases the cat.
The cat drinks milk.
The dog eats meat.
The mouse eats cheese.
The bird sings in the tree.
The bird flies in the sky.
The fish swims in the river.
The fish lives in water.
An apple is a fruit.
A banana is a fruit.
An orange is a fruit.
Fruit is food.
Bread is food.
Cheese is food.
The apple grows on a tree.
The banana grows on a tree.
The orange grows on a tree.
The man eats bread.
The woman eats bread.
The boy eats an apple.
The girl eats a banana.
The king eats fruit.
The queen eats fruit.
The sun shines in the sky.
The moon shines at night.
The sun is hot.
The moon is cold.
The river flows to the sea.
The rain falls from the sky.
The cat is an animal.
The dog is an animal.
The mouse is an animal.
The bird is an animal.
The fish is an animal.
Apple and banana are fruit.
Paris is in France.
London is in England.
"""

# Filler words that carry almost no meaning. Dropping them keeps the
# model focused on the words that actually say something.
STOPWORDS = {
    "a", "an", "the", "and", "or", "is", "are", "was", "were", "be",
    "in", "on", "at", "of", "to", "from", "can", "it", "its",
    "this", "that", "as", "by", "for", "with",
}


def tokenize(text):
    """Lowercase words of a text, minus stopwords."""
    words = re.findall(r"[a-z]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def sigmoid(x):
    """Squash a number into 0..1. Clipped so big values cannot overflow."""
    return 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, x))))


class WordEmbeddings:
    """A tiny skip-gram Word2Vec model trained from scratch with numpy."""

    def __init__(self, dim=30, window=2, epochs=150, lr=0.05,
                 negative=5, seed=42):
        self.dim = dim
        self.window = window
        self.epochs = epochs
        self.lr = lr
        self.negative = negative
        self.seed = seed
        self.vocab = []
        self.word_to_index = {}
        self.vectors = None

    def train(self, sentences):
        """Train on a list of tokenised sentences (lists of words)."""
        rng = np.random.default_rng(self.seed)
        counts = Counter(word for s in sentences for word in s)
        self.vocab = sorted(counts)
        self.word_to_index = {w: i for i, w in enumerate(self.vocab)}
        n_words = len(self.vocab)

        # Each word gets two vectors: one for when it is the centre word
        # (input) and one for when it is a neighbour (output). We keep
        # the input vectors as the final embeddings.
        input_vectors = (rng.random((n_words, self.dim)) - 0.5) / self.dim
        output_vectors = np.zeros((n_words, self.dim))

        # Every (centre word, neighbour word) pair inside the window.
        pairs = []
        for sentence in sentences:
            ids = [self.word_to_index[w] for w in sentence]
            for i, centre in enumerate(ids):
                for j in range(max(0, i - self.window),
                               min(len(ids), i + self.window + 1)):
                    if j != i:
                        pairs.append((centre, ids[j]))
        pairs = np.array(pairs)

        # Random "wrong" words are drawn from the word frequencies,
        # raised to 0.75 so rare words still get picked sometimes.
        freq = np.array([counts[w] for w in self.vocab], dtype=float)
        neg_dist = freq ** 0.75
        neg_dist /= neg_dist.sum()

        for epoch in range(self.epochs):
            rng.shuffle(pairs, axis=0)
            # Learning rate fades out as training goes on.
            lr = self.lr * (1 - epoch / self.epochs) + 0.0001
            for centre, context in pairs:
                # One real neighbour (label 1) plus a few random words
                # (label 0) that should NOT be neighbours.
                targets = [(context, 1)]
                for drawn in rng.choice(n_words, size=self.negative,
                                        p=neg_dist):
                    if drawn != centre:
                        targets.append((int(drawn), 0))
                for target, label in targets:
                    v_in = input_vectors[centre]
                    v_out = output_vectors[target]
                    # How wrong is the current guess? Move both vectors
                    # a small step in the direction that fixes it.
                    error = lr * (label - sigmoid(float(np.dot(v_in, v_out))))
                    input_vectors[centre] = v_in + error * v_out
                    output_vectors[target] = v_out + error * v_in

        self.vectors = input_vectors
        return self

    def _vector(self, word):
        """The vector for a word, or a clear error if it is unknown."""
        if word not in self.word_to_index:
            known = ", ".join(self.vocab)
            raise ValueError(
                f"Unknown word: {word!r}. Known words are: {known}")
        return self.vectors[self.word_to_index[word]]

    @staticmethod
    def cosine(vec_a, vec_b):
        """Cosine similarity: 1 = same direction, 0 = unrelated,
        -1 = opposite direction."""
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def similarity(self, word_a, word_b):
        """How similar two words are, from -1 (opposite) to 1 (same)."""
        return self.cosine(self._vector(word_a), self._vector(word_b))

    def most_similar(self, word, topn=5):
        """The topn words closest in meaning to the given word."""
        vec = self._vector(word)
        scored = [(w, self.cosine(vec, self._vector(w)))
                  for w in self.vocab if w != word]
        return sorted(scored, key=lambda item: -item[1])[:topn]

    def analogy(self, word_a, word_b, word_c, topn=3):
        """Solve "a is to b as c is to ... ?" with vector maths.

        Example: analogy("king", "man", "woman") computes
        king - man + woman and returns the closest word: queen.
        """
        vec = self._vector(word_a) - self._vector(word_b) + self._vector(word_c)
        scored = [(w, self.cosine(vec, self._vector(w)))
                  for w in self.vocab
                  if w not in (word_a, word_b, word_c)]
        return sorted(scored, key=lambda item: -item[1])[:topn]


def train_default():
    """Train a model on the built-in corpus with the default settings."""
    sentences = [tokenize(line) for line in CORPUS.strip().split("\n")]
    model = WordEmbeddings().train(sentences)
    print(f"Trained on {len(sentences)} sentences, "
          f"{len(model.vocab)} unique words, "
          f"{model.dim}-dimensional vectors.\n")
    return model


def show_demo(model):
    """Print a few examples of what the model learned."""
    for word in ["king", "cat", "paris", "apple"]:
        print(f"Words most similar to '{word}':")
        for similar, score in model.most_similar(word):
            print(f"  {similar:12s} {score:.3f}")
        print()

    print("Analogies (a - b + c = ?):")
    for a, b, c in [("king", "man", "woman"),
                    ("paris", "france", "england"),
                    ("prince", "boy", "girl")]:
        answer = model.analogy(a, b, c, topn=1)[0]
        print(f"  {a} - {b} + {c} = {answer[0]} ({answer[1]:.3f})")

    print(f"\nsimilarity('cat', 'dog')   = "
          f"{model.similarity('cat', 'dog'):.3f}")
    print(f"similarity('cat', 'apple') = "
          f"{model.similarity('cat', 'apple'):.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Explore tiny word embeddings trained from scratch.")
    parser.add_argument("--word", "-w",
                        help="show the words most similar to this word")
    parser.add_argument("--similar", "-s", nargs=2, metavar=("WORD1", "WORD2"),
                        help="score how similar two words are")
    parser.add_argument("--analogy", "-a", nargs=3,
                        metavar=("A", "B", "C"),
                        help='solve "A is to B as C is to ... ?"')
    args = parser.parse_args(argv)

    model = train_default()

    if args.word:
        print(f"Words most similar to '{args.word}':")
        for similar, score in model.most_similar(args.word):
            print(f"  {similar:12s} {score:.3f}")
    elif args.similar:
        word_a, word_b = args.similar
        print(f"similarity('{word_a}', '{word_b}') = "
              f"{model.similarity(word_a, word_b):.3f}")
    elif args.analogy:
        a, b, c = args.analogy
        print(f"{a} - {b} + {c} = ?")
        for answer, score in model.analogy(a, b, c):
            print(f"  {answer:12s} {score:.3f}")
    else:
        show_demo(model)


if __name__ == "__main__":
    main(sys.argv[1:])
