"""Day 12 — TF-IDF Search Engine.

A tiny search engine, the way Google worked in its simplest form:
turn every document into numbers (TF-IDF), turn your query into
numbers too, and rank the documents by how similar they are to the
query (cosine similarity). No internet, no database — just a small
built-in library of short documents.

Run it:
    python search_engine.py "neural network training weights"
    python search_engine.py            # interactive mode
"""

import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- A small library of documents: (title, text) -------------------------
DOCUMENTS = [
    ("Python basics",
     "Python is a beginner friendly programming language. It is easy to read, "
     "has simple syntax, and is widely used for automation, data analysis and "
     "web development."),
    ("Neural networks",
     "A neural network is a machine learning model inspired by the brain. It "
     "learns patterns from examples by adjusting weights during training, "
     "using a process called backpropagation and gradient descent."),
    ("Cooking pasta",
     "To cook pasta, boil a large pot of salted water, add the pasta and stir "
     "so it does not stick. Drain it after eight to ten minutes and toss it "
     "with olive oil and tomato sauce."),
    ("The Moon landing",
     "In 1969 Apollo 11 landed the first humans on the Moon. Neil Armstrong "
     "and Buzz Aldrin walked on the lunar surface while Michael Collins stayed "
     "in orbit aboard the command module."),
    ("Healthy sleep",
     "Adults need seven to nine hours of sleep each night. A regular bedtime, "
     "a dark quiet room and no screens before bed all help you fall asleep "
     "faster and wake up rested."),
    ("How search engines work",
     "A search engine crawls web pages, builds an index of the words on each "
     "page, and ranks the pages for a query by relevance. TF-IDF is one of "
     "the oldest ranking ideas: rare words count more than common ones."),
    ("Baking bread",
     "To bake bread, mix flour, water, yeast and salt, knead the dough until "
     "smooth, let it rise for an hour, shape a loaf and bake it in a hot oven "
     "until the crust turns golden brown."),
    ("Electric cars",
     "Electric cars run on batteries instead of petrol. They are charged from "
     "the power grid, produce no exhaust fumes, and their batteries can be "
     "recharged at home or at public charging stations."),
    ("Photosynthesis",
     "Photosynthesis is how plants make food. Leaves capture sunlight and use "
     "it to turn water and carbon dioxide into sugars, releasing oxygen as a "
     "by-product that animals breathe."),
    ("Learning a language",
     "The best way to learn a language is a little practice every day. Listen "
     "to native speakers, speak out loud even when you make mistakes, and read "
     "simple books in the language you are learning."),
    ("The stock market",
     "The stock market is where shares of companies are bought and sold. "
     "Prices rise and fall with company profits, interest rates and investor "
     "confidence, so investing always carries risk."),
    ("Gardening for beginners",
     "Start a garden with easy vegetables like tomatoes and lettuce. Give "
     "plants plenty of sunlight, water the soil not the leaves, and add "
     "compost to keep the soil rich and healthy."),
]


class SearchEngine:
    """A tiny TF-IDF search engine over a fixed list of documents."""

    def __init__(self, documents):
        self.documents = documents
        texts = [text for _, text in documents]
        # stop_words="english" drops filler words like "the" and "is".
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_vectors = self.vectorizer.fit_transform(texts)

    def search(self, query, top_n=3):
        """Return the top_n documents for a query as (title, score) pairs.

        Score is cosine similarity, 0 to 1. An empty query, or a query
        with no words the engine knows, returns an empty list.
        """
        query = query.strip()
        if not query:
            return []
        query_vector = self.vectorizer.transform([query])
        if query_vector.nnz == 0:  # none of the query words appear anywhere
            return []
        scores = cosine_similarity(query_vector, self.doc_vectors)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            (self.documents[i][0], round(float(scores[i]), 3))
            for i in ranked[:top_n]
            if scores[i] > 0
        ]

    def explain(self, query):
        """Show, for one query word, which documents contain it and how rare it is.

        Rare words get a bigger IDF weight, which is why matching a rare
        word matters more than matching a common one.
        """
        word = query.strip().lower()
        idf = dict(zip(self.vectorizer.get_feature_names_out(),
                       self.vectorizer.idf_))
        if word not in idf:
            return f"'{word}' does not appear in any document."
        hits = [title for title, text in self.documents
                if word in text.lower()]
        return (f"'{word}' appears in {len(hits)} document(s) "
                f"and has IDF weight {idf[word]:.2f} "
                f"(higher = rarer = counts more).")


def show_results(engine, query, top_n=3):
    results = engine.search(query, top_n=top_n)
    print(f'\nResults for "{query}":')
    if not results:
        print("  No matching documents. Try different words, e.g. 'python' or 'bread'.")
        return
    for rank, (title, score) in enumerate(results, start=1):
        print(f"  {rank}. {title}  (score {score})")


def main():
    engine = SearchEngine(DOCUMENTS)
    print(f"TF-IDF Search Engine — {len(DOCUMENTS)} documents indexed.")
    print("Try: 'neural network training weights' or 'bake bread'")

    if len(sys.argv) > 1:  # one-off query from the command line
        show_results(engine, " ".join(sys.argv[1:]))
        return

    # Interactive mode
    print("Type a query and press Enter (blank line to quit).")
    while True:
        query = input("\nSearch: ").strip()
        if not query:
            print("Goodbye!")
            break
        show_results(engine, query)
        print("  " + engine.explain(query.split()[0]))


if __name__ == "__main__":
    main()
