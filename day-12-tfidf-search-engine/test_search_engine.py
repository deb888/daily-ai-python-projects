"""Tests for Day 12 — TF-IDF Search Engine."""

from search_engine import DOCUMENTS, SearchEngine


def make_engine():
    return SearchEngine(DOCUMENTS)


def test_python_query_finds_python_doc():
    engine = make_engine()
    results = engine.search("python programming language")
    assert results, "expected at least one result"
    assert results[0][0] == "Python basics"


def test_bread_query_finds_baking_doc():
    engine = make_engine()
    results = engine.search("bake bread oven")
    assert results[0][0] == "Baking bread"


def test_neural_network_query_finds_neural_doc():
    engine = make_engine()
    results = engine.search("neural network learns weights")
    assert results[0][0] == "Neural networks"


def test_results_are_ranked_best_first():
    engine = make_engine()
    results = engine.search("sleep night bedtime")
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0][0] == "Healthy sleep"


def test_scores_are_between_zero_and_one():
    engine = make_engine()
    for _, score in engine.search("electric car battery"):
        assert 0 < score <= 1


def test_empty_query_returns_nothing():
    engine = make_engine()
    assert engine.search("") == []
    assert engine.search("   ") == []


def test_unknown_words_return_nothing():
    engine = make_engine()
    assert engine.search("zxqv blorp flibberty") == []


def test_case_does_not_matter():
    engine = make_engine()
    lower = engine.search("photosynthesis plants sunlight")
    upper = engine.search("PHOTOSYNTHESIS PLANTS SUNLIGHT")
    assert [t for t, _ in lower] == [t for t, _ in upper]


def test_top_n_limits_results():
    engine = make_engine()
    assert len(engine.search("water", top_n=2)) == 2
    assert len(engine.search("water", top_n=1)) == 1


def test_explain_rare_word_has_higher_idf():
    engine = make_engine()
    # "photosynthesis" appears in 1 doc, "water" in several: rarer = higher IDF.
    idf = dict(zip(engine.vectorizer.get_feature_names_out(),
                   engine.vectorizer.idf_))
    assert idf["photosynthesis"] > idf["water"]


def test_explain_unknown_word():
    engine = make_engine()
    assert "does not appear" in engine.explain("blorp")
