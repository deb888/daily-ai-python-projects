"""Tests for Day 14 — Word Embeddings Explorer."""

import numpy as np
import pytest

from embeddings import CORPUS, WordEmbeddings, tokenize


@pytest.fixture(scope="module")
def model():
    """One trained model shared by all tests (training takes a few seconds)."""
    sentences = [tokenize(line) for line in CORPUS.strip().split("\n")]
    return WordEmbeddings().train(sentences)


def test_vocab_contains_the_expected_words(model):
    for word in ["king", "queen", "cat", "dog", "paris", "apple"]:
        assert word in model.vocab


def test_most_similar_returns_five_results_without_the_word_itself(model):
    results = model.most_similar("king", topn=5)
    assert len(results) == 5
    assert all(word != "king" for word, _ in results)


def test_cat_is_closest_to_dog_and_other_pets(model):
    similar = [word for word, _ in model.most_similar("cat", topn=5)]
    assert "dog" in similar
    assert "pet" in similar


def test_apple_is_closest_to_other_fruit(model):
    similar = [word for word, _ in model.most_similar("apple", topn=5)]
    assert "banana" in similar
    assert "orange" in similar


def test_cat_is_more_similar_to_dog_than_to_apple(model):
    assert model.similarity("cat", "dog") > model.similarity("cat", "apple")


def test_king_minus_man_plus_woman_is_queen(model):
    assert model.analogy("king", "man", "woman", topn=1)[0][0] == "queen"


def test_paris_minus_france_plus_england_is_london(model):
    assert model.analogy("paris", "france", "england", topn=1)[0][0] == "london"


def test_prince_minus_boy_plus_girl_is_princess(model):
    assert model.analogy("prince", "boy", "girl", topn=1)[0][0] == "princess"


def test_similarity_is_symmetric_and_self_similarity_is_one(model):
    assert model.similarity("cat", "dog") == pytest.approx(
        model.similarity("dog", "cat"))
    assert model.similarity("king", "king") == pytest.approx(1.0)


def test_similarity_scores_stay_between_minus_one_and_one(model):
    for a, b in [("king", "queen"), ("cat", "apple"), ("paris", "fish")]:
        assert -1.0 <= model.similarity(a, b) <= 1.0


def test_unknown_word_raises_a_clear_error(model):
    with pytest.raises(ValueError, match="Unknown word"):
        model.most_similar("quokka")


def test_training_is_deterministic_with_the_same_seed():
    sentences = [tokenize(line) for line in CORPUS.strip().split("\n")]
    first = WordEmbeddings(seed=42).train(sentences)
    second = WordEmbeddings(seed=42).train(sentences)
    assert np.allclose(first.vectors, second.vectors)


def test_embeddings_have_the_requested_dimension(model):
    assert model.vectors.shape == (len(model.vocab), model.dim)


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("The Cat sat on the Mat.") == ["cat", "sat", "mat"]
