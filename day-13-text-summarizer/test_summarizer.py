"""Tests for Day 13 — Text Summarizer."""

from summarizer import (
    SAMPLE_TEXT,
    score_sentences,
    split_sentences,
    summarize,
    tokenize,
)


def test_summary_has_the_requested_number_of_sentences():
    assert len(summarize(SAMPLE_TEXT, 3)) == 3
    assert len(summarize(SAMPLE_TEXT, 2)) == 2


def test_summary_sentences_come_from_the_original_text():
    original = split_sentences(SAMPLE_TEXT)
    for sentence in summarize(SAMPLE_TEXT, 3):
        assert sentence in original


def test_summary_keeps_the_original_order():
    original = split_sentences(SAMPLE_TEXT)
    summary = summarize(SAMPLE_TEXT, 4)
    positions = [original.index(s) for s in summary]
    assert positions == sorted(positions)


def test_empty_text_gives_empty_summary():
    assert summarize("", 3) == []
    assert summarize("   ", 3) == []


def test_single_sentence_text_returns_that_sentence():
    assert summarize("Only one sentence here.", 3) == ["Only one sentence here."]


def test_asking_for_more_than_available_returns_everything():
    text = "First sentence. Second sentence."
    assert summarize(text, 10) == ["First sentence.", "Second sentence."]


def test_sentence_with_the_rare_repeated_word_scores_highest():
    # "quokka" appears twice in one sentence and nowhere else, so that
    # sentence should win the top spot in a 1-sentence summary.
    text = (
        "The weather was fine today. "
        "The quokka is a small marsupial and the quokka lives in Australia. "
        "People went to work as usual."
    )
    assert summarize(text, 1)[0].startswith("The quokka")


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("The Cat sat on the Mat.") == ["cat", "sat", "mat"]


def test_split_sentences_keeps_punctuation():
    assert split_sentences("Hello world! How are you? I am fine.") == [
        "Hello world!",
        "How are you?",
        "I am fine.",
    ]


def test_scores_are_one_per_sentence_and_not_negative():
    scores = score_sentences(split_sentences(SAMPLE_TEXT))
    assert len(scores) == len(split_sentences(SAMPLE_TEXT))
    assert all(score >= 0 for score in scores)
