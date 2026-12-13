"""Tests for hand-written tokenization, chunking, TF-IDF and cosine search."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import TfidfIndex, chunk_pages, tokenize


def test_tokenize_lowercases_and_removes_stopwords():
    tokens = tokenize("The Quick Brown Fox jumps over the Lazy Dog!")
    assert "the" not in tokens
    assert "quick" in tokens
    assert "fox" in tokens
    assert all(tok == tok.lower() for tok in tokens)


def test_tokenize_keeps_numbers():
    assert "2023" in tokenize("Chandrayaan-3 landed in 2023.")


def test_chunk_pages_keeps_page_numbers():
    pages = [(1, "First page sentence one. First page sentence two."),
             (2, "Second page has its own sentence.")]
    chunks = chunk_pages(pages)
    assert chunks
    assert {c["page"] for c in chunks} == {1, 2}
    page_two = [c for c in chunks if c["page"] == 2]
    assert "Second page" in page_two[0]["text"]


def test_chunk_pages_respects_size_and_overlaps():
    sentences = " ".join(
        f"Sentence number {i} talks about topic {i} in some detail here."
        for i in range(60)
    )
    chunks = chunk_pages([(1, sentences)], chunk_size=400, overlap=120)
    assert len(chunks) > 3
    # Chunks stay near the requested size (sentence packing may exceed
    # it slightly by one sentence, never by a lot).
    assert all(len(c["text"]) <= 400 + 120 for c in chunks)
    # Overlap: the start of a later chunk repeats text from the previous one.
    assert any(
        chunks[i + 1]["text"][:40] in chunks[i]["text"]
        for i in range(len(chunks) - 1)
    )


def test_chunk_pages_keeps_decimal_numbers_together():
    chunks = chunk_pages([(1, "Gravity accelerates objects at 9.8 metres per second.")])
    assert "9.8" in chunks[0]["text"]


def test_chunk_pages_empty_text_gives_no_chunks():
    assert chunk_pages([(1, ""), (2, "   ")]) == []


def test_tfidf_relevant_chunk_ranks_first():
    texts = [
        "Photosynthesis uses sunlight and chlorophyll to make glucose in leaves.",
        "The French Revolution began in 1789 with the storming of the Bastille.",
        "Mount Everest is the highest mountain in the Himalayas.",
    ]
    index = TfidfIndex()
    index.fit(texts)
    hits = index.search("How does chlorophyll help photosynthesis?", top_k=3)
    assert hits, "expected at least one hit"
    assert hits[0][0] == 0
    assert hits[0][1] > 0


def test_tfidf_scores_are_cosine_like():
    index = TfidfIndex()
    index.fit(["cats and dogs are animals", "stocks and bonds are investments"])
    hits = index.search("cats dogs animals", top_k=2)
    assert hits[0][0] == 0
    assert 0 < hits[0][1] <= 1.0


def test_tfidf_no_shared_words_returns_nothing():
    index = TfidfIndex()
    index.fit(["photosynthesis chlorophyll sunlight leaves"])
    assert index.search("quantum blockchain cryptocurrency") == []


def test_tfidf_rare_word_beats_common_word():
    # "zebra" is rare, "animal" is in every chunk: a zebra question must
    # rank the zebra chunk first even though both chunks mention animal.
    texts = [
        "The zebra is an animal with black and white stripes.",
        "The elephant is an animal with a long trunk and big ears.",
        "The giraffe is an animal with a very long neck.",
    ]
    index = TfidfIndex()
    index.fit(texts)
    hits = index.search("zebra animal", top_k=3)
    assert hits[0][0] == 0


def test_index_round_trips_through_dict():
    index = TfidfIndex()
    index.fit(["alpha beta gamma", "delta epsilon zeta"])
    restored = TfidfIndex.from_dict(index.to_dict())
    hits = restored.search("alpha gamma", top_k=1)
    assert hits and hits[0][0] == 0
