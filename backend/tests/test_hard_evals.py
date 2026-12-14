"""Tests for BM25, hard eval corpus, dev/test split, comparison."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bm25 import Bm25Index
from evals.hard_data import HARD_PAGES, HARD_QUESTIONS, split_questions
from evals.retrieval_compare import (
    compare_retrievers,
    refusal_analysis,
    tune_threshold,
)


def test_bm25_ranks_rare_word_chunk_first():
    index = Bm25Index()
    index.fit([
        "the cat sat on the mat all day",
        "photosynthesis chlorophyll sunlight leaves",
        "the dog sat on the mat all day",
    ])
    hits = index.search("chlorophyll", top_k=3)
    assert hits and hits[0][0] == 1 and hits[0][1] > 0


def test_bm25_length_normalization_prefers_short_chunk():
    index = Bm25Index()
    index.fit([
        "revenue " + "filler words about many other topics " * 20,
        "revenue report",
    ])
    scores = index.all_scores("revenue")
    assert scores[1] > scores[0]


def test_bm25_saturation_repeats_help_less_each_time():
    index = Bm25Index()
    index.fit(["apple", "apple apple", "apple " * 20, "banana orange"])
    scores = index.all_scores("apple")
    # More repeats still help, but 20x repeats is far from 20x score.
    assert scores[2] > scores[1] > scores[0] > 0
    assert scores[2] < 3 * scores[0]


def test_bm25_no_shared_word_scores_zero():
    index = Bm25Index()
    index.fit(["cats and dogs", "birds and fish"])
    assert index.all_scores("quantum") == [0.0, 0.0]
    assert index.search("quantum") == []


def test_hard_corpus_is_messy():
    text = "\n".join(page for _n, page in HARD_PAGES)
    assert len(HARD_PAGES) >= 12
    assert "|" in text  # tables as text
    # Similar numbers, years and names that confuse retrieval.
    for token in ["4,812", "4,821", "Meera Shah", "Meera Shaikh",
                  "Arjun Rao", "Arjun Rane", "2021", "2024"]:
        assert token in text
    categories = Counter(q["category"] for q in HARD_QUESTIONS)
    assert categories["unanswerable"] >= 8
    assert categories["table"] >= 5
    for q in HARD_QUESTIONS:
        if q["answerable"]:
            assert q["expected_keywords"] and q["expected_pages"]
        else:
            assert q["expected_keywords"] == []


def test_split_is_deterministic_stratified_dev_test():
    first = split_questions()
    second = split_questions()
    assert [q["split"] for q in first] == [q["split"] for q in second]
    dev = [q for q in first if q["split"] == "dev"]
    test = [q for q in first if q["split"] == "test"]
    assert len(dev) + len(test) == len(HARD_QUESTIONS)
    for split in (dev, test):
        cats = Counter(q["category"] for q in split)
        assert cats["unanswerable"] >= 3
        assert cats["direct"] >= 3
        assert sum(1 for q in split if q["answerable"]) >= 10
    # No question in both splits.
    assert not ({q["question"] for q in dev}
                & {q["question"] for q in test})


def test_tune_threshold_uses_dev_and_never_refuses_answerable_dev():
    dev = [
        {"question": "a", "answerable": True},
        {"question": "b", "answerable": True},
        {"question": "c", "answerable": False},
        {"question": "d", "answerable": False},
    ]
    threshold, correct_percent = tune_threshold(dev, [0.4, 0.2, 0.1, 0.3])
    assert threshold <= 0.2  # weakest answerable dev score kept
    assert correct_percent == 50.0  # 0.1 refused, 0.3 not


def test_refusal_analysis_lists_every_failure():
    questions = [
        {"question": "good", "answerable": True, "category": "direct",
         "split": "test"},
        {"question": "weak good", "answerable": True,
         "category": "paraphrased", "split": "test"},
        {"question": "near miss", "answerable": False,
         "category": "unanswerable", "split": "test"},
        {"question": "far miss", "answerable": False,
         "category": "unanswerable", "split": "test"},
    ]
    analysis = refusal_analysis(questions, [0.5, 0.05, 0.4, 0.01], 0.12)
    assert analysis["kept_answers"] == 1
    assert analysis["correct_refusals"] == 1
    assert [f["question"] for f in analysis["false_refusals"]] == ["weak good"]
    assert [f["question"] for f in analysis["false_answers"]] == ["near miss"]


def test_compare_retrievers_offline_is_honest():
    report = compare_retrievers(allow_api=False)
    assert report["dev_questions"] + report["test_questions"] == len(
        HARD_QUESTIONS)
    assert report["chosen_hybrid_alpha_from_dev"] is None
    for name in ("tfidf", "bm25"):
        ranker = report["rankers"][name]
        assert ranker["status"] == "ok"
        for split in ("dev", "test"):
            assert ranker[split]["hit_at_1_percent"] is not None
            assert ranker[split]["hit_at_3_percent"] is not None
            assert ranker[split]["mrr"] is not None
        # Tuning never refuses an answerable dev question.
        assert ranker["refusal_dev"]["false_refusals"] == []
    for name in ("embeddings_only", "hybrid_alpha_0.25",
                 "hybrid_alpha_0.5", "hybrid_alpha_0.75"):
        ranker = report["rankers"][name]
        assert ranker["status"] == "not_run_offline"
        assert ranker["dev"] is None and ranker["test"] is None
