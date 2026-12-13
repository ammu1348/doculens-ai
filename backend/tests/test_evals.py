"""Tests for eval scoring logic and the sample eval suite (offline)."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.run_evals import run_evals
from evals.sample_data import EVAL_QUESTIONS
from evals.scoring import (
    aggregate,
    answer_keyword_score,
    first_relevant_rank,
    is_refusal,
    keyword_hits,
    reciprocal_rank,
    retrieval_hit,
)
from rag import RETRIEVAL_REFUSAL_THRESHOLD, is_low_confidence


def test_keyword_hits_is_case_insensitive():
    assert keyword_hits("Chlorophyll absorbs SUNLIGHT", ["chlorophyll", "oxygen"]) == [
        "chlorophyll"
    ]


def test_retrieval_hit_checks_all_chunks():
    chunks = ["Nothing relevant here.", "The rover was named Pragyan."]
    assert retrieval_hit(chunks, ["pragyan"]) is True
    assert retrieval_hit(chunks, ["vikram"]) is False


def test_answer_keyword_score_is_a_fraction():
    assert answer_keyword_score("Hillary and Tenzing Norgay", ["hillary", "tenzing"]) == 1.0
    assert answer_keyword_score("Only Hillary", ["hillary", "tenzing"]) == 0.5
    assert answer_keyword_score("No match", ["hillary"]) == 0.0
    assert answer_keyword_score("anything", []) == 0.0


def test_reciprocal_rank_rewards_ranking_right_chunk_first():
    chunks = ["Nothing relevant.", "Still nothing.", "The rover was Pragyan."]
    assert first_relevant_rank(chunks, ["pragyan"]) == 3
    assert reciprocal_rank(chunks, ["pragyan"]) == 1 / 3
    assert reciprocal_rank(chunks[::-1], ["pragyan"]) == 1.0
    assert reciprocal_rank(chunks, ["vikram"]) == 0.0
    assert first_relevant_rank(chunks, ["vikram"]) is None


def test_is_refusal_detects_grounded_refusal_not_answers():
    assert is_refusal("This information is not in the document.") is True
    assert is_refusal("The document does not contain that.") is True
    assert is_refusal("The rover was named Pragyan [1].") is False
    assert is_refusal(None) is False
    assert is_refusal("") is False


def test_refusal_threshold_gate():
    assert is_low_confidence(None) is True
    assert is_low_confidence(0.0) is True
    assert is_low_confidence(RETRIEVAL_REFUSAL_THRESHOLD - 0.01) is True
    assert is_low_confidence(RETRIEVAL_REFUSAL_THRESHOLD) is False
    assert is_low_confidence(0.4) is False


def test_aggregate_percentages():
    results = [
        {"retrieval_hit": True, "answer_score": 1.0},
        {"retrieval_hit": True, "answer_score": 0.5},
        {"retrieval_hit": False, "answer_score": None},
        {"retrieval_hit": True, "answer_score": None},
    ]
    summary = aggregate(results)
    assert summary["total_questions"] == 4
    assert summary["retrieval_hit_rate_percent"] == 75.0
    assert summary["answers_run"] == 2
    assert summary["answer_score_percent"] == 75.0


def test_aggregate_mrr_and_correct_refusal():
    results = [
        {"answerable": True, "category": "direct", "retrieval_hit": True,
         "reciprocal_rank": 1.0, "answer_score": 1.0, "passed": True},
        {"answerable": True, "category": "paraphrased", "retrieval_hit": True,
         "reciprocal_rank": 0.5, "answer_score": None, "passed": True},
        {"answerable": True, "category": "multi_hop", "retrieval_hit": False,
         "reciprocal_rank": 0.0, "answer_score": None, "passed": False},
        {"answerable": False, "category": "unanswerable", "retrieval_hit": False,
         "correct_refusal": True, "answer_score": None, "passed": True},
        {"answerable": False, "category": "unanswerable", "retrieval_hit": False,
         "correct_refusal": False, "answer_score": None, "passed": False},
    ]
    summary = aggregate(results)
    assert summary["answerable_questions"] == 3
    assert summary["unanswerable_questions"] == 2
    # Hit rate denominator is answerable only: 2/3, not 2/5.
    assert summary["retrieval_hit_rate_percent"] == 66.7
    assert summary["mrr"] == 0.5  # (1.0 + 0.5 + 0.0) / 3
    assert summary["correct_refusals"] == 1
    assert summary["correct_refusal_rate_percent"] == 50.0
    assert summary["by_category"]["unanswerable"]["total"] == 2


def test_aggregate_without_answers_reports_none_not_fake_zero():
    summary = aggregate([{"retrieval_hit": True, "answer_score": None}])
    assert summary["answer_score_percent"] is None
    assert summary["correct_refusal_rate_percent"] is None


def test_sample_set_has_45_questions_with_unanswerable():
    assert len(EVAL_QUESTIONS) == 45
    categories = Counter(item["category"] for item in EVAL_QUESTIONS)
    assert categories["direct"] >= 15
    assert categories["paraphrased"] >= 5
    assert categories["multi_hop"] >= 3
    assert categories["unanswerable"] >= 8
    for item in EVAL_QUESTIONS:
        assert item["question"].strip()
        if item["answerable"]:
            assert item["expected_keywords"]
            assert item["category"] != "unanswerable"
        else:
            assert item["category"] == "unanswerable"
            assert item["expected_keywords"] == []


def test_run_evals_offline_metrics_are_real():
    # generate_answers=False: pure offline measurement, no API key.
    report = run_evals(generate_answers=False)
    summary = report["summary"]
    assert summary["total_questions"] == 45
    assert len(report["results"]) == 45
    assert summary["answerable_questions"] == 35
    assert summary["unanswerable_questions"] == 10
    # The sample set is written so TF-IDF should retrieve well; require
    # a strong but not perfect score so the test stays honest.
    assert summary["retrieval_hit_rate_percent"] >= 80.0
    assert summary["mrr"] is not None and summary["mrr"] >= 0.8
    # Threshold refusal catches most unanswerable questions offline;
    # near-misses sharing words with the document need the LLM refusal.
    assert summary["correct_refusal_rate_percent"] >= 50.0
    assert summary["answer_score_percent"] is None
    assert report["refusal_threshold"] == RETRIEVAL_REFUSAL_THRESHOLD
    # No answerable question may be wrongly refused by the threshold.
    wrongly_refused = [
        r for r in report["results"] if r["answerable"] and r["refused"]
    ]
    assert wrongly_refused == []
