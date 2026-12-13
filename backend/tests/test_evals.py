"""Tests for eval scoring logic and the sample eval suite (offline)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.run_evals import run_evals
from evals.sample_data import EVAL_QUESTIONS
from evals.scoring import (
    aggregate,
    answer_keyword_score,
    keyword_hits,
    retrieval_hit,
)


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


def test_aggregate_without_answers_reports_none_not_fake_zero():
    summary = aggregate([{"retrieval_hit": True, "answer_score": None}])
    assert summary["answer_score_percent"] is None


def test_sample_set_has_15_questions():
    assert len(EVAL_QUESTIONS) == 15
    for item in EVAL_QUESTIONS:
        assert item["question"].strip()
        assert item["expected_keywords"]


def test_run_evals_retrieval_only_is_real_and_high():
    # generate_answers=False: pure offline retrieval measurement.
    report = run_evals(generate_answers=False)
    summary = report["summary"]
    assert summary["total_questions"] == 15
    assert len(report["results"]) == 15
    # The sample set is written so TF-IDF should retrieve well; require
    # a strong but not perfect score so the test stays honest.
    assert summary["retrieval_hit_rate_percent"] >= 80.0
    assert summary["answer_score_percent"] is None
