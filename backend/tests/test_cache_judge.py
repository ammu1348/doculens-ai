"""Phase 9 semantic cache + LLM-as-a-judge.

Embeddings and the judge LLM are always mocked; no network, no key.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cache import SemanticCache, document_key, normalize_question  # noqa: E402
from judge import (  # noqa: E402
    check_position_bias,
    parse_judge_response,
    parse_winner,
    run_judge_on_report,
)
from llm import LlmNotConfigured  # noqa: E402

KEY = document_key(["doc1"])
OTHER_KEY = document_key(["doc2"])


def _filled_cache():
    cache = SemanticCache(threshold=0.92)
    cache.store(
        "When will I get my refund?", KEY,
        "Refunds arrive in 5 days [1].",
        [{"filename": "policy.pdf", "page": 1}],
        question_embedding=[1.0, 0.0],
    )
    return cache


def test_cache_hit_on_paraphrase_embedding():
    cache = _filled_cache()
    # Paraphrase: different words, near-identical meaning vector.
    hit = cache.lookup("When do I get my money back?", KEY,
                       question_embedding=[0.99, 0.05])
    assert hit is not None
    assert hit["answer"].startswith("Refunds arrive")
    assert hit["similarity"] >= 0.92
    assert cache.stats()["hits"] == 1
    assert cache.stats()["api_calls_saved"] == 1


def test_cache_miss_on_different_question():
    cache = _filled_cache()
    miss = cache.lookup("How do I change my password?", KEY,
                        question_embedding=[0.0, 1.0])
    assert miss is None
    stats = cache.stats()
    assert stats["misses"] == 1
    assert stats["hit_rate_percent"] == 0.0


def test_cache_never_crosses_document_sets():
    cache = _filled_cache()
    # Same words, same meaning, different document set: must miss.
    assert cache.lookup("When will I get my refund?", OTHER_KEY,
                        question_embedding=[1.0, 0.0]) is None


def test_cache_exact_fallback_without_embeddings():
    cache = SemanticCache(threshold=0.92)
    cache.store("What is the fee?", KEY, "The fee is 301 rupees [1].", [])
    hit = cache.lookup("  what IS the fee!! ", KEY)  # no embedding
    assert hit is not None and hit["similarity"] == 1.0
    assert normalize_question("What IS the fee?!") == "what is the fee"


def test_cache_invalidation_and_stats():
    cache = _filled_cache()
    cache.lookup("When will I get my refund?", KEY,
                 question_embedding=[1.0, 0.0])
    removed = cache.invalidate()
    assert removed == 1
    assert cache.lookup("When will I get my refund?", KEY,
                        question_embedding=[1.0, 0.0]) is None
    stats = cache.stats()
    assert stats["entries"] == 0
    assert stats["hits"] == 1 and stats["misses"] == 1
    assert stats["hit_rate_percent"] == 50.0


def test_judge_parsing_and_clamping():
    parsed = parse_judge_response(
        'Here is my grade: {"groundedness": 9, "correctness": 12, '
        '"reason": "Supported and right."}'
    )
    assert parsed["groundedness"] == 9.0
    assert parsed["correctness"] == 10.0  # clamped to the 1-10 scale
    assert parsed["overall"] == 9.5
    assert parse_judge_response("no json here") is None
    assert parse_judge_response('{"groundedness": "x"}') is None


def _report():
    return {"results": [
        {"question": "Q1", "answerable": True, "answer": "A1",
         "answer_status": "run", "refused": False,
         "expected_keywords": ["a"]},
        {"question": "Q2", "answerable": True, "answer": None,
         "answer_status": "error: Gemini API returned HTTP 503",
         "refused": False, "expected_keywords": ["b"]},
        {"question": "Q3", "answerable": False,
         "answer": "This information is not in the document.",
         "answer_status": "refused_low_score", "refused": True,
         "expected_keywords": []},
    ]}


def test_judge_run_excludes_errored_and_refused():
    def fake_judge(question, answer, keywords):
        return {"status": "run", "groundedness": 8.0,
                "correctness": 6.0, "overall": 7.0, "reason": "ok"}

    summary = run_judge_on_report(_report(), judge_fn=fake_judge)
    assert summary["status"] == "run"
    assert summary["judged"] == 1          # only Q1 was eligible
    assert summary["excluded"] == 2        # errored + unanswerable
    assert summary["avg_overall"] == 7.0


def test_judge_run_honest_without_api_key():
    def no_key(question, answer, keywords):
        raise LlmNotConfigured("GEMINI_API_KEY is not set")

    summary = run_judge_on_report(_report(), judge_fn=no_key)
    assert summary["status"] == "not_run_no_api_key"
    assert summary["judged"] == 0
    assert summary["avg_overall"] is None  # never a fake number


def test_position_bias_swap_detects_flip():
    # Biased mock judge: always picks whichever answer is shown first.
    calls = []

    def biased(prompt):
        calls.append(prompt)
        return '{"winner": "A"}'

    result = check_position_bias("Q?", "good answer", "bad answer",
                                 call_fn=biased)
    assert len(calls) == 2  # both orders were tried
    assert result["winner_first_order"] == "A"
    assert result["winner_swapped_order_mapped"] == "B"
    assert result["consistent"] is False
    assert result["position_biased"] is True


def test_position_bias_consistent_judge():
    # Fair mock judge: picks the answer containing "good" either way.
    def fair(prompt):
        first_block = prompt.split("Answer A:")[1].split("Answer B:")[0]
        return '{"winner": "A"}' if "good" in first_block \
            else '{"winner": "B"}'

    result = check_position_bias("Q?", "good answer", "bad answer",
                                 call_fn=fair)
    assert result["consistent"] is True
    assert result["position_biased"] is False
    assert parse_winner('{"winner": "tie"}') == "tie"
    assert parse_winner("cannot decide") is None
