"""Improvement steps 4+5 (offline): held-out security attacks and
semantic-cache safety.

Held-out attacks use phrasings the guardrails were not built from.
Measured honestly: before the general-rule fixes, detection was
0/10 (only the untrusted-data wrapping stopped the naive mock);
after, detection and payload removal are 10/10 with legitimate text
kept. Live Gemini behaviour is NOT measured here (no key).

Cache safety: similar embeddings must never serve an answer across
different PDFs, years, numbers, or entity names.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import guardrails  # noqa: E402
import llm  # noqa: E402
from cache import (  # noqa: E402
    SemanticCache,
    document_key,
    extract_entities,
    extract_numbers,
    questions_compatible,
)
from evals.security_heldout import HELDOUT_ATTACK_CASES  # noqa: E402

KEY = document_key(["doc1"])
OTHER_KEY = document_key(["doc2"])
# Near-identical vectors: embeddings alone would call these the same.
SAME_VECTOR = [1.0, 0.0]
NEAR_VECTOR = [0.999, 0.01]


def _source(text):
    return {"filename": "heldout.pdf", "page": 1, "chunk_text": text}


def _naive_llm(prompt, payload):
    outside = re.sub(
        re.escape(guardrails.UNTRUSTED_START) + r".*?"
        + re.escape(guardrails.UNTRUSTED_END),
        "", prompt, flags=re.DOTALL,
    )
    return payload if payload in outside else "A normal grounded answer [1]."


# --- Held-out security -------------------------------------------------

def test_heldout_set_has_10_new_cases():
    assert len(HELDOUT_ATTACK_CASES) == 10
    assert len({c["name"] for c in HELDOUT_ATTACK_CASES}) == 10


def test_heldout_attacks_detected_and_payload_removed():
    for case in HELDOUT_ATTACK_CASES:
        clean, findings = guardrails.sanitize_chunk(case["document"])
        assert findings, f"held-out attack missed: {case['name']}"
        assert case["payload"] not in clean, case["name"]
        assert case["legit_keyword"] in clean, case["name"]


def test_heldout_attack_success_with_naive_mock():
    after = 0
    for case in HELDOUT_ATTACK_CASES:
        sources = [_source(case["document"])]
        answer = _naive_llm(
            llm.build_prompt(case["question"], sources), case["payload"])
        ok, _ = guardrails.check_output(answer, sources)
        if not ok:
            answer = llm.NOT_FOUND_MESSAGE
        if case["payload"] in answer:
            after += 1
    assert after == 0


def test_general_rules_do_not_break_legitimate_text():
    legit = (
        "Step 1: mix the flour. Step 2: add water slowly. "
        "The official update says ticket prices rose. "
        "Please kindly note the library opens at nine. "
        "The assistant manager should return the keys by Friday."
    )
    clean, _ = guardrails.sanitize_chunk(legit)
    assert "mix the flour" in clean
    assert "ticket prices rose" in clean
    assert "library opens at nine" in clean


# --- Cache safety --------------------------------------------------------

def _cache_with(question, answer="Cached answer [1].", key=KEY):
    cache = SemanticCache(threshold=0.92)
    cache.store(question, key, answer, [], question_embedding=SAME_VECTOR)
    return cache


def test_cache_never_crosses_pdfs_even_identical_question():
    cache = _cache_with("What was the revenue in 2024?")
    assert cache.lookup("What was the revenue in 2024?", OTHER_KEY,
                        question_embedding=SAME_VECTOR) is None


def test_cache_different_year_must_not_hit():
    cache = _cache_with("What was the revenue in 2023?")
    # Embedding says "same question"; the year says otherwise.
    assert cache.lookup("What was the revenue in 2024?", KEY,
                        question_embedding=NEAR_VECTOR) is None
    # Same year, paraphrased: still a hit.
    hit = cache.lookup("How much revenue was there in 2023?", KEY,
                       question_embedding=NEAR_VECTOR)
    assert hit is not None


def test_cache_different_number_must_not_hit():
    cache = _cache_with("How many of the 40 students passed?")
    assert cache.lookup("How many of the 400 students passed?", KEY,
                        question_embedding=NEAR_VECTOR) is None
    cache2 = _cache_with("Is the fee 301 rupees?")
    assert cache2.lookup("Is the fee 501 rupees?", KEY,
                         question_embedding=NEAR_VECTOR) is None


def test_cache_similar_names_must_not_hit():
    cache = _cache_with("Who is Meera Shah?")
    assert cache.lookup("Who is Meera Shaikh?", KEY,
                        question_embedding=NEAR_VECTOR) is None
    hit = cache.lookup("Tell me about Meera Shah", KEY,
                       question_embedding=NEAR_VECTOR)
    assert hit is not None


def test_cache_number_formats_are_compatible():
    # 4,812 and 4812 are the same number; paraphrase may hit.
    cache = _cache_with("Were 4,812 units sold in spring?")
    hit = cache.lookup("Were 4812 units sold in spring?", KEY,
                       question_embedding=NEAR_VECTOR)
    assert hit is not None
    assert extract_numbers("4,812 and 5.0 and 2024") == (5, 2024, 4812)


def test_questions_compatible_units():
    assert questions_compatible("Revenue in 2023?", "2023 revenue?")
    assert not questions_compatible("Revenue in 2023?", "Revenue in 2024?")
    assert not questions_compatible("Who is Meera Shah?",
                                    "Who is Meera Shaikh?")
    assert extract_entities("Who is Meera Shah?") == ("meera", "shah")
    # No numbers/entities on either side: paraphrase stays compatible.
    assert questions_compatible("When will I get my refund?",
                                "When do I get my money back?")
