"""Pure scoring helpers for the eval suite (easy to unit-test).

Metrics
-------
- Hit rate@k: for answerable questions, does at least one expected
  keyword appear in the top-k retrieved chunks?
- MRR (mean reciprocal rank): for answerable questions, 1/rank of the
  first retrieved chunk that contains an expected keyword, averaged.
  1.0 means the right chunk was always first; 0.5 means it was
  typically second. MRR rewards ranking the right chunk higher,
  which hit rate alone cannot see.
- Correct-refusal rate: for unanswerable questions, how often the
  system refuses (low retrieval score, or the LLM's grounded refusal)
  instead of guessing.
- Answer keyword score: fraction of expected keywords in the answer,
  only for answerable questions whose answer actually ran.
"""

# Phrases that count as the system refusing to answer. The grounded
# prompt in llm.py asks for the first one exactly.
REFUSAL_PHRASES = (
    "this information is not in the document",
    "not in the document",
    "not mentioned in the document",
    "does not contain",
    "no information about",
    "cannot answer",
    "can't answer",
)


def keyword_hits(text: str, expected_keywords: list[str]) -> list[str]:
    """Return the expected keywords that appear in `text` (case-insensitive)."""
    lowered = text.lower()
    return [kw for kw in expected_keywords if kw.lower() in lowered]


def retrieval_hit(retrieved_texts: list[str], expected_keywords: list[str]) -> bool:
    """True if at least one expected keyword appears in any retrieved chunk."""
    combined = "\n".join(retrieved_texts)
    return len(keyword_hits(combined, expected_keywords)) > 0


def first_relevant_rank(
    retrieved_texts: list[str], expected_keywords: list[str]
) -> int | None:
    """1-based rank of the first chunk containing an expected keyword."""
    for rank, text in enumerate(retrieved_texts, start=1):
        if keyword_hits(text, expected_keywords):
            return rank
    return None


def reciprocal_rank(
    retrieved_texts: list[str], expected_keywords: list[str]
) -> float:
    """1/rank of the first relevant chunk, or 0.0 if none retrieved."""
    rank = first_relevant_rank(retrieved_texts, expected_keywords)
    return 1.0 / rank if rank else 0.0


def is_refusal(answer: str | None) -> bool:
    """True if an answer text is a refusal rather than a guess."""
    if not answer:
        return False
    lowered = answer.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def answer_keyword_score(answer: str, expected_keywords: list[str]) -> float:
    """Fraction (0.0-1.0) of expected keywords present in the answer."""
    if not expected_keywords:
        return 0.0
    return len(keyword_hits(answer, expected_keywords)) / len(expected_keywords)


def aggregate(results: list[dict]) -> dict:
    """Summarise per-question results into the headline metrics.

    Each result dict has: answerable (bool, default True),
    retrieval_hit (bool), reciprocal_rank (float, answerable only),
    correct_refusal (bool, unanswerable only), answer_score (float,
    or None when the answer step was not run / errored / refused).
    Rates that cannot be measured are None, never a fake zero.
    """
    total = len(results)
    answerable = [r for r in results if r.get("answerable", True)]
    unanswerable = [r for r in results if not r.get("answerable", True)]

    hits = sum(1 for r in answerable if r["retrieval_hit"])
    rr_values = [
        r["reciprocal_rank"]
        for r in answerable
        if r.get("reciprocal_rank") is not None
    ]
    correct_refusals = sum(1 for r in unanswerable if r.get("correct_refusal"))
    scored = [r["answer_score"] for r in results if r.get("answer_score") is not None]
    errored = sum(
        1 for r in results
        if str(r.get("answer_status", "")).startswith("error")
    )

    def percent(part: int, whole: int) -> float | None:
        return round(100.0 * part / whole, 1) if whole else None

    # Per-category breakdown so paraphrased / multi-hop weakness is
    # visible instead of hidden inside one average.
    categories: dict[str, dict] = {}
    for r in results:
        cat = r.get("category", "direct")
        bucket = categories.setdefault(
            cat, {"total": 0, "passed": 0, "retrieval_hits": 0}
        )
        bucket["total"] += 1
        bucket["passed"] += 1 if r.get("passed") else 0
        bucket["retrieval_hits"] += 1 if r.get("retrieval_hit") else 0

    hit_rate = percent(hits, len(answerable))
    return {
        "total_questions": total,
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "retrieval_hits": hits,
        "retrieval_hit_rate_percent": hit_rate if hit_rate is not None else 0.0,
        "mrr": round(sum(rr_values) / len(rr_values), 4) if rr_values else None,
        "correct_refusals": correct_refusals,
        "correct_refusal_rate_percent": percent(
            correct_refusals, len(unanswerable)
        ),
        "answers_run": len(scored),
        "answers_errored": errored,
        "answer_score_percent": (
            round(100.0 * sum(scored) / len(scored), 1) if scored else None
        ),
        "by_category": categories,
    }
