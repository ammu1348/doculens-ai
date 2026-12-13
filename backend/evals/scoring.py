"""Pure scoring helpers for the eval suite (easy to unit-test)."""


def keyword_hits(text: str, expected_keywords: list[str]) -> list[str]:
    """Return the expected keywords that appear in `text` (case-insensitive)."""
    lowered = text.lower()
    return [kw for kw in expected_keywords if kw.lower() in lowered]


def retrieval_hit(retrieved_texts: list[str], expected_keywords: list[str]) -> bool:
    """True if at least one expected keyword appears in any retrieved chunk."""
    combined = "\n".join(retrieved_texts)
    return len(keyword_hits(combined, expected_keywords)) > 0


def answer_keyword_score(answer: str, expected_keywords: list[str]) -> float:
    """Fraction (0.0-1.0) of expected keywords present in the answer."""
    if not expected_keywords:
        return 0.0
    return len(keyword_hits(answer, expected_keywords)) / len(expected_keywords)


def aggregate(results: list[dict]) -> dict:
    """Summarise per-question results into percentages.

    Each result dict has: retrieval_hit (bool) and answer_score
    (float, or None when the answer step was not run).
    """
    total = len(results)
    if total == 0:
        return {
            "total_questions": 0,
            "retrieval_hit_rate_percent": 0.0,
            "answer_score_percent": None,
            "answers_run": 0,
            "answers_errored": 0,
        }

    hits = sum(1 for r in results if r["retrieval_hit"])
    scored = [r["answer_score"] for r in results if r.get("answer_score") is not None]
    errored = sum(
        1 for r in results
        if str(r.get("answer_status", "")).startswith("error")
    )

    return {
        "total_questions": total,
        "retrieval_hits": hits,
        "retrieval_hit_rate_percent": round(100.0 * hits / total, 1),
        "answers_run": len(scored),
        "answers_errored": errored,
        "answer_score_percent": (
            round(100.0 * sum(scored) / len(scored), 1) if scored else None
        ),
    }
