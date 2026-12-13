"""LLM-as-a-judge evaluation (Phase 9).

Keyword scoring only checks that expected words appear. A judge model
can grade what keywords cannot: is the answer actually supported by
the retrieved context (groundedness), and is it correct?

How it works
------------
For each eval answer that actually ran, Gemini is asked to score
groundedness and correctness from 1 to 10 and reply with strict JSON.
POST /evals/judge runs this over the last eval report and stores the
result in the report. Honesty rules, same as the rest of the evals:

- No API key  -> status "not_run_no_api_key", scores are null.
- Errored / refused / not-run answers are EXCLUDED, never scored 0
  or counted as passes.
- Unparseable judge replies are excluded and counted, not guessed.

Is the judge itself fair? Reel idea 2 asks exactly that. Research
shows LLM judges can be biased (favouring the first answer shown,
longer answers, or their own style). check_position_bias() measures
one slice of that: it compares answers A vs B, then B vs A, and
reports whether the winner stayed the same after swapping positions.
A judge that flips with position is measuring order, not quality.
"""

import json
import re
from datetime import datetime, timezone

from llm import LlmError, LlmNotConfigured, generate_text


def build_judge_prompt(question: str, answer: str,
                       expected_keywords: list[str],
                       context: str = "") -> str:
    return (
        "You are a strict evaluator grading a document-QA answer.\n"
        "Score two things from 1 (worst) to 10 (best):\n"
        "- groundedness: is every claim in the answer supported by the "
        "context? Penalise anything invented.\n"
        "- correctness: does the answer correctly answer the question? "
        "The expected keywords are a hint, not the full truth.\n"
        'Reply with ONLY this JSON, no other text: '
        '{"groundedness": <1-10>, "correctness": <1-10>, '
        '"reason": "<one short sentence>"}\n\n'
        f"Question: {question}\n"
        f"Expected keywords: {', '.join(expected_keywords) or '(none)'}\n"
        f"Context:\n{context or '(not provided)'}\n"
        f"Answer to grade:\n{answer}\n"
    )


def _clamp_score(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return min(10.0, max(1.0, number))


def parse_judge_response(text: str) -> dict | None:
    """Parse the judge's JSON reply; None if it cannot be trusted."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return None
    groundedness = _clamp_score(data.get("groundedness"))
    correctness = _clamp_score(data.get("correctness"))
    if groundedness is None or correctness is None:
        return None
    return {
        "groundedness": groundedness,
        "correctness": correctness,
        "overall": round((groundedness + correctness) / 2, 2),
        "reason": str(data.get("reason", ""))[:300],
    }


def judge_answer(question: str, answer: str,
                 expected_keywords: list[str],
                 context: str = "", call_fn=None) -> dict:
    """Grade one answer. Raises LlmNotConfigured / LlmError like llm.py;
    returns {"status": "unparseable"} if the reply is not valid JSON."""
    call = call_fn or generate_text
    text = call(build_judge_prompt(question, answer, expected_keywords,
                                   context))
    parsed = parse_judge_response(text)
    if parsed is None:
        return {"status": "unparseable"}
    return {"status": "run", **parsed}


def _eligible(result: dict) -> bool:
    """Only real, non-refused answers to answerable questions get judged."""
    return bool(
        result.get("answerable", True)
        and result.get("answer")
        and result.get("answer_status") == "run"
        and not result.get("refused")
    )


def run_judge_on_report(report: dict, judge_fn=None) -> dict:
    """Judge every eligible answer in an eval report.

    Returns a summary dict stored as report["judge"] by the endpoint.
    Errored answers are counted as excluded, never scored.
    """
    judge = judge_fn or judge_answer
    results = report.get("results", [])
    eligible = [r for r in results if _eligible(r)]
    excluded = len(results) - len(eligible)
    summary = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "status": "not_run",
        "judged": 0,
        "excluded": excluded,
        "unparseable": 0,
        "errored": 0,
        "avg_groundedness": None,
        "avg_correctness": None,
        "avg_overall": None,
        "per_question": [],
        "note": (
            "Judge scores only answers that actually ran; errored, "
            "refused and unanswerable questions are excluded, never "
            "scored as zero. The judge is itself an LLM and can be "
            "biased — see check_position_bias."
        ),
    }
    if not eligible:
        summary["status"] = "not_run_no_eligible_answers"
        return summary

    scores = []
    for item in eligible:
        try:
            verdict = judge(
                item["question"], item["answer"],
                item.get("expected_keywords", []),
            )
        except LlmNotConfigured:
            summary["status"] = "not_run_no_api_key"
            summary["judged"] = 0
            summary["per_question"] = []
            return summary
        except LlmError:
            summary["errored"] += 1
            continue
        if verdict.get("status") != "run":
            summary["unparseable"] += 1
            continue
        scores.append(verdict)
        summary["per_question"].append({
            "question": item["question"],
            "groundedness": verdict["groundedness"],
            "correctness": verdict["correctness"],
            "overall": verdict["overall"],
            "reason": verdict.get("reason", ""),
        })

    summary["judged"] = len(scores)
    if not scores:
        summary["status"] = "error" if summary["errored"] else "unparseable"
        return summary
    summary["status"] = "run"
    for key, field in (("avg_groundedness", "groundedness"),
                       ("avg_correctness", "correctness"),
                       ("avg_overall", "overall")):
        summary[key] = round(
            sum(s[field] for s in scores) / len(scores), 2
        )
    return summary


def build_compare_prompt(question: str, first: str, second: str,
                         context: str = "") -> str:
    return (
        "You are a strict evaluator comparing two answers to the same "
        "question. Pick the better answer based on correctness and "
        "groundedness in the context, not length or style.\n"
        'Reply with ONLY this JSON: {"winner": "A"} or {"winner": "B"} '
        'or {"winner": "tie"}\n\n'
        f"Question: {question}\n"
        f"Context:\n{context or '(not provided)'}\n"
        f"Answer A:\n{first}\n\nAnswer B:\n{second}\n"
    )


def parse_winner(text: str) -> str | None:
    """'A', 'B', 'tie', or None if the reply cannot be trusted."""
    if not text:
        return None
    match = re.search(r'"winner"\s*:\s*"(A|B|tie)"', text, re.IGNORECASE)
    if match:
        value = match.group(1).lower()
        return value if value == "tie" else value.upper()
    return None


def check_position_bias(question: str, answer_a: str, answer_b: str,
                        context: str = "", call_fn=None) -> dict:
    """Compare A vs B, then B vs A; did the winner survive the swap?

    consistent=True means the same original answer won in both orders
    (or both were ties). consistent=False means position decided the
    result — the judge is biased on this pair.
    """
    call = call_fn or generate_text
    first = parse_winner(call(build_compare_prompt(
        question, answer_a, answer_b, context)))
    swapped = parse_winner(call(build_compare_prompt(
        question, answer_b, answer_a, context)))
    # Map the swapped verdict back to original identities:
    # in round 2, "A" is the original B and "B" is the original A.
    swapped_mapped = {"A": "B", "B": "A", "tie": "tie"}.get(swapped)
    consistent = (
        first is not None and swapped_mapped is not None
        and first == swapped_mapped
    )
    return {
        "winner_first_order": first,
        "winner_swapped_order_mapped": swapped_mapped,
        "consistent": consistent,
        "position_biased": bool(
            first is not None and swapped_mapped is not None
            and not consistent
        ),
    }
