"""Run the DocuLens eval suite against the built-in sample document.

Usage (from the backend/ folder):
    python -m evals.run_evals

The set has 45 questions: direct, paraphrased, multi-hop and
unanswerable (answer deliberately not in the document).

What it measures
----------------
1. Retrieval hit rate@3 (answerable only): does at least one expected
   keyword appear in the top-3 chunks our hand-written TF-IDF search
   retrieves? Runs fully offline, no API key needed.
2. MRR (answerable only): mean 1/rank of the first relevant chunk.
   Rewards ranking the right chunk first, not just in the top 3.
3. Correct-refusal rate (unanswerable only): the system must refuse
   instead of guessing. Refusal happens two ways, exactly as in the
   live /ask path: top retrieval score below
   RETRIEVAL_REFUSAL_THRESHOLD (refuse before calling the LLM), or the
   LLM's grounded "not in the document" refusal for near-miss
   questions that share words with the document.
4. Answer keyword score (answerable only): if GEMINI_API_KEY is set,
   answers are generated and scored by expected keywords. Without a
   key this is marked not_run; no fake numbers are produced. Errored
   answers never count as passes.

Results are saved to backend/data/eval_results.json and also returned
by the POST /evals/run API endpoint.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running both as `python -m evals.run_evals` (from backend/)
# and imported from main.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.sample_data import EVAL_QUESTIONS, SAMPLE_DOCUMENT_TITLE, SAMPLE_PAGES
from evals.scoring import (
    aggregate,
    answer_keyword_score,
    first_relevant_rank,
    is_refusal,
    reciprocal_rank,
    retrieval_hit,
)
import embeddings
from llm import LlmError, LlmNotConfigured, generate_answer
from rag import (
    HYBRID_REFUSAL_THRESHOLD,
    RETRIEVAL_REFUSAL_THRESHOLD,
    TfidfIndex,
    chunk_pages,
    is_low_confidence,
)

RESULTS_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_results.json"
TOP_K = 3
NOT_FOUND_ANSWER = "This information is not in the document."



def _retrieval_metrics(ranked_texts_per_q, top_scores, threshold):
    """Hit rate@3, MRR, threshold-only correct refusal for one ranker."""
    hits = rr_sum = answerable = 0
    refusals = unanswerable = 0
    for item, texts, top in zip(
        EVAL_QUESTIONS, ranked_texts_per_q, top_scores
    ):
        if item.get("answerable", True):
            answerable += 1
            hits += 1 if retrieval_hit(texts, item["expected_keywords"]) else 0
            rr_sum += reciprocal_rank(texts, item["expected_keywords"])
        else:
            unanswerable += 1
            refusals += 1 if is_low_confidence(top, threshold) else 0
    return {
        "hit_rate_at_3_percent": round(100.0 * hits / answerable, 1)
        if answerable else None,
        "hits": hits,
        "mrr": round(rr_sum / answerable, 4) if answerable else None,
        "correct_refusal_threshold_only_percent": round(
            100.0 * refusals / unanswerable, 1
        ) if unanswerable else None,
        "correct_refusals": refusals,
        "refusal_threshold": threshold,
    }


def _compare_retrieval(chunks, index, allow_api: bool = True) -> dict:
    """TF-IDF-only vs hybrid retrieval on the same 45 questions.

    Retrieval only (no answer generation). Hybrid needs the Gemini
    embedding API: without a key, or on API error, hybrid metrics are
    None with an honest status — never copied from TF-IDF numbers.
    """
    questions = [item["question"] for item in EVAL_QUESTIONS]
    tfidf_all = [index.all_scores(q) for q in questions]

    def ranked(scores_per_q):
        texts, tops = [], []
        for scores in scores_per_q:
            order = sorted(
                range(len(chunks)), key=lambda i: scores[i], reverse=True
            )
            texts.append([chunks[i]["text"] for i in order[:TOP_K]])
            tops.append(scores[order[0]] if order else None)
        return texts, tops

    tfidf_texts, tfidf_tops = ranked(tfidf_all)
    comparison = {
        "alpha": embeddings.get_alpha(),
        "tfidf_only": _retrieval_metrics(
            tfidf_texts, tfidf_tops, RETRIEVAL_REFUSAL_THRESHOLD
        ),
        "hybrid": {"status": "not_run"},
        "note": (
            "Hybrid numbers are measured only when the Gemini "
            "embedding API actually runs (GEMINI_API_KEY set). "
            "Correct refusal here is threshold-only; the live app "
            "also has the LLM grounded refusal for near misses."
        ),
    }

    if not allow_api:
        # Offline mode (generate_answers=False): no network at all.
        comparison["hybrid"] = {
            "status": "not_run_offline",
            "hit_rate_at_3_percent": None,
            "mrr": None,
            "correct_refusal_threshold_only_percent": None,
        }
        return comparison
    chunk_vectors, status = embeddings.embed_texts(
        [c["text"] for c in chunks]
    )
    if chunk_vectors is None:
        comparison["hybrid"] = {
            "status": status,
            "hit_rate_at_3_percent": None,
            "mrr": None,
            "correct_refusal_threshold_only_percent": None,
        }
        return comparison
    question_vectors, status = embeddings.embed_texts(
        questions, task_type="RETRIEVAL_QUERY"
    )
    if question_vectors is None:
        comparison["hybrid"] = {
            "status": status,
            "hit_rate_at_3_percent": None,
            "mrr": None,
            "correct_refusal_threshold_only_percent": None,
        }
        return comparison

    alpha = comparison["alpha"]
    hybrid_all = []
    for q_vec, tfidf_scores in zip(question_vectors, tfidf_all):
        emb_scores = [
            embeddings.cosine(q_vec, c_vec) for c_vec in chunk_vectors
        ]
        hybrid_all.append(
            embeddings.combine_scores(tfidf_scores, emb_scores, alpha)
        )
    hybrid_texts, hybrid_tops = ranked(hybrid_all)
    comparison["hybrid"] = {
        "status": "ok",
        **_retrieval_metrics(
            hybrid_texts, hybrid_tops, HYBRID_REFUSAL_THRESHOLD
        ),
    }
    return comparison


def run_evals(generate_answers: bool = True,
              compare_retrieval: bool = True) -> dict:
    chunks = chunk_pages(SAMPLE_PAGES)
    index = TfidfIndex()
    index.fit([c["text"] for c in chunks])

    results = []
    for item in EVAL_QUESTIONS:
        question = item["question"]
        expected = item["expected_keywords"]
        answerable = item.get("answerable", True)
        category = item.get("category", "direct")

        hits = index.search(question, top_k=TOP_K)
        sources = [
            {
                "chunk_text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": round(score, 4),
                "filename": SAMPLE_DOCUMENT_TITLE,
            }
            for idx, score in hits
        ]
        texts = [s["chunk_text"] for s in sources]
        top_score = sources[0]["score"] if sources else 0.0
        # Same gate as the live /ask path: weak retrieval -> refuse
        # before the LLM ever sees the question.
        refused_by_threshold = is_low_confidence(top_score if sources else None)

        hit = retrieval_hit(texts, expected) if answerable else False
        rank = first_relevant_rank(texts, expected) if answerable else None
        rr = round(reciprocal_rank(texts, expected), 4) if answerable else None

        answer = None
        score_value = None
        answer_status = "not_run"
        refused = refused_by_threshold
        if refused_by_threshold:
            # The live app answers with the refusal text and does not
            # call the LLM, online or offline.
            answer = NOT_FOUND_ANSWER
            answer_status = "refused_low_score"
        elif generate_answers:
            try:
                answer = generate_answer(question, sources)
                answer_status = "run"
                if is_refusal(answer):
                    refused = True
                elif answerable:
                    score_value = round(
                        answer_keyword_score(answer, expected), 4
                    )
            except LlmNotConfigured:
                answer_status = "not_run_no_api_key"
            except LlmError as exc:
                answer_status = f"error: {exc}"

        correct_refusal = (refused if not answerable else None)
        if answerable:
            # An errored or wrongly-refused answer must not show as a
            # pass just because retrieval found the right chunk.
            passed = (
                hit
                and not refused
                and not answer_status.startswith("error")
                and (score_value is None or score_value >= 0.5)
            )
        else:
            # Pass = correctly refused. Offline, a near-miss question
            # above the threshold cannot pass yet: only the LLM's
            # grounded refusal can catch it, and that needs a key.
            passed = bool(correct_refusal) and not answer_status.startswith(
                "error"
            )

        results.append(
            {
                "question": question,
                "category": category,
                "answerable": answerable,
                "expected_keywords": expected,
                "retrieval_hit": hit,
                "rank": rank,
                "reciprocal_rank": rr,
                "retrieved_pages": [s["page"] for s in sources],
                "top_score": top_score,
                "refused": refused,
                "correct_refusal": correct_refusal,
                "answer": answer,
                "answer_score": score_value,
                "answer_status": answer_status,
                "passed": passed,
            }
        )

    summary = aggregate(results)
    comparison = (
        _compare_retrieval(chunks, index, allow_api=generate_answers)
        if compare_retrieval else None
    )
    report = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "sample_document": SAMPLE_DOCUMENT_TITLE,
        "sample_chunks": len(chunks),
        "top_k": TOP_K,
        "refusal_threshold": RETRIEVAL_REFUSAL_THRESHOLD,
        "summary": summary,
        "retrieval_comparison": comparison,
        "results": results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


def load_results() -> dict | None:
    if RESULTS_PATH.exists():
        try:
            with open(RESULTS_PATH, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            return None
    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run DocuLens evals")
    parser.add_argument(
        "--no-compare", action="store_true",
        help="skip the TF-IDF-only vs hybrid retrieval comparison",
    )
    args = parser.parse_args()
    report = run_evals(compare_retrieval=not args.no_compare)
    summary = report["summary"]
    print(f"Sample document: {report['sample_document']} ({report['sample_chunks']} chunks)")
    print(
        f"Questions: {summary['total_questions']} "
        f"({summary['answerable_questions']} answerable, "
        f"{summary['unanswerable_questions']} unanswerable)"
    )
    print(
        f"Retrieval hit rate@{report['top_k']}: {summary['retrieval_hits']}/"
        f"{summary['answerable_questions']} = "
        f"{summary['retrieval_hit_rate_percent']}%"
    )
    print(f"MRR: {summary['mrr']}")
    print(
        f"Correct refusal: {summary['correct_refusals']}/"
        f"{summary['unanswerable_questions']} = "
        f"{summary['correct_refusal_rate_percent']}% "
        f"(threshold {report['refusal_threshold']})"
    )
    if summary["answer_score_percent"] is None:
        print(
            "Answer score: not run (GEMINI_API_KEY not set, "
            f"{summary['answers_errored']} errored)"
        )
    else:
        print(
            f"Answer keyword score: {summary['answer_score_percent']}% "
            f"({summary['answers_run']} answers run, "
            f"{summary['answers_errored']} errored)"
        )
    comparison = report.get("retrieval_comparison")
    if comparison:
        tfidf = comparison["tfidf_only"]
        hybrid = comparison["hybrid"]
        print(
            f"Retrieval comparison (alpha={comparison['alpha']}): "
            f"TF-IDF hit@3 {tfidf['hit_rate_at_3_percent']}% "
            f"MRR {tfidf['mrr']}"
        )
        if hybrid.get("status") == "ok":
            print(
                f"  Hybrid hit@3 {hybrid['hit_rate_at_3_percent']}% "
                f"MRR {hybrid['mrr']} correct-refusal(threshold) "
                f"{hybrid['correct_refusal_threshold_only_percent']}%"
            )
        else:
            print(
                f"  Hybrid: not measured ({hybrid.get('status')}) — "
                "set GEMINI_API_KEY to measure live embedding numbers"
            )
    for r in report["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] ({r['category']}) {r['question']}")
    print(f"\nSaved to {RESULTS_PATH}")
