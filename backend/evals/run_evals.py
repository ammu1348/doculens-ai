"""Run the DocuLens eval suite against the built-in sample document.

Usage (from the backend/ folder):
    python -m evals.run_evals

What it measures
----------------
1. Retrieval hit rate: for each question, does at least one expected
   keyword appear in the top-3 chunks our hand-written TF-IDF search
   retrieves? This runs fully offline and needs no API key.
2. Answer keyword score: if GEMINI_API_KEY is set, an answer is
   generated for each question and scored by how many expected
   keywords it contains. Without a key this step is marked not_run
   and skipped gracefully; no fake numbers are produced.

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
from evals.scoring import aggregate, answer_keyword_score, retrieval_hit
from llm import LlmError, LlmNotConfigured, generate_answer
from rag import TfidfIndex, chunk_pages

RESULTS_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_results.json"
TOP_K = 3


def run_evals(generate_answers: bool = True) -> dict:
    chunks = chunk_pages(SAMPLE_PAGES)
    index = TfidfIndex()
    index.fit([c["text"] for c in chunks])

    results = []
    for item in EVAL_QUESTIONS:
        question = item["question"]
        expected = item["expected_keywords"]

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
        hit = retrieval_hit([s["chunk_text"] for s in sources], expected)

        answer = None
        score_value = None
        answer_status = "not_run"
        if generate_answers:
            try:
                answer = generate_answer(question, sources)
                score_value = round(answer_keyword_score(answer, expected), 4)
                answer_status = "run"
            except LlmNotConfigured:
                answer_status = "not_run_no_api_key"
            except LlmError as exc:
                answer_status = f"error: {exc}"

        results.append(
            {
                "question": question,
                "expected_keywords": expected,
                "retrieval_hit": hit,
                "retrieved_pages": [s["page"] for s in sources],
                "top_score": sources[0]["score"] if sources else 0.0,
                "answer": answer,
                "answer_score": score_value,
                "answer_status": answer_status,
                # An errored answer (e.g. Gemini busy) must not show as
                # a pass just because retrieval found the right chunk.
                "passed": (
                    hit
                    and not answer_status.startswith("error")
                    and (score_value is None or score_value >= 0.5)
                ),
            }
        )

    summary = aggregate(results)
    report = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "sample_document": SAMPLE_DOCUMENT_TITLE,
        "sample_chunks": len(chunks),
        "top_k": TOP_K,
        "summary": summary,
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
    report = run_evals()
    summary = report["summary"]
    print(f"Sample document: {report['sample_document']} ({report['sample_chunks']} chunks)")
    print(
        f"Retrieval hit rate: {summary['retrieval_hits']}/"
        f"{summary['total_questions']} = {summary['retrieval_hit_rate_percent']}%"
    )
    if summary["answer_score_percent"] is None:
        print("Answer score: not run (GEMINI_API_KEY not set)")
    else:
        print(f"Answer keyword score: {summary['answer_score_percent']}%")
    for r in report["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['question']}")
    print(f"\nSaved to {RESULTS_PATH}")
