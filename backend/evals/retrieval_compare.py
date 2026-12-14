"""Retrieval comparison harness (Improvement Steps 1-3).

Compares rankers on the hard corpus: TF-IDF, hand-written BM25,
embeddings only, and hybrid (TF-IDF + embeddings) at alpha
0.25 / 0.5 / 0.75. Reports hit@1, hit@3 and MRR separately for the
DEV and TEST splits.

Honesty rules, enforced by construction:
- Alpha and refusal thresholds are tuned on DEV only. TEST metrics
  are computed with the dev-chosen values and reported separately.
- Embedding-based rankers run only when the Gemini embedding API
  actually returns vectors. Otherwise their metrics are None with an
  honest status (not_configured / not_run_offline / error) — never
  copied from TF-IDF or BM25 numbers.
- Refusal analysis lists every failure: false answers (unanswerable
  question not refused) and false refusals (answerable question
  refused), with the top score that caused it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import embeddings
from bm25 import Bm25Index
from evals.hard_data import HARD_PAGES, split_questions
from rag import RETRIEVAL_REFUSAL_THRESHOLD, TfidfIndex, chunk_pages

HYBRID_ALPHAS = (0.25, 0.5, 0.75)


def _ranked_texts(chunks, scores, top_k=3):
    order = sorted(range(len(chunks)), key=lambda i: scores[i],
                   reverse=True)
    return [chunks[i] for i in order[:top_k]], (
        scores[order[0]] if order else None
    )


def _relevant_rank(ranked_chunks, item):
    """Rank of first chunk that is the RIGHT chunk, not just any chunk
    containing the keyword. Distractor summary pages repeat the same
    numbers/names, so keyword-only relevance would call them hits.
    A chunk counts only if its page is an expected page AND it
    contains an expected keyword (when expected_pages is given)."""
    expected_pages = item.get("expected_pages")
    for rank, chunk in enumerate(ranked_chunks, start=1):
        if expected_pages and chunk["page"] not in expected_pages:
            continue
        lowered = chunk["text"].lower()
        if any(kw.lower() in lowered
               for kw in item["expected_keywords"]):
            return rank
    return None


def ranker_metrics(chunks, questions, scores_per_q):
    """hit@1, hit@3, MRR over answerable questions of one split."""
    answerable = [(q, s) for q, s in zip(questions, scores_per_q)
                  if q.get("answerable", True)]
    if not answerable:
        return {"hit_at_1_percent": None, "hit_at_3_percent": None,
                "mrr": None, "answerable_questions": 0}
    hit1 = hit3 = 0
    rr_sum = 0.0
    for item, scores in answerable:
        ranked, _top = _ranked_texts(chunks, scores)
        rank = _relevant_rank(ranked, item)
        if rank == 1:
            hit1 += 1
        if rank is not None:
            hit3 += 1
            rr_sum += 1.0 / rank
    n = len(answerable)
    return {
        "hit_at_1_percent": round(100.0 * hit1 / n, 1),
        "hit_at_3_percent": round(100.0 * hit3 / n, 1),
        "mrr": round(rr_sum / n, 4),
        "answerable_questions": n,
    }


def tune_threshold(dev_questions, dev_top_scores):
    """Pick a refusal threshold on DEV only, with zero false refusals.

    A false refusal is unrecoverable: the LLM is never called, so a
    good question gets no answer. A false answer (unanswerable
    question passing the threshold) still faces the grounded LLM
    refusal layer. So the threshold is the HIGHEST value that refuses
    no answerable dev question: just below the weakest answerable
    dev top score. Returns (threshold, dev_correct_refusal_percent).
    """
    answerable_tops = [top for q, top in zip(dev_questions, dev_top_scores)
                       if q.get("answerable", True) and top is not None]
    unanswerable_tops = [top for q, top in zip(dev_questions, dev_top_scores)
                         if not q.get("answerable", True) and top is not None]
    if not answerable_tops:
        return RETRIEVAL_REFUSAL_THRESHOLD, None
    threshold = min(answerable_tops) - 1e-9
    if unanswerable_tops:
        correct = sum(1 for top in unanswerable_tops if top < threshold)
        percent = round(100.0 * correct / len(unanswerable_tops), 1)
    else:
        percent = None
    return round(threshold, 4), percent


def refusal_analysis(questions, top_scores, threshold):
    """False answers + false refusals at one threshold, with reasons."""
    false_answers, false_refusals = [], []
    correct_refusals = kept_answers = 0
    for item, top in zip(questions, top_scores):
        refused = top is None or top < threshold
        entry = {
            "question": item["question"],
            "category": item.get("category"),
            "split": item.get("split"),
            "top_score": round(top, 4) if top is not None else None,
            "threshold": threshold,
        }
        if item.get("answerable", True):
            if refused:
                false_refusals.append({**entry, "failure": "false_refusal",
                                       "why": "answerable but top score "
                                              "below threshold"})
            else:
                kept_answers += 1
        else:
            if refused:
                correct_refusals += 1
            else:
                false_answers.append({**entry, "failure": "false_answer",
                                      "why": "unanswerable but top score "
                                             "above threshold (near-miss "
                                             "shares words/numbers)"})
    return {
        "threshold": threshold,
        "correct_refusals": correct_refusals,
        "kept_answers": kept_answers,
        "false_answers": false_answers,
        "false_refusals": false_refusals,
    }


def compare_retrievers(allow_api: bool = True) -> dict:
    """Full hard-corpus comparison. Offline-safe and honest."""
    chunks = chunk_pages(HARD_PAGES)
    questions = split_questions()
    dev = [q for q in questions if q["split"] == "dev"]
    test = [q for q in questions if q["split"] == "test"]
    texts = [c["text"] for c in chunks]

    tfidf = TfidfIndex()
    tfidf.fit(texts)
    bm25 = Bm25Index()
    bm25.fit(texts)

    def scores_for(index, subset):
        return [index.all_scores(q["question"]) for q in subset]

    rankers: dict[str, dict] = {}

    def add_ranker(name, dev_scores, test_scores, status="ok"):
        dev_tops = [_ranked_texts(chunks, s)[1] for s in dev_scores]
        test_tops = [_ranked_texts(chunks, s)[1] for s in test_scores]
        threshold, dev_ba = tune_threshold(dev, dev_tops)
        rankers[name] = {
            "status": status,
            "dev": ranker_metrics(chunks, dev, dev_scores),
            "test": ranker_metrics(chunks, test, test_scores),
            "tuned_on": "dev",
            "refusal_threshold_from_dev": threshold,
            "dev_correct_refusal_percent": dev_ba,
            "refusal_dev": refusal_analysis(dev, dev_tops, threshold),
            "refusal_test": refusal_analysis(test, test_tops, threshold),
        }

    add_ranker("tfidf", scores_for(tfidf, dev), scores_for(tfidf, test))
    add_ranker("bm25", scores_for(bm25, dev), scores_for(bm25, test))

    # Embedding-based rankers: only with a real API run.
    emb_status = "not_run_offline" if not allow_api else None
    chunk_vectors = question_vectors = None
    if allow_api:
        chunk_vectors, emb_status = embeddings.embed_texts(texts)
        if chunk_vectors is not None:
            all_q = [q["question"] for q in questions]
            question_vectors, emb_status = embeddings.embed_texts(
                all_q, task_type="RETRIEVAL_QUERY")
            if question_vectors is None:
                chunk_vectors = None
    if chunk_vectors is None or question_vectors is None:
        for name in ["embeddings_only"] + [
                f"hybrid_alpha_{a}" for a in HYBRID_ALPHAS]:
            rankers[name] = {
                "status": emb_status or "not_configured",
                "dev": None, "test": None,
                "note": "Not measured: embedding API did not run. "
                        "Set GEMINI_API_KEY to measure.",
            }
        chosen_alpha = None
    else:
        qvec = {q["question"]: v
                for q, v in zip(questions, question_vectors)}

        def emb_scores(subset):
            return [[embeddings.cosine(qvec[q["question"]], cv)
                     for cv in chunk_vectors] for q in subset]

        add_ranker("embeddings_only", emb_scores(dev), emb_scores(test))
        dev_tfidf = scores_for(tfidf, dev)
        test_tfidf = scores_for(tfidf, test)
        for alpha in HYBRID_ALPHAS:
            add_ranker(
                f"hybrid_alpha_{alpha}",
                [embeddings.combine_scores(t, e, alpha)
                 for t, e in zip(dev_tfidf, emb_scores(dev))],
                [embeddings.combine_scores(t, e, alpha)
                 for t, e in zip(test_tfidf, emb_scores(test))],
            )
        # Alpha chosen on DEV MRR (then hit@3), never on test.
        chosen_alpha = max(
            HYBRID_ALPHAS,
            key=lambda a: (
                rankers[f"hybrid_alpha_{a}"]["dev"]["mrr"] or 0.0,
                rankers[f"hybrid_alpha_{a}"]["dev"]["hit_at_3_percent"] or 0.0,
            ),
        )

    return {
        "corpus": "hard fictional reports (tables, repeated topics, "
                  "similar numbers/names)",
        "chunks": len(chunks),
        "questions": len(questions),
        "dev_questions": len(dev),
        "test_questions": len(test),
        "split_rule": "deterministic stratified: within each category, "
                      "alternate dev/test in listed order",
        "tuning_rule": "alpha and refusal thresholds tuned on dev only; "
                       "test reported separately",
        "chosen_hybrid_alpha_from_dev": chosen_alpha,
        "embedding_status": emb_status if chunk_vectors is None else "ok",
        "rankers": rankers,
    }

if __name__ == '__main__':
    import json
    print(json.dumps(compare_retrievers(), indent=2))
