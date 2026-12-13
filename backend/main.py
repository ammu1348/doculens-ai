"""DocuLens AI backend: RAG from scratch + evals, served with FastAPI.

Endpoints
---------
GET    /health                 service status
POST   /upload                 upload a PDF (max 10 MB), returns doc summary
GET    /documents              list uploaded documents
DELETE /documents/{id}         delete a document and its chunks
POST   /ask                    {question, document_id?} -> answer + sources
POST   /evals/run              run the eval suite on the sample document
GET    /evals/results          last saved eval report (or null)
POST   /evals/judge            LLM-as-a-judge scores for the last report
GET    /cache/stats            semantic cache hits/misses/api calls saved
"""

import io
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf import PdfReader

import embeddings
import store
from cache import answer_cache, document_key
from evals.run_evals import RESULTS_PATH, load_results, run_evals
from judge import run_judge_on_report
from llm import LlmError, LlmNotConfigured, generate_answer
from rag import is_low_confidence

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

app = FastAPI(title="DocuLens AI", version="1.0.0")

# CORS: allow the deployed frontend plus local development.
# Set CORS_ORIGINS on Render to a comma-separated list to restrict it,
# e.g. CORS_ORIGINS=https://doculens-ai.vercel.app
_cors_env = os.environ.get("CORS_ORIGINS", "").strip()
_allowed_origins = (
    [origin.strip() for origin in _cors_env.split(",") if origin.strip()]
    if _cors_env
    else ["*"]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_id: str | None = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "doculens-ai-backend",
        "documents": len(store.list_documents()),
        "llm_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        # Same key powers Gemini embeddings for hybrid search; without
        # it retrieval honestly falls back to TF-IDF only.
        "hybrid_retrieval": bool(
            os.environ.get("GEMINI_API_KEY", "").strip()
        ),
        "cache": answer_cache.stats(),
    }


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large. Maximum size is 10 MB.")
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        reader = PdfReader(io.BytesIO(contents))
        pages = [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read this PDF. It may be corrupted or password-protected.",
        )

    if not any(text.strip() for _, text in pages):
        raise HTTPException(
            status_code=400,
            detail="No readable text found in this PDF. Scanned image PDFs are not supported yet.",
        )

    document = store.add_document(file.filename, pages)
    # The corpus changed: previously cached answers may be stale.
    answer_cache.invalidate()
    return {"status": "success", "document": document}


@app.get("/documents")
def documents() -> dict:
    return {"documents": store.list_documents()}


@app.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict:
    if not store.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    answer_cache.invalidate()
    return {"status": "deleted", "id": document_id}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please type a question.")

    # Phase 9 semantic cache: a paraphrase of an already-answered
    # question (same document set, embedding cosine >= threshold)
    # returns the saved answer with no retrieval and no LLM call.
    # Without embeddings it still matches the exact normalized
    # question. Upload/delete invalidates, so hits are never stale.
    if request.document_id:
        doc_key = document_key([request.document_id])
    else:
        doc_key = document_key(
            [d["id"] for d in store.list_documents()]
        )
    question_embedding, _cache_embedding_status = (
        embeddings.embed_query(question) if doc_key else (None, "no_documents")
    )
    cached = (
        answer_cache.lookup(question, doc_key, question_embedding)
        if doc_key else None
    )
    if cached is not None:
        return {
            "answer": cached["answer"],
            "sources": cached["sources"],
            "debug": {
                "retrieval": "cache_hit",
                "cached": True,
                "cache_similarity": cached["similarity"],
                "matched_question": cached["question"],
                "cache": answer_cache.stats(),
            },
        }

    sources, retrieval_debug = store.search_chunks_with_debug(
        question, document_id=request.document_id, top_k=4
    )

    # Overview questions ("summarize", "key points", "what is this about")
    # share almost no words with the document, so keyword search finds
    # nothing. For those, read the document from the start instead.
    overview_words = ("summar", "key point", "main point", "overview",
                      "what is this document about", "about this document")
    is_overview = any(w in question.lower() for w in overview_words)
    if is_overview:
        opening = store.first_chunks(document_id=request.document_id, limit=6)
        if opening:
            sources = opening

    # Refusal gate (measured by the eval suite, Phase 5): a normal
    # question whose best chunk scores below the threshold is treated
    # as "not in the document" and refused BEFORE calling the LLM, so
    # the model is never tempted to guess from irrelevant chunks.
    # Overview questions are exempt: they read from the start by design.
    # The threshold matches the score scale actually used: TF-IDF
    # cosine (0.12, tuned on evals) or hybrid score (0.30,
    # provisional until live embedding evals tune it — see rag.py).
    threshold = retrieval_debug["refusal_threshold"]
    top_score = sources[0].get("score") if sources else None
    if not is_overview and is_low_confidence(top_score, threshold):
        return {
            "answer": "This information is not in the document.",
            "sources": [],
            "debug": {
                "retrieval": "refused_low_score",
                "top_score": top_score,
                "refusal_threshold": threshold,
                "retrieval_mode": retrieval_debug["retrieval_mode"],
                "embedding_status": retrieval_debug["embedding_status"],
                "alpha": retrieval_debug["alpha"],
                "hint": "upload a PDF first, or try different words "
                "from the document",
            },
        }

    if not sources:
        return {
            "answer": "This information is not in the document.",
            "sources": [],
            "debug": {
                "retrieval": "no matching chunks found; upload a PDF first, "
                "or try different words from the document"
            },
        }

    try:
        answer = generate_answer(question, sources)
    except LlmNotConfigured as exc:
        # Retrieval still worked: return sources so the user can see them,
        # with a clear 503 explaining that AI answers are not configured.
        raise HTTPException(
            status_code=503,
            detail={
                "message": str(exc),
                "sources": sources,
                "debug": {"retrieval": "ok", "llm": "not_configured",
                          **retrieval_debug},
            },
        )
    except LlmError as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "message": str(exc),
                "sources": sources,
                "debug": {"retrieval": "ok", "llm": "error",
                          **retrieval_debug},
            },
        )

    if doc_key:
        answer_cache.store(question, doc_key, answer, sources,
                           question_embedding)
    return {
        "answer": answer,
        "sources": sources,
        "debug": {"retrieval": "ok", "chunks_retrieved": len(sources),
                  "cached": False, **retrieval_debug},
    }


@app.post("/evals/run")
def evals_run(compare: bool = True) -> dict:
    # compare=true (default) also measures TF-IDF-only vs hybrid
    # retrieval; hybrid numbers need a key, otherwise they are
    # honestly reported as not measured.
    return run_evals(compare_retrieval=compare)


@app.get("/evals/results")
def evals_results() -> dict:
    return {"report": load_results()}


@app.get("/cache/stats")
def cache_stats() -> dict:
    """Semantic cache: hits, misses, hit rate, LLM calls saved."""
    return answer_cache.stats()


@app.post("/evals/judge")
def evals_judge() -> dict:
    """LLM-as-a-judge over the last eval report's answers.

    Honest without a key: status not_run_no_api_key, scores null.
    Errored/refused answers are excluded, never scored as zero.
    """
    report = load_results()
    if not report:
        return {"status": "not_run_no_eval_report",
                "note": "Run the evals first (POST /evals/run)."}
    judged = run_judge_on_report(report)
    report["judge"] = judged
    try:
        import json

        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    except OSError:
        pass  # the response still carries the judge summary
    return judged
