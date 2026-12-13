"""Simple JSON-file storage for documents, chunks and TF-IDF vectors.

No external database in v1: everything lives in backend/data/store.json.
On Render's free tier the disk is ephemeral, so uploaded documents are
lost when the service restarts or redeploys. That is documented honestly
in the README; a persistent database is on the roadmap.
"""

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import embeddings
from rag import (
    HYBRID_REFUSAL_THRESHOLD,
    RETRIEVAL_REFUSAL_THRESHOLD,
    TfidfIndex,
    chunk_pages,
)

DATA_DIR = Path(__file__).parent / "data"
STORE_PATH = DATA_DIR / "store.json"

_lock = threading.Lock()


def _empty_store() -> dict:
    return {"documents": [], "chunks": [], "index": {"vocabulary": [], "idf": [], "vectors": []}}


def _load() -> dict:
    if STORE_PATH.exists():
        try:
            with open(STORE_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and "documents" in data:
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return _empty_store()


def _save(data: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = STORE_PATH.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp_path, STORE_PATH)


def _rebuild_index(data: dict) -> None:
    """Recompute TF-IDF over all chunks (IDF depends on the whole corpus)."""
    index = TfidfIndex()
    index.fit([chunk["text"] for chunk in data["chunks"]])
    data["index"] = index.to_dict()


def add_document(filename: str, pages: list[tuple[int, str]]) -> dict:
    """Chunk a document, store it, rebuild the index, return its summary."""
    chunks = chunk_pages(pages)
    doc_id = uuid.uuid4().hex[:12]
    # Phase 6: embed chunks at upload time for hybrid search. If the
    # embedding API is unavailable the document still uploads fine and
    # search falls back to TF-IDF; the status is reported honestly.
    vectors, embedding_status = embeddings.embed_texts(
        [chunk["text"] for chunk in chunks]
    )
    document = {
        "id": doc_id,
        "filename": filename,
        "pages": len(pages),
        "chunks": len(chunks),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "embeddings": embedding_status,
    }
    with _lock:
        data = _load()
        data["documents"].append(document)
        for i, chunk in enumerate(chunks):
            data["chunks"].append(
                {
                    "id": uuid.uuid4().hex[:12],
                    "document_id": doc_id,
                    "filename": filename,
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "embedding": vectors[i] if vectors else None,
                }
            )
        _rebuild_index(data)
        _save(data)
    return document


def list_documents() -> list[dict]:
    with _lock:
        return _load()["documents"]


def delete_document(document_id: str) -> bool:
    with _lock:
        data = _load()
        before = len(data["documents"])
        data["documents"] = [d for d in data["documents"] if d["id"] != document_id]
        if len(data["documents"]) == before:
            return False
        data["chunks"] = [c for c in data["chunks"] if c["document_id"] != document_id]
        _rebuild_index(data)
        _save(data)
    return True


def search_chunks_with_debug(
    question: str, document_id: str | None = None, top_k: int = 4
) -> tuple[list[dict], dict]:
    """Retrieve chunks by hybrid score; also return honest debug info.

    Hybrid = alpha*TF-IDF cosine + (1-alpha)*embedding cosine
    (alpha from HYBRID_ALPHA, default 0.5). When embeddings are
    unavailable (no key, API error, old chunks that cannot be
    backfilled) this is exactly the old TF-IDF-only search and
    debug["retrieval_mode"] says "tfidf_fallback" with the reason.
    """
    with _lock:
        data = _load()
    chunks = data["chunks"]
    debug: dict = {"retrieval_mode": "tfidf_fallback",
                   "embedding_status": "not_run",
                   "alpha": embeddings.get_alpha(),
                   "refusal_threshold": RETRIEVAL_REFUSAL_THRESHOLD}
    if not chunks:
        return [], debug

    if document_id:
        pool = [c for c in chunks if c["document_id"] == document_id]
        if not pool:
            return [], debug
        index = TfidfIndex()
        index.fit([c["text"] for c in pool])
    else:
        pool = chunks
        index = TfidfIndex.from_dict(data["index"])
    tfidf_scores = index.all_scores(question)
    if len(tfidf_scores) != len(pool):  # stale index safety
        index = TfidfIndex()
        index.fit([c["text"] for c in pool])
        tfidf_scores = index.all_scores(question)

    # Backfill embeddings for chunks uploaded before Phase 6.
    missing = [c for c in pool if not c.get("embedding")]
    if missing:
        vectors, status = embeddings.embed_texts(
            [c["text"] for c in missing]
        )
        debug["embedding_status"] = status
        if vectors:
            with _lock:
                fresh = _load()
                by_id = {c["id"]: c for c in fresh["chunks"]}
                for chunk, vector in zip(missing, vectors):
                    chunk["embedding"] = vector
                    if chunk["id"] in by_id:
                        by_id[chunk["id"]]["embedding"] = vector
                _save(fresh)

    embedding_scores = None
    if all(c.get("embedding") for c in pool):
        query_vector, status = embeddings.embed_query(question)
        debug["embedding_status"] = status
        if query_vector:
            embedding_scores = [
                embeddings.cosine(query_vector, c["embedding"])
                for c in pool
            ]

    alpha = debug["alpha"]
    final_scores = embeddings.combine_scores(
        tfidf_scores, embedding_scores, alpha
    )
    if embedding_scores is not None:
        debug["retrieval_mode"] = "hybrid"
        debug["refusal_threshold"] = HYBRID_REFUSAL_THRESHOLD

    order = sorted(
        range(len(pool)), key=lambda i: final_scores[i], reverse=True
    )
    results = []
    for idx in order[:top_k]:
        if final_scores[idx] <= 0:
            continue  # TF-IDF fallback keeps the old positive-only rule
        results.append(
            {
                "chunk_text": pool[idx]["text"],
                "page": pool[idx]["page"],
                "score": round(final_scores[idx], 4),
                "tfidf_score": round(tfidf_scores[idx], 4),
                "embedding_score": (
                    round(embedding_scores[idx], 4)
                    if embedding_scores is not None else None
                ),
                "retrieval": "match",
                "retrieval_mode": debug["retrieval_mode"],
                "filename": pool[idx]["filename"],
                "document_id": pool[idx]["document_id"],
            }
        )
    return results, debug


def search_chunks(
    question: str, document_id: str | None = None, top_k: int = 4
) -> list[dict]:
    """Retrieve the most relevant chunks for a question, best first."""
    results, _debug = search_chunks_with_debug(question, document_id, top_k)
    return results


def first_chunks(document_id: str | None = None, limit: int = 6) -> list[dict]:
    """Return the opening chunks of a document (for overview questions).

    Summary-style questions share no keywords with the text, so TF-IDF
    search cannot find anything. Reading from the start is the honest
    fallback: the AI summarizes what it is actually given, with sources.
    """
    with _lock:
        data = _load()
    chunks = data["chunks"]
    if document_id:
        chunks = [c for c in chunks if c["document_id"] == document_id]
    elif data["documents"]:
        latest = data["documents"][-1]["id"]
        chunks = [c for c in chunks if c["document_id"] == latest]
    return [
        {
            "chunk_text": c["text"],
            "page": c["page"],
            # No keyword match was measured: these chunks were read
            # from the start for an overview question. None is honest;
            # 0.0 looked like a failed match in the UI ("Match 0.00").
            "score": None,
            "retrieval": "overview",
            "filename": c["filename"],
            "document_id": c["document_id"],
        }
        for c in chunks[:limit]
    ]
