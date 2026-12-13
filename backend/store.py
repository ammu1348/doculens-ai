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

from rag import TfidfIndex, chunk_pages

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
    document = {
        "id": doc_id,
        "filename": filename,
        "pages": len(pages),
        "chunks": len(chunks),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        data = _load()
        data["documents"].append(document)
        for chunk in chunks:
            data["chunks"].append(
                {
                    "id": uuid.uuid4().hex[:12],
                    "document_id": doc_id,
                    "filename": filename,
                    "page": chunk["page"],
                    "text": chunk["text"],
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


def search_chunks(
    question: str, document_id: str | None = None, top_k: int = 4
) -> list[dict]:
    """Retrieve the most relevant chunks for a question.

    Returns dicts with chunk_text, page, score and filename, best first.
    """
    with _lock:
        data = _load()
    chunks = data["chunks"]
    if not chunks:
        return []

    if document_id:
        # Search inside one document only: build a small index for it so
        # IDF reflects that document. Still fully hand-written TF-IDF.
        doc_chunks = [c for c in chunks if c["document_id"] == document_id]
        if not doc_chunks:
            return []
        index = TfidfIndex()
        index.fit([c["text"] for c in doc_chunks])
        hits = index.search(question, top_k=top_k)
        pool = doc_chunks
    else:
        index = TfidfIndex.from_dict(data["index"])
        hits = index.search(question, top_k=top_k)
        pool = chunks

    return [
        {
            "chunk_text": pool[idx]["text"],
            "page": pool[idx]["page"],
            "score": round(score, 4),
            "retrieval": "match",
            "filename": pool[idx]["filename"],
            "document_id": pool[idx]["document_id"],
        }
        for idx, score in hits
    ]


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
