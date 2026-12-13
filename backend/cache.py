"""Semantic cache for DocuLens answers (Phase 9).

Reel idea 1: "When will I get my refund?" and "When will I get my
money back?" are the same question, so why pay for an LLM call twice?

How it works
------------
Every successful /ask answer is stored with the question's embedding
vector and the set of documents it was answered from. A new question
is embedded too; if its cosine similarity to a cached question (same
document set) is >= CACHE_THRESHOLD (default 0.92), the saved answer
and sources are returned instantly with debug.cached=true and NO LLM
call. Each hit is one API call saved, and /cache/stats reports
hits / misses / hit rate / api_calls_saved honestly.

Safety rules
------------
- The document set is part of the key: an answer about document A is
  never served for document B, or for a different "all documents" set.
- Uploading or deleting any document invalidates the whole cache,
  because the corpus the answers came from has changed.
- Without embeddings (no key / API error) the cache still works by
  exact normalized-question match (case/punctuation/spacing ignored).
- In-memory only: on Render's free tier a restart clears it. That is
  fine for a cache — it is a speed/cost layer, not storage.
"""

import os
import re
import threading
from datetime import datetime, timezone

import embeddings


def get_threshold() -> float:
    """CACHE_THRESHOLD env var, clamped to [0, 1]; invalid -> 0.92.

    0.92 is deliberately strict: a wrong cached answer is much worse
    than a slow correct one. Tune it only with measured paraphrase
    pairs, never by guessing.
    """
    try:
        value = float(os.environ.get("CACHE_THRESHOLD", "0.92"))
    except ValueError:
        return 0.92
    return min(1.0, max(0.0, value))


def normalize_question(question: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace."""
    lowered = re.sub(r"[^\w\s]", " ", question.lower())
    return re.sub(r"\s+", " ", lowered).strip()


def document_key(document_ids) -> tuple:
    """Stable key for a document set (order does not matter)."""
    return tuple(sorted(document_ids or []))


class SemanticCache:
    """Thread-safe in-memory semantic cache (see module docstring)."""

    def __init__(self, threshold: float | None = None):
        self._threshold = threshold  # None -> read env each lookup
        self._entries: list[dict] = []
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    @property
    def threshold(self) -> float:
        return self._threshold if self._threshold is not None else get_threshold()

    def lookup(self, question: str, doc_key: tuple,
               question_embedding: list[float] | None = None) -> dict | None:
        """Return a copy of the matching entry, or None (a miss).

        Semantic match needs embeddings on both sides; otherwise the
        exact normalized-question fallback applies.
        """
        normalized = normalize_question(question)
        best = None
        best_similarity = None
        with self._lock:
            for entry in self._entries:
                if entry["document_key"] != doc_key:
                    continue
                if question_embedding and entry.get("embedding"):
                    similarity = embeddings.cosine(
                        question_embedding, entry["embedding"]
                    )
                    if similarity >= self.threshold and (
                        best_similarity is None or similarity > best_similarity
                    ):
                        best, best_similarity = entry, similarity
                elif entry["normalized_question"] == normalized:
                    # Exact fallback (also covers embedding-less entries
                    # when the new question does have an embedding).
                    best, best_similarity = entry, 1.0
                    break
            if best is None:
                self._misses += 1
                return None
            self._hits += 1
            result = dict(best)
            result["similarity"] = round(best_similarity, 4)
            return result

    def store(self, question: str, doc_key: tuple, answer: str,
              sources: list[dict],
              question_embedding: list[float] | None = None) -> None:
        """Save an answer; re-asking the same question replaces it."""
        normalized = normalize_question(question)
        entry = {
            "question": question,
            "normalized_question": normalized,
            "document_key": doc_key,
            "answer": answer,
            "sources": sources,
            "embedding": question_embedding,
            "stored_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._entries = [
                e for e in self._entries
                if not (e["document_key"] == doc_key
                        and e["normalized_question"] == normalized)
            ]
            self._entries.append(entry)

    def invalidate(self, document_id: str | None = None) -> int:
        """Drop cached answers after the corpus changes.

        With no argument (upload/delete in the live app) everything is
        dropped: "all documents" answers may have used any document.
        With a document_id, only entries whose set contains it drop.
        Returns how many entries were removed.
        """
        with self._lock:
            before = len(self._entries)
            if document_id is None:
                self._entries = []
            else:
                self._entries = [
                    e for e in self._entries
                    if document_id not in e["document_key"]
                ]
            return before - len(self._entries)

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_percent": round(100.0 * self._hits / total, 1)
                if total else None,
                # Every hit skipped exactly one LLM answer call.
                "api_calls_saved": self._hits,
                "entries": len(self._entries),
                "threshold": self.threshold,
            }

    def clear(self) -> None:
        """Reset entries and counters (tests / maintenance)."""
        with self._lock:
            self._entries = []
            self._hits = 0
            self._misses = 0


# The one cache the live app uses.
answer_cache = SemanticCache()
