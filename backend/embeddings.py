"""Semantic embeddings via the Google Gemini API over plain HTTPS.

Phase 6: hybrid retrieval. TF-IDF matches shared *words*; embeddings
match *meaning*, so "car" can find a chunk about "automobiles" even
with no word in common. The final ranking mixes both:

    hybrid = alpha * tfidf_cosine + (1 - alpha) * embedding_cosine

alpha comes from HYBRID_ALPHA (default 0.5): 1.0 = TF-IDF only,
0.0 = embeddings only.

Everything degrades gracefully: no API key, a busy server, or a model
this key cannot use all return (None, status) and the caller falls
back to TF-IDF-only ranking, saying so honestly in its debug output.
The API key travels in a header, never in the URL, and is never logged.
"""

import math
import os

import requests

import llm  # noqa: F401  (importing llm loads backend/.env for local dev)

DEFAULT_EMBEDDING_MODEL = "text-embedding-004"
# Tried in order when the configured model returns HTTP 404.
FALLBACK_EMBEDDING_MODELS = ["gemini-embedding-001", "embedding-001"]
BATCH_SIZE = 50  # batchEmbedContents accepts up to 100 requests

_discovered_model: str | None = None


def get_alpha() -> float:
    """HYBRID_ALPHA env var, clamped to [0, 1]; invalid -> 0.5."""
    try:
        alpha = float(os.environ.get("HYBRID_ALPHA", "0.5"))
    except ValueError:
        return 0.5
    return min(1.0, max(0.0, alpha))


def _api_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _rank_embedding_model(name: str) -> tuple:
    """Lower is better: prefer the stable text-embedding model."""
    lowered = name.lower()
    return (
        0 if lowered == DEFAULT_EMBEDDING_MODEL else 1,
        1 if "preview" in lowered or "exp" in lowered else 0,
        lowered,
    )


def discover_embedding_model(api_key: str) -> str | None:
    """Ask Gemini which embedding models this key can use (embedContent)."""
    global _discovered_model
    if _discovered_model:
        return _discovered_model
    try:
        response = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key},
            timeout=30,
        )
        if response.status_code != 200:
            return None
        entries = response.json().get("models", [])
    except (requests.RequestException, ValueError, AttributeError):
        return None

    candidates = []
    for entry in entries:
        name = str(entry.get("name", "")).removeprefix("models/")
        methods = entry.get("supportedGenerationMethods", [])
        if name and "embedContent" in methods:
            candidates.append(name)
    if not candidates:
        return None
    _discovered_model = sorted(candidates, key=_rank_embedding_model)[0]
    return _discovered_model


def _batch_embed(model: str, texts: list[str], task_type: str, api_key: str):
    """One batchEmbedContents call. Returns the raw response."""
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
            }
            for text in texts
        ]
    }
    return requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:batchEmbedContents",
        json=payload,
        headers={"x-goog-api-key": api_key,
                 "Content-Type": "application/json"},
        timeout=60,
    )


def embed_texts(
    texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
) -> tuple[list[list[float]] | None, str]:
    """Embed texts; return (vectors, "ok") or (None, honest status).

    Status is "not_configured" without a key, or "error: ..." with the
    HTTP code / reason. It never contains the API key.
    """
    if not texts:
        return [], "ok"
    api_key = _api_key()
    if not api_key:
        return None, "not_configured"

    configured = os.environ.get(
        "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
    ).strip() or DEFAULT_EMBEDDING_MODEL
    models = [configured] + [
        m for m in FALLBACK_EMBEDDING_MODELS if m != configured
    ]
    if _discovered_model and _discovered_model not in models:
        models.insert(0, _discovered_model)

    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        response = None
        tried = []
        for model in models:
            tried.append(model)
            try:
                response = _batch_embed(model, batch, task_type, api_key)
            except requests.RequestException as exc:
                return None, f"error: could not reach Gemini ({exc.__class__.__name__})"
            if response.status_code not in (404, 429, 500, 502, 503, 504):
                break
        if response is not None and response.status_code == 404:
            discovered = discover_embedding_model(api_key)
            if discovered and discovered not in tried:
                try:
                    response = _batch_embed(
                        discovered, batch, task_type, api_key
                    )
                except requests.RequestException as exc:
                    return None, (
                        "error: could not reach Gemini "
                        f"({exc.__class__.__name__})"
                    )
                if response.status_code == 404:
                    globals()["_discovered_model"] = None  # stale
        if response is None or response.status_code != 200:
            code = response.status_code if response is not None else "?"
            return None, f"error: Gemini embedding API returned HTTP {code}"
        try:
            embeddings = response.json()["embeddings"]
            batch_vectors = [
                [float(v) for v in entry["values"]] for entry in embeddings
            ]
        except (ValueError, KeyError, TypeError):
            return None, "error: Gemini embedding API returned unexpected data"
        if len(batch_vectors) != len(batch) or any(
            not v for v in batch_vectors
        ):
            return None, "error: Gemini embedding API returned incomplete data"
        vectors.extend(batch_vectors)
    return vectors, "ok"


def embed_query(question: str) -> tuple[list[float] | None, str]:
    """Embed one question (RETRIEVAL_QUERY task type)."""
    vectors, status = embed_texts([question], task_type="RETRIEVAL_QUERY")
    if vectors is None:
        return None, status
    return vectors[0], status


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors (0.0 if either is empty/zero)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def combine_scores(
    tfidf_scores: list[float],
    embedding_scores: list[float] | None,
    alpha: float,
) -> list[float]:
    """hybrid = alpha*tfidf + (1-alpha)*embedding, per chunk.

    Without embedding scores this is exactly the TF-IDF ranking
    (the honest fallback), whatever alpha says.
    """
    if embedding_scores is None:
        return list(tfidf_scores)
    return [
        alpha * tfidf + (1.0 - alpha) * emb
        for tfidf, emb in zip(tfidf_scores, embedding_scores)
    ]
