"""Phase 6 hybrid retrieval: embeddings, alpha mixing, honest fallback.

The Gemini embedding API is always mocked here; no network, no real key.
"""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import embeddings  # noqa: E402
import store  # noqa: E402
from evals.run_evals import _compare_retrieval  # noqa: E402
from evals.sample_data import SAMPLE_PAGES  # noqa: E402
from rag import TfidfIndex, chunk_pages  # noqa: E402


def _resp(status, payload=None):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = payload or {}
    return r


def _embed_payload(vectors):
    return {"embeddings": [{"values": v} for v in vectors]}


def test_combine_scores_alpha_weighting():
    tfidf = [0.8, 0.2]
    emb = [0.2, 0.8]
    assert embeddings.combine_scores(tfidf, emb, 0.5) == [0.5, 0.5]
    assert embeddings.combine_scores(tfidf, emb, 1.0) == tfidf
    assert embeddings.combine_scores(tfidf, emb, 0.0) == emb
    mixed = embeddings.combine_scores(tfidf, emb, 0.25)
    assert abs(mixed[0] - 0.35) < 1e-9 and abs(mixed[1] - 0.65) < 1e-9


def test_combine_scores_without_embeddings_is_tfidf_fallback():
    assert embeddings.combine_scores([0.3, 0.9], None, 0.5) == [0.3, 0.9]


def test_hybrid_ranking_can_flip_tfidf_order():
    # Chunk 0 wins on shared words, chunk 1 wins on meaning.
    tfidf = [0.9, 0.1]
    emb = [0.1, 0.95]
    hybrid = embeddings.combine_scores(tfidf, emb, 0.5)
    assert hybrid[1] > hybrid[0]  # meaning wins at alpha=0.5
    tfidf_only = embeddings.combine_scores(tfidf, emb, 1.0)
    assert tfidf_only[0] > tfidf_only[1]


def test_embed_texts_batch_success_key_in_header_not_url():
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _resp(200, _embed_payload([[1.0, 0.0], [0.0, 1.0]]))

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}), \
            patch.object(embeddings.requests, "post", side_effect=fake_post):
        vectors, status = embeddings.embed_texts(["car", "automobile"])
    assert status == "ok"
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    url, kwargs = calls[0]
    assert "batchEmbedContents" in url
    assert "test-key" not in url
    assert kwargs["headers"]["x-goog-api-key"] == "test-key-not-real"
    assert kwargs["json"]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"


def test_embed_texts_no_key_is_not_configured():
    with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
        vectors, status = embeddings.embed_texts(["hello"])
    assert vectors is None
    assert status == "not_configured"


def test_embed_texts_api_error_falls_back_honestly():
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}), \
            patch.object(embeddings.requests, "post",
                         return_value=_resp(503)):
        vectors, status = embeddings.embed_texts(["hello"])
    assert vectors is None
    assert status.startswith("error:")
    assert "503" in status
    assert "test-key" not in status


def test_embedding_model_discovery_after_404s():
    embeddings._discovered_model = None
    models_payload = {"models": [
        {"name": "models/gemini-2.5-flash",
         "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/custom-embed-1",
         "supportedGenerationMethods": ["embedContent"]},
    ]}

    def fake_post(url, **kwargs):
        if "custom-embed-1" in url:
            return _resp(200, _embed_payload([[0.5, 0.5]]))
        return _resp(404)

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}), \
            patch.object(embeddings.requests, "post", side_effect=fake_post), \
            patch.object(embeddings.requests, "get",
                         return_value=_resp(200, models_payload)):
        vectors, status = embeddings.embed_query("hello")
    assert status == "ok"
    assert vectors == [0.5, 0.5]
    embeddings._discovered_model = None


def test_store_search_hybrid_and_tfidf_fallback():
    with tempfile.TemporaryDirectory() as tmp:
        old_dir, old_path = store.DATA_DIR, store.STORE_PATH
        store.DATA_DIR = Path(tmp)
        store.STORE_PATH = Path(tmp) / "store.json"
        try:
            pages = [
                (1, "The automobile industry builds fast vehicles."),
                (2, "Photosynthesis lets plants make food from sunlight."),
            ]
            with patch.object(
                store.embeddings, "embed_texts",
                return_value=([[1.0, 0.0], [0.0, 1.0]], "ok"),
            ), patch.object(
                store.embeddings, "embed_query",
                return_value=([1.0, 0.0], "ok"),
            ):
                doc = store.add_document("cars.pdf", pages)
                assert doc["embeddings"] == "ok"
                # "car" shares no word with "automobile": TF-IDF alone
                # finds nothing, hybrid finds page 1 by meaning.
                results, debug = store.search_chunks_with_debug("car")
            assert debug["retrieval_mode"] == "hybrid"
            assert results[0]["page"] == 1
            assert results[0]["embedding_score"] == 1.0

            # Embedding API down at question time -> honest fallback.
            with patch.object(
                store.embeddings, "embed_query",
                return_value=(None, "error: Gemini embedding API "
                              "returned HTTP 503"),
            ):
                results, debug = store.search_chunks_with_debug(
                    "photosynthesis sunlight"
                )
            assert debug["retrieval_mode"] == "tfidf_fallback"
            assert "503" in debug["embedding_status"]
            assert results[0]["page"] == 2
            assert results[0]["embedding_score"] is None
        finally:
            store.DATA_DIR, store.STORE_PATH = old_dir, old_path


def test_eval_comparison_offline_hybrid_not_measured():
    chunks = chunk_pages(SAMPLE_PAGES)
    index = TfidfIndex()
    index.fit([c["text"] for c in chunks])
    with patch.object(
        embeddings, "embed_texts", return_value=(None, "not_configured")
    ):
        comparison = _compare_retrieval(chunks, index)
    assert comparison["tfidf_only"]["hit_rate_at_3_percent"] == 100.0
    assert comparison["tfidf_only"]["mrr"] == 1.0
    # Honest: no key -> hybrid numbers are None, never copied TF-IDF.
    assert comparison["hybrid"]["status"] == "not_configured"
    assert comparison["hybrid"]["hit_rate_at_3_percent"] is None
    assert comparison["hybrid"]["mrr"] is None
