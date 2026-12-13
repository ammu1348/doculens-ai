"""Model discovery: when every configured model 404s, ask ListModels."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["GEMINI_API_KEY"] = "test-key-not-real"

import llm  # noqa: E402

SOURCES = [{"filename": "a.pdf", "page": 1, "chunk_text": "The sky is blue."}]


def _resp(status, payload=None):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = payload or {}
    return r


def _ok_answer():
    return _resp(200, {"candidates": [{"content": {"parts": [
        {"text": "Blue [1]."}]}}]})


def _reset():
    llm._discovered_model = None


def test_discovers_flash_model_after_404s_and_retries():
    _reset()
    models_payload = {"models": [
        {"name": "models/text-embedding-004",
         "supportedGenerationMethods": ["embedContent"]},
        {"name": "models/gemini-2.5-pro",
         "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-9.9-flash",
         "supportedGenerationMethods": ["generateContent"]},
    ]}
    posts = []

    def fake_post(url, **kwargs):
        posts.append(url)
        return _ok_answer() if "gemini-9.9-flash" in url else _resp(404)

    with patch.object(llm.requests, "post", side_effect=fake_post), \
            patch.object(llm.requests, "get",
                         return_value=_resp(200, models_payload)) as get:
        answer = llm.generate_answer("What colour?", SOURCES)
    assert answer == "Blue [1]."
    assert "gemini-9.9-flash" in posts[-1]
    # Key must travel in a header, never in the URL.
    assert "test-key" not in get.call_args[0][0]
    assert get.call_args[1]["headers"]["x-goog-api-key"] == "test-key-not-real"
    assert llm._discovered_model == "gemini-9.9-flash"
    _reset()


def test_discovered_model_is_cached_and_tried_first():
    _reset()
    llm._discovered_model = "gemini-9.9-flash"
    posts = []

    def fake_post(url, **kwargs):
        posts.append(url)
        return _ok_answer()

    with patch.object(llm.requests, "post", side_effect=fake_post), \
            patch.object(llm.requests, "get") as get:
        llm.generate_answer("What colour?", SOURCES)
    assert "gemini-9.9-flash" in posts[0]
    get.assert_not_called()
    _reset()


def test_honest_error_when_discovery_finds_nothing():
    _reset()
    with patch.object(llm.requests, "post", return_value=_resp(404)), \
            patch.object(llm.requests, "get",
                         return_value=_resp(200, {"models": []})):
        try:
            llm.generate_answer("What colour?", SOURCES)
            raise AssertionError("expected LlmError")
        except llm.LlmError as exc:
            assert "404" in str(exc)
            assert "model list" in str(exc)
            assert "test-key" not in str(exc)
    _reset()


def test_unsuitable_models_are_skipped():
    _reset()
    payload = {"models": [
        {"name": "models/gemini-2.5-flash-image",
         "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.5-flash-lite",
         "supportedGenerationMethods": ["generateContent"]},
    ]}
    with patch.object(llm.requests, "get", return_value=_resp(200, payload)):
        assert llm.discover_model("k") == "gemini-2.5-flash-lite"
    _reset()
