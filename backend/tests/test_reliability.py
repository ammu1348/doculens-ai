"""Tests for the reliability fix: Gemini 503 handling and honest evals.

A busy Gemini server (HTTP 503) is not a bad API key: the next model
should be tried, the error message should say "busy", an overview
source should not claim a 0.00 match, and an eval answer that errored
must not be counted as a pass.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import llm
import store
from evals.scoring import aggregate


class FakeResponse:
    def __init__(self, status_code, text="Answer [1]"):
        self.status_code = status_code
        self._text = text

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": self._text}]}}]}


SOURCES = [{"filename": "doc.pdf", "page": 1, "chunk_text": "Some text."}]


def test_gemini_503_falls_through_to_next_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        return FakeResponse(503) if len(calls) == 1 else FakeResponse(200)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate_answer("What is this?", SOURCES) == "Answer [1]"
    assert len(calls) == 2


def test_gemini_503_message_says_busy_not_check_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        llm.requests, "post", lambda url, **kwargs: FakeResponse(503)
    )
    try:
        llm.generate_answer("What is this?", SOURCES)
        raise AssertionError("expected LlmError")
    except llm.LlmError as exc:
        assert "busy" in str(exc)
        assert "check the API key" not in str(exc)


def test_overview_sources_have_no_fake_match_score(monkeypatch):
    data = {
        "documents": [{"id": "doc1"}],
        "chunks": [
            {
                "document_id": "doc1",
                "filename": "resume.pdf",
                "page": 1,
                "text": "Opening chunk.",
            }
        ],
        "index": {"vocabulary": [], "idf": [], "vectors": []},
    }
    monkeypatch.setattr(store, "_load", lambda: data)
    sources = store.first_chunks()
    assert sources[0]["score"] is None
    assert sources[0]["retrieval"] == "overview"


def test_aggregate_counts_errored_answers():
    summary = aggregate(
        [
            {"retrieval_hit": True, "answer_score": 1.0,
             "answer_status": "run"},
            {"retrieval_hit": True, "answer_score": None,
             "answer_status": "error: Gemini API returned HTTP 503"},
        ]
    )
    assert summary["answers_run"] == 1
    assert summary["answers_errored"] == 1
