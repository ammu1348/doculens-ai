"""Answer generation with the Google Gemini API over plain HTTPS.

No SDK: one `requests.post` call, so the whole flow is easy to explain.
The API key comes from the GEMINI_API_KEY environment variable and is
never stored in code.
"""

import os
from pathlib import Path

import requests


def _load_local_env() -> None:
    """Load backend/.env for local development (no extra dependency).

    On Render the key is set in the dashboard, so this file simply
    will not exist there and nothing happens.
    """
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_local_env()

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
# If the configured model is not available for this API key (HTTP 404),
# or Gemini is temporarily busy / rate-limited (429, 5xx), try these
# free-tier models in order before giving up. A 503 is a busy server,
# not a bad API key, so it must not stop at the first model.
FALLBACK_MODELS = ["gemini-2.5-flash-lite", "gemini-flash-latest",
                   "gemini-2.0-flash-lite", "gemini-2.0-flash"]


def _model_url(model: str) -> str:
    return (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )

NOT_FOUND_MESSAGE = "This information is not in the document."


class LlmNotConfigured(Exception):
    """Raised when GEMINI_API_KEY is missing."""


class LlmError(Exception):
    """Raised when the Gemini API call fails."""


def build_prompt(question: str, sources: list[dict]) -> str:
    context_blocks = []
    for i, source in enumerate(sources, start=1):
        context_blocks.append(
            f"[{i}] (file: {source['filename']}, page: {source['page']})\n"
            f"{source['chunk_text']}"
        )
    context = "\n\n".join(context_blocks)
    return (
        "You are DocuLens AI, a careful document question-answering assistant.\n"
        "Answer the question ONLY using the context below. Do not use any "
        "outside knowledge.\n"
        "Cite the sources you used like [1], [2] at the end of the relevant "
        "sentences.\n"
        f'If the answer is not in the context, reply exactly: '
        f'"{NOT_FOUND_MESSAGE}"\n'
        "Keep the answer short, clear and in simple language. Answer in the "
        "same language as the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def generate_answer(question: str, sources: list[dict]) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise LlmNotConfigured(
            "GEMINI_API_KEY is not set on the server, so AI answers are "
            "turned off. Retrieval still works: see the sources below."
        )

    payload = {
        "contents": [{"parts": [{"text": build_prompt(question, sources)}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
    }
    models = [GEMINI_MODEL] + [m for m in FALLBACK_MODELS if m != GEMINI_MODEL]
    response = None
    for model in models:
        try:
            response = requests.post(
                _model_url(model),
                json=payload,
                headers={"x-goog-api-key": api_key,
                         "Content-Type": "application/json"},
                timeout=60,
            )
        except requests.RequestException as exc:
            raise LlmError(f"Could not reach the Gemini API: {exc}") from exc
        if response.status_code not in (404, 429, 500, 502, 503, 504):
            break  # success, or a real error (bad key) worth reporting
        # 404 = model unavailable, 429 = rate limit, 5xx = busy server:
        # another model may still answer, so keep trying.

    if response is None or response.status_code != 200:
        code = response.status_code if response is not None else "?"
        if code == 429:
            hint = "Rate limit reached. Please wait a minute and try again."
        elif code in (500, 502, 503, 504):
            hint = ("Gemini is busy right now. This is temporary and "
                    "usually not an API-key problem; please try again "
                    "in a minute.")
        elif code == 404:
            hint = "None of the configured Gemini models is available for this API key."
        elif code in (400, 401, 403):
            hint = "Please check the API key and model access."
        else:
            hint = "Please try again."
        raise LlmError(f"Gemini API returned HTTP {code}. {hint}")

    try:
        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LlmError("Gemini API returned an unexpected response.") from exc

    return text.strip()
