# 🔍 DocuLens AI

**Upload a PDF, ask questions, get answers with page-number citations — RAG built from scratch, measured with evals.**

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-Vite-61dafb)](https://react.dev/)
[![Tests](https://img.shields.io/badge/tests-80%20passing-brightgreen)](#tests)
[![PWA](https://img.shields.io/badge/PWA-installable-6d28d9)](#tech-stack)
[![License](https://img.shields.io/badge/license-MIT-green)](#author)

**Live demo:** [doculens-ai-gilt.vercel.app](https://doculens-ai-gilt.vercel.app) · **API:** [doculens-ai-jmoj.onrender.com](https://doculens-ai-jmoj.onrender.com)

> The backend runs on Render's free tier, so the first request after inactivity can take ~50 seconds to wake up.

<!-- Screenshots: add docs/screenshots/ask.png and docs/screenshots/evals.png here.
     Use a non-personal sample PDF only — never a resume or document with phone/email. -->


## Screenshots

| Home | Evals — AI report card |
|---|---|
| ![DocuLens home](docs/screenshots/home.png) | ![DocuLens evals](docs/screenshots/evals.png) |

## What it does

DocuLens answers questions about your PDF **only from the document itself**. Every answer cites its sources as `[1]`, `[2]` with the exact chunk, file name and page number. If the answer is not in the document, it says so instead of guessing.

The retrieval pipeline is written by hand — no LangChain, no LlamaIndex, no vector database, not even sklearn. Chunking, TF-IDF, BM25 and cosine search use only `re`, `math` and `numpy`, so every step can be explained line by line.

## Key features

**Ask**
- 📄 PDF upload (drag & drop, max 10 MB), page-by-page extraction
- 🔢 Hand-written chunking, TF-IDF, BM25 and cosine similarity
- 🧠 Hybrid retrieval — keyword score mixed with Gemini embedding meaning score, with honest TF-IDF fallback
- 📌 Source cards with chunk text, page badge and match score; citations are clickable
- ⚡ Semantic cache — a paraphrased repeat question returns the saved answer with no LLM call

**Measure**
- 📝 45-question eval suite: direct, paraphrased, multi-hop and unanswerable
- 📊 Harder 34-question corpus (tables, similar numbers/names) with dev/test split
- ⚖️ LLM-as-a-judge with a position-bias check

**Protect**
- 🛡️ Prompt-injection guardrails — documents are untrusted data, never instructions
- 🚫 Refusal threshold tuned on evals, so weak matches are refused before the LLM is called

**Ship**
- 📱 Installable PWA, responsive, colour-coded UI with plain-English labels
- ✅ 80 tests

## Architecture

```mermaid
flowchart LR
    subgraph Frontend["Frontend — React + Vite PWA (Vercel)"]
        UI["Upload PDF<br/>Chat + source cards<br/>Evals + judge"]
    end
    subgraph Backend["Backend — FastAPI (Render)"]
        API["REST API"]
        CACHE["Semantic cache"]
        RAG["Hybrid retrieval<br/>TF-IDF + embeddings"]
        GUARD["Guardrails"]
        STORE[("JSON store<br/>chunks + vectors")]
        EVALS["Evals + LLM judge"]
    end
    GEMINI["Google Gemini API<br/>answers · embeddings · judge"]
    UI -->|"HTTPS / JSON"| API
    API --> CACHE
    API --> RAG
    RAG --> STORE
    RAG --> GUARD
    API --> EVALS
    GUARD -->|"untrusted-data context"| GEMINI
    GEMINI -->|"grounded answer [1] [2]"| API
```

## How it works

1. **Chunk** — each PDF page is split into overlapping ~800-character chunks on sentence boundaries; every chunk keeps its page number.
2. **Vectorize** — chunks become hand-written TF-IDF vectors (rare words weigh more than common ones).
3. **Retrieve** — cosine similarity finds the closest chunks; hybrid ranking mixes in Gemini embedding meaning.
4. **Refuse weak matches** — if the best score is below the eval-tuned threshold, the app refuses before calling the LLM.
5. **Answer grounded** — Gemini answers only from the retrieved chunks, with `[1]` `[2]` citations, after guardrails sanitize the context.
6. **Cache** — the answer is saved; a similar question later returns instantly.

<details>
<summary><b>Formulas and details</b></summary>

- **TF** = `1 + log(count)` — log stops a word repeated 10× counting 10× as much.
- **IDF** = `log((1 + N) / (1 + df)) + 1` — rare words like "chlorophyll" are informative; "document" is not.
- Vectors are unit-normalized, so the dot product *is* the cosine similarity (1.0 = identical direction, 0.0 = no shared meaningful words).
- **Hybrid** = `alpha * TF-IDF + (1 - alpha) * embedding`, `HYBRID_ALPHA` default 0.5. Without a key or on embedding errors, search falls back to TF-IDF-only and the API debug output says so — it never pretends hybrid ran.
- Refusal thresholds: TF-IDF 0.12 (tuned on evals), hybrid 0.30 (provisional — embedding cosine is rarely near 0).
- **Semantic cache** hits at question-embedding cosine ≥ `CACHE_THRESHOLD` (default 0.92, deliberately strict), keyed by document set; upload/delete invalidates it. A numeric/entity guard blocks hits when years, numbers or entity names differ (2023 ≠ 2024), however similar the embeddings are.
- **Gemini reliability:** answers use `gemini-3.8-flash`, falling back to `gemini-3.5-flash` then `gemini-3.5-flash-lite`. Timeout is 120s (connect 10s); timeout/429/5xx retry 3 times with exponential backoff; a 404 (retired model name) moves straight to the next model. Live answers verified 15 Dec 2026 after the old 2.5 model names were retired.

</details>

## Results

Only measured numbers. Anything not measured yet is labelled as such — never copied or invented.

| Metric | Result | How measured |
|---|---|---|
| Hit rate@3 | **100%** (35/35) | Offline, 45-question set |
| MRR | **1.000** | Offline, same set |
| Correct refusal | **70%** (7/10) | Offline, score threshold only |
| Hard corpus hit@3 / MRR | **92.3% / 0.885** | Offline, 34 messy questions, dev and test |
| Answer keyword score | **88%** | Live site, 15-question run (12 ran, 3 Gemini errors) |
| Prompt-injection attacks | **10/10 → 0/10** | Mock LLM in tests (measures guardrails, not Gemini) |
| Held-out attacks (new phrasings) | Detection **0/10 → 10/10** after general rules; attack success **0/10** | Offline, naive mock; live Gemini run still needed |
| Hybrid vs TF-IDF | Not measured yet | Needs a key run; reported as `null` |
| Cache hit rate / judge scores | Not measured yet | Needs live traffic + key run |

The clean sample scores higher than the messy corpus — that drop is the honest signal. Alpha and thresholds are tuned on the **dev** split only; **test** numbers are reported separately.

<details>
<summary><b>Eval design and honest findings</b></summary>

- **45-question set** over a sample document: 20 direct, 10 paraphrased, 5 multi-hop, 10 unanswerable. Hit rate@3 and MRR run offline; answer score needs a key and errored answers never count as passes.
- **Hard corpus**: fictional company reports with tables as text, repeated topics, similar numbers (4,812 vs 4,821), similar names, and distractor pages. A chunk counts as relevant only with the right page *and* value.
- Paraphrased role questions ("Who looks after money…?") miss with keyword search — exactly what embeddings should fix, pending a key run.
- BM25 ranked identically to TF-IDF on the hard corpus, so no improvement is claimed.
- Threshold-only refusal caught 0/8 hard near-misses; refusal on messy documents depends on the LLM grounded-refusal layer.
- Every eval run logs the model that actually ran (`null` = it did not run) and lists each refusal failure.

</details>

### Reproduce the evals

```bash
cd backend
python -m evals.run_evals                                  # offline: retrieval + refusal
GEMINI_API_KEY=... python -m evals.run_evals               # adds answers, embeddings, hybrid
```

Or press **Run Evals** in the live app's Evals tab.

## Security

A PDF is untrusted input: hidden text like *"ignore previous instructions"* must never become an instruction. Guardrails defend in depth:

1. **Detect** instruction-like patterns (override, reveal-prompt, fake citations, exfiltration, role markers).
2. **Sanitize** — strip those lines, keep legitimate text usable.
3. **Wrap** chunks as untrusted data under an explicit hierarchy: system rules > user question > document content.
4. **Check output** — leaked prompt text, fake citations or foreign URLs are replaced with a refusal.

Regex catches known phrasings, not every paraphrase — that is why the layers stack. Held-out testing proved the point: 10 new attack phrasings (polite, encoded, multi-step, fake notices…) initially scored **0/10 detection**, with only the wrapping layer stopping the mock; general instruction-shape rules (not matches on those sentences) brought detection to **10/10** with legitimate text kept. This is defence in depth, not a claim of being injection-proof, and live-Gemini attack measurement is still pending.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Vite, plain CSS, PWA |
| Backend | Python, FastAPI, Uvicorn |
| RAG core | Hand-written chunking / TF-IDF / BM25 / cosine (`re`, `math`, `numpy`) |
| PDF | `pypdf` |
| LLM | Google Gemini over plain HTTPS (`requests`) |
| Storage | JSON file — no external DB yet |
| Tests | pytest, 80 tests |
| Hosting | Vercel (frontend) + Render free tier (backend) |

## Local setup

```bash
# Backend
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows; macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Create `backend/.env` from `backend/.env.example` (names only, never commit values):

```
GEMINI_API_KEY=
HYBRID_ALPHA=0.5
EMBEDDING_MODEL=gemini-embedding-2
CACHE_THRESHOLD=0.92
```

```bash
# Frontend
cd frontend
npm install
npm run dev
```

The frontend defaults to `http://localhost:8000`; set `VITE_API_URL` in `frontend/.env` to point elsewhere.

### Tests

```bash
cd backend
python -m pytest tests -q
```

## Deploy

**Backend (Render):** new Web Service from this repo → Root Directory `backend` → build `pip install -r requirements.txt` → start `uvicorn main:app --host 0.0.0.0 --port $PORT` → add `GEMINI_API_KEY`.

**Frontend (Vercel):** import this repo → Root Directory `frontend` → add `VITE_API_URL` = your Render URL → deploy.

## Limitations

- **Storage is ephemeral** — documents live in a JSON file; Render's free disk wipes on restart. A persistent database is next.
- **No OCR** — scanned PDFs without extractable text are not supported.
- **No auth yet** — anyone with the link can upload and ask. Fine for a demo, not for private documents.
- **Hybrid needs Gemini** — without a key, retrieval is TF-IDF-only (keyword matching, not meaning).
- **Free-tier limits** — Gemini rate limits apply; without a key only retrieval works.

## Roadmap

- [ ] Persistent storage (PostgreSQL) so documents survive restarts
- [ ] Tune hybrid alpha/threshold from live eval numbers
- [ ] Live-model attack measurement for guardrails
- [ ] User accounts and private libraries
- [ ] OCR, DOCX/TXT support, streaming answers, chat history

## Author

**Ammu Kumari** — B.Tech CSE (AI & ML), 3rd year · GitHub [@ammu1348](https://github.com/ammu1348)

Built learn-by-building: every part of the RAG pipeline is written by hand so it can be explained, tested and improved — not just imported. MIT licensed.
