# 🧠 DocuLens AI — RAG From Scratch + Evals

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![React](https://img.shields.io/badge/React-Vite-61dafb)
![Tests](https://img.shields.io/badge/tests-30%20passing-brightgreen)
![PWA](https://img.shields.io/badge/PWA-installable-6d28d9)

Upload a PDF, ask questions in simple language, and get answers **with sources and page numbers** — powered by a Retrieval-Augmented Generation (RAG) pipeline written **entirely from scratch**. No LangChain, no LlamaIndex, no vector database, not even sklearn: chunking, TF-IDF vectorization and cosine-similarity search are implemented by hand with `re`, `math` and `numpy`, so every step can be explained line by line.

It also ships with a real **eval suite**: 45 prepared questions (direct, paraphrased, multi-hop and unanswerable) over a sample document that measure retrieval hit rate, MRR, correct refusal and answer quality, so quality is measured, not guessed.

## 🚀 Live Demo

- **Frontend:** https://doculens-ai-gilt.vercel.app
- **Backend API:** https://doculens-ai-jmoj.onrender.com

> Note: the backend runs on Render's free tier, so the first request after a period of inactivity can take ~50 seconds while the service wakes up (cold start). After that, responses are fast.

---

## ✨ Features

- 📄 **PDF upload** (drag & drop, max 10 MB) with per-page text extraction
- ✂️ **Hand-written chunking** — overlapping ~800-character chunks split on sentence boundaries, each remembering its page number
- 🔢 **Hand-written TF-IDF** — tokenization, term frequency and inverse document frequency implemented manually
- 🎯 **Cosine similarity search** — the most relevant chunks are retrieved for every question
- 🤖 **Grounded answers** — Google Gemini answers *only* from the retrieved context, cites sources as `[1]`, `[2]`, and says *"Document me ye jankari nahi hai"* when the document does not contain the answer
- 📌 **Source cards** — every answer shows the exact chunk, file name, page number and match score
- 📝 **Eval suite** — 45-question benchmark (direct, paraphrased, multi-hop, unanswerable) with per-question pass/fail, hit rate@3, MRR, correct-refusal rate and answer keyword score, runnable from the UI or CLI
- 📱 **Installable PWA** — manifest + service worker, works on mobile, responsive layout
- 🧪 **30 pytest tests** covering chunking, TF-IDF ranking, eval scoring, Gemini model fallback/discovery and reliability

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Frontend["Frontend — React + Vite (Vercel)"]
        UI["Upload PDF<br/>Chat UI<br/>Source cards<br/>Evals tab"]
    end

    subgraph Backend["Backend — FastAPI (Render)"]
        API["REST API<br/>/upload /ask /documents<br/>/evals/run /evals/results"]
        RAG["RAG from scratch<br/>chunking → TF-IDF →<br/>cosine search"]
        STORE[("JSON store<br/>documents + chunks<br/>+ vectors")]
        EVALS["Eval suite<br/>45 questions<br/>hit rate + MRR + refusal"]
    end

    GEMINI["Google Gemini API<br/>(answer generation)"]

    UI -->|"HTTPS / JSON"| API
    API --> RAG
    RAG --> STORE
    API --> EVALS
    API -->|"question + retrieved chunks"| GEMINI
    GEMINI -->|"grounded answer with citations"| API
```

## 🔍 RAG From Scratch — How It Works

**1. Chunking.** A PDF is extracted page by page with `pypdf`. Each page's text is split into sentences and packed into chunks of about 800 characters. Consecutive chunks overlap by about 150 characters, so an idea that falls on a boundary still appears completely in at least one chunk. Every chunk stores its page number — that is what makes page-level citations possible.

**2. Tokenization.** Text is lowercased and split into words with a regex. A small hand-written stopword list removes words like "the" and "is" that appear everywhere and mean almost nothing for search.

**3. TF-IDF vectors.** Each chunk becomes a vector of numbers, one per vocabulary word:

- **TF (term frequency)** = `1 + log(count)` — how often the word appears in this chunk. The log stops a word repeated 10 times from counting 10× as much as a word appearing once.
- **IDF (inverse document frequency)** = `log((1 + N) / (1 + df)) + 1` — how rare the word is across all chunks. "Chlorophyll" is rare and informative; "document" is common and weak.
- **TF-IDF = TF × IDF**, then the vector is normalized to unit length.

**4. Cosine similarity.** The question is turned into a TF-IDF vector the same way. Because all vectors have unit length, the dot product of the question vector and a chunk vector *is* their cosine similarity: 1.0 means identical direction, 0.0 means no shared meaningful words. The top-scoring chunks become the context.

**5. Grounded generation.** The retrieved chunks and the question are sent to Gemini with strict instructions: answer only from the context, cite sources as `[1]`, `[2]`, and admit when the document does not contain the answer instead of hallucinating.

## 📝 Evals — Measuring Quality

Most RAG demos never check whether they actually work. DocuLens includes an eval suite over a built-in sample document (science and general-knowledge notes, 10 chunks) with **45 questions**: 20 direct, 10 paraphrased (different words, same meaning), 5 multi-hop (combining two facts) and 10 unanswerable (the answer is deliberately not in the document).

- **Hit rate@3** (35 answerable questions) — does at least one expected keyword appear in the top-3 retrieved chunks? Runs fully offline, no API key needed.
- **MRR** (answerable) — mean reciprocal rank of the first relevant chunk; 1.000 means the right chunk was always ranked first.
- **Correct-refusal rate** (10 unanswerable) — the system must refuse instead of guessing. If the best chunk scores below the refusal threshold (cosine < 0.12, tuned on this set), the app refuses before calling the LLM; near-miss questions that share words with the document (e.g. "first land on the Moon") rely on the grounded prompt refusing.
- **Answer keyword score** (answerable) — when `GEMINI_API_KEY` is set, answers are generated and scored by how many expected keywords they contain. Without a key this step is honestly marked `not_run`, and errored answers never count as passes — no fake numbers.

Run it from the **Evals tab** in the UI, or from the CLI:

```bash
cd backend
python -m evals.run_evals
```

Measured offline during development (no API key): **hit rate@3 35/35 (100%)**, **MRR 1.000**, **correct refusal 7/10 (70%)** by the score threshold alone — the 3 remaining near-miss questions need the LLM's grounded refusal, which only runs with a key. That is a small, curated sample written for this project — it shows the pipeline works end to end, not that retrieval is perfect on arbitrary documents. Run the evals yourself to see your score.

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Vite, plain CSS, PWA (manifest + service worker) |
| Backend | Python, FastAPI, Uvicorn |
| RAG core | Hand-written chunking / TF-IDF / cosine search (`re`, `math`, `numpy`) |
| PDF parsing | `pypdf` |
| LLM | Google Gemini (`gemini-2.5-flash`) over plain HTTPS with `requests` |
| Storage | JSON file (`backend/data/store.json`) — no external DB in v1 |
| Tests | pytest (30 tests) |
| Deployment | Vercel (frontend) + Render free tier (backend) |

## 🚀 Local Setup

### Backend

```bash
cd backend
python -m venv venv
# Windows PowerShell:  .\venv\Scripts\Activate.ps1
# macOS / Linux:       source venv/bin/activate
pip install -r requirements.txt
```

Create `backend/.env` (copy `backend/.env.example`) and add your key:

```
GEMINI_API_KEY=
```

Run it:

```bash
uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The frontend talks to `http://localhost:8000` by default. To point it elsewhere, set `VITE_API_URL` in `frontend/.env` (see `frontend/.env.example`).

### Tests

```bash
cd backend
python -m pytest tests -q
```

## ☁️ Deployment

### Backend on Render

1. New **Web Service** → connect this GitHub repo.
2. **Root Directory:** `backend`
3. **Build Command:** `pip install -r requirements.txt`
4. **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add environment variable **`GEMINI_API_KEY`** in the Render dashboard.
6. Deploy and copy the service URL.

### Frontend on Vercel

1. Import this GitHub repo as a new Vercel project.
2. **Root Directory:** `frontend`
3. Add environment variable **`VITE_API_URL`** = your Render backend URL.
4. Deploy.

> Note: Render's free tier sleeps after inactivity, so the first request after a pause can take ~30–60 seconds to wake up.

## ⚠️ Honest Limitations

- **TF-IDF is keyword-based.** It matches shared words, not meaning. A question using completely different words than the document ("car" vs "automobile") may retrieve poorly. Embedding-based semantic search is the planned upgrade — TF-IDF was chosen first precisely so the mechanics are understood before using a model.
- **Ephemeral storage.** Documents live in a JSON file on the server disk. On Render's free tier the disk is wiped on restart/redeploy, so uploaded documents do not survive. A persistent database is on the roadmap.
- **Scanned PDFs are not supported** — there is no OCR; the PDF must contain extractable text.
- **No authentication yet** — anyone with the link can upload and ask. Fine for a demo, not for private documents.
- **Answer quality depends on Gemini's free tier** — rate limits apply, and without an API key only retrieval (sources) works.

## 🗺️ Roadmap

- [ ] Embedding-based semantic search (sentence-transformers) + hybrid TF-IDF/embedding ranking, compared with the same eval suite
- [ ] Persistent storage (PostgreSQL / MongoDB) so documents survive restarts
- [ ] User accounts and private document libraries
- [ ] OCR for scanned PDFs, plus DOCX/TXT support
- [ ] Streaming answers and chat history per document
- [ ] Larger eval sets with LLM-as-judge scoring

## 👩‍💻 Author

**Ammu Kumari** — B.Tech CSE (AI & ML), 3rd year.
GitHub: [@ammu1348](https://github.com/ammu1348)

Built as a learn-by-building project: every part of the RAG pipeline is written by hand so it can be explained, tested and improved — not just imported.
