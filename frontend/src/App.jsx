// App.jsx — the main page of DocuLens AI.
// All state lives here; the files in components/ only display things:
//   Sidebar    -> logo, upload, document list
//   Chat       -> hero, questions and answers, source cards
//   EvalsPanel -> score rings and the results table

import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import Sidebar from "./components/Sidebar.jsx";
import Chat from "./components/Chat.jsx";
import EvalsPanel from "./components/EvalsPanel.jsx";

export default function App() {
  const [tab, setTab] = useState("chat");
  const [backendStatus, setBackendStatus] = useState("checking"); // checking | online | offline
  const [documents, setDocuments] = useState([]);
  const [selectedDoc, setSelectedDoc] = useState("");
  const [uploading, setUploading] = useState(false);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState("");
  const [evalReport, setEvalReport] = useState(null);
  const [evalRunning, setEvalRunning] = useState(false);

  const loadDocuments = useCallback(async () => {
    try {
      const data = await api("/documents");
      setDocuments(data.documents || []);
    } catch {
      // Backend may still be waking up (free tier sleep). Stay quiet here;
      // upload/ask actions show a clear error if it is really down.
    }
  }, []);

  // On first load: check the backend is awake, load documents and last evals.
  useEffect(() => {
    api("/health")
      .then(() => setBackendStatus("online"))
      .catch(() => setBackendStatus("offline"));
    loadDocuments();
    api("/evals/results")
      .then((data) => setEvalReport(data.report))
      .catch(() => {});
  }, [loadDocuments]);

  async function handleUpload(file) {
    if (!file) return;
    setError("");
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Please choose a PDF file.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setError("That file is too large. The maximum size is 10 MB.");
      return;
    }
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const data = await api("/upload", { method: "POST", body: form });
      setBackendStatus("online");
      await loadDocuments();
      setSelectedDoc(data.document.id);
      setTab("chat");
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `"${data.document.filename}" is ready — ${data.document.pages} pages split into ${data.document.chunks} chunks. Ask your first question!`,
          sources: [],
        },
      ]);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(doc) {
    setError("");
    try {
      await api(`/documents/${doc.id}`, { method: "DELETE" });
      if (selectedDoc === doc.id) setSelectedDoc("");
      await loadDocuments();
    } catch (err) {
      setError(err.message);
    }
  }

  // questionText comes from the ask box or a starter-question chip.
  async function handleAsk(questionText) {
    const q = (questionText || "").trim();
    if (!q || asking) return;
    setError("");
    setQuestion("");
    setMessages((prev) => [...prev, { role: "user", text: q, sources: [] }]);
    setAsking(true);
    try {
      const data = await api("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          document_id: selectedDoc || null,
        }),
      });
      setBackendStatus("online");
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: data.answer, sources: data.sources || [] },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: err.message,
          sources: err.sources || [],
          isError: true,
        },
      ]);
    } finally {
      setAsking(false);
    }
  }

  async function handleRunEvals() {
    setError("");
    setEvalRunning(true);
    try {
      const report = await api("/evals/run", { method: "POST" });
      setEvalReport(report);
      setBackendStatus("online");
    } catch (err) {
      setError(err.message);
    } finally {
      setEvalRunning(false);
    }
  }

  const statusText = {
    checking: "Connecting…",
    online: "Backend online",
    offline: "Backend offline",
  }[backendStatus];

  return (
    <div className="app">
      {/* Slow-moving aurora glows behind everything (pure CSS animation). */}
      <div className="aurora" aria-hidden="true">
        <div className="aurora-blob blob-violet" />
        <div className="aurora-blob blob-cyan" />
        <div className="aurora-blob blob-indigo" />
        <div className="aurora-blob blob-teal" />
        <div className="aurora-blob blob-amber" />
      </div>

      <div className="layout">
        <Sidebar
          documents={documents}
          selectedDoc={selectedDoc}
          onSelectDoc={setSelectedDoc}
          onUpload={handleUpload}
          uploading={uploading}
          onDelete={handleDelete}
        />

        <section className="main-panel">
          <div className="topbar">
            <div
              className="tabs"
              role="tablist"
              aria-label="Main views"
              data-active={tab}
            >
              <span className="tab-slider" aria-hidden="true" />
              <button
                role="tab"
                aria-selected={tab === "chat"}
                className={tab === "chat" ? "tab tab-ask active" : "tab tab-ask"}
                onClick={() => setTab("chat")}
              >
                <span className="tab-dot dot-violet" aria-hidden="true" /> Ask your PDF
              </button>
              <button
                role="tab"
                aria-selected={tab === "evals"}
                className={tab === "evals" ? "tab tab-evals active" : "tab tab-evals"}
                onClick={() => setTab("evals")}
              >
                <span className="tab-dot dot-teal" aria-hidden="true" /> Evals — AI report card
              </button>
            </div>
            <div className={`status status-${backendStatus}`} title={statusText}>
              <span className="status-dot" aria-hidden="true" />
              <span className="status-text">{statusText}</span>
            </div>
          </div>

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button
                className="error-close"
                onClick={() => setError("")}
                aria-label="Dismiss error"
              >
                ✕
              </button>
            </div>
          )}

          {/* key={tab} restarts the fade/slide animation on every tab switch */}
          <div className="view" key={tab}>
            {tab === "chat" ? (
              <Chat
                messages={messages}
                asking={asking}
                question={question}
                setQuestion={setQuestion}
                onAsk={handleAsk}
                hasDocuments={documents.length > 0}
              />
            ) : (
              <EvalsPanel
                report={evalReport}
                running={evalRunning}
                onRun={handleRunEvals}
              />
            )}
          </div>

          <footer className="footer">
            DocuLens AI — hand-written TF-IDF + cosine search. No LangChain,
            no vector database.
          </footer>
        </section>
      </div>
    </div>
  );
}
