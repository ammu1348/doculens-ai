// Sidebar.jsx — logo, PDF upload dropzone, document list, "how it works".
// It only displays things and calls the handlers App.jsx gives it.

import { useRef, useState } from "react";
import LensMark from "./LensMark.jsx";

export default function Sidebar({
  documents,
  selectedDoc,
  onSelectDoc,
  onUpload,
  uploading,
  onDelete,
}) {
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef(null);

  return (
    <aside className="sidebar">
      <div className="brand rise" style={{ "--d": "0ms" }}>
        <span className="brand-mark">
          <LensMark size={46} />
        </span>
        <div>
          <div className="brand-name">
            DocuLens <span>AI</span>
          </div>
          <div className="brand-sub">RAG from scratch + Evals</div>
        </div>
      </div>

      {/* Upload dropzone: drag a PDF here, or click to choose one.
          The id lets the hero "Upload a PDF" button open the same picker. */}
      <h2 className="sidebar-title step-title step-upload rise" style={{ "--d": "40ms" }}>
        <span className="step-num">1</span> Upload your PDF
      </h2>
      <div
        id="upload-dropzone"
        className={`dropzone rise ${dragOver ? "drag-over" : ""} ${uploading ? "busy" : ""}`}
        style={{ "--d": "70ms" }}
        role="button"
        tabIndex={0}
        aria-label="Upload a PDF document"
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          onUpload(e.dataTransfer.files?.[0]);
        }}
        onClick={() => fileInputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
      >
        <div className="dropzone-icon" aria-hidden="true">
          {uploading ? <span className="spinner" /> : "⇪"}
        </div>
        <strong>{uploading ? "Reading your PDF…" : "Drop your PDF here"}</strong>
        <span className="dropzone-hint">Notes, papers, reports — any text PDF</span>
        <span>or click to browse · max 10 MB</span>
        <input
          ref={fileInputRef}
          type="file"
          accept="application/pdf"
          hidden
          onChange={(e) => {
            onUpload(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>

      <h2 className="sidebar-title step-title step-docs rise" style={{ "--d": "140ms" }}>
        <span className="step-num">2</span> Choose a document
      </h2>
      {documents.length === 0 ? (
        <p className="muted rise" style={{ "--d": "200ms" }}>
          No documents yet. Upload a PDF and start asking it questions.
        </p>
      ) : (
        <ul className="doc-list">
          <li className="rise" style={{ "--d": "200ms" }}>
            <button
              className={`doc-item ${selectedDoc === "" ? "active" : ""}`}
              onClick={() => onSelectDoc("")}
              aria-pressed={selectedDoc === ""}
            >
              <span className="doc-icon" aria-hidden="true">▦</span>
              <span className="doc-text">
                <span className="doc-name">All documents</span>
                <span className="doc-meta">Search across every PDF</span>
              </span>
              {selectedDoc === "" && (
                <span className="doc-check" aria-hidden="true">✓</span>
              )}
            </button>
          </li>
          {documents.map((doc, i) => (
            <li
              key={doc.id}
              className="doc-row rise"
              style={{ "--d": `${260 + i * 60}ms` }}
            >
              <button
                className={`doc-item ${selectedDoc === doc.id ? "active" : ""}`}
                onClick={() => onSelectDoc(doc.id)}
                aria-pressed={selectedDoc === doc.id}
              >
                <span className="doc-icon pdf" aria-hidden="true">PDF</span>
                <span className="doc-text">
                  <span className="doc-name">{doc.filename}</span>
                  <span className="doc-meta">
                    {doc.pages} pages · {doc.chunks} chunks
                  </span>
                </span>
                {selectedDoc === doc.id && (
                  <span className="doc-check" aria-hidden="true">✓</span>
                )}
              </button>
              <button
                className="delete-btn"
                title={`Delete ${doc.filename}`}
                aria-label={`Delete ${doc.filename}`}
                onClick={() => onDelete(doc)}
              >
                ✕
              </button>
            </li>
          ))}
        </ul>
      )}

      <div className="how-box rise" style={{ "--d": "320ms" }}>
        <h3>How DocuLens works</h3>
        <ol>
          <li>Your PDF is split into small chunks</li>
          <li>Each chunk becomes TF-IDF numbers — hand-written code</li>
          <li>Cosine similarity finds the chunks closest to your question</li>
          <li>The AI answers from those chunks only, with sources</li>
        </ol>
      </div>
    </aside>
  );
}
