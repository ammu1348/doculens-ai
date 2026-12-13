// Chat.jsx — hero empty state, question/answer messages, source cards,
// typing indicator, starter-question chips and the ask box.
//
// Citation trick: the AI writes [1], [2] inside its answer. We turn those
// into small buttons; clicking one scrolls to that source card and glows it.

import { useEffect, useRef, useState } from "react";
import SourceCard from "./SourceCard.jsx";

const STARTER_QUESTIONS = [
  "Summarize this document",
  "What are the key points?",
  "What is this document about?",
];

// Big lens visual for the empty state — pure SVG + floating glass chips.
function HeroLens() {
  return (
    <div className="hero-lens" aria-hidden="true">
      <span className="hero-orbit" />
      <svg viewBox="0 0 320 240" className="hero-lens-svg">
        <defs>
          <linearGradient id="hero-ring" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#a78bfa" />
            <stop offset="0.55" stopColor="#818cf8" />
            <stop offset="1" stopColor="#22d3ee" />
          </linearGradient>
          <radialGradient id="hero-glass" cx="0.35" cy="0.3" r="0.95">
            <stop offset="0" stopColor="#ffffff" stopOpacity="0.22" />
            <stop offset="0.55" stopColor="#818cf8" stopOpacity="0.10" />
            <stop offset="1" stopColor="#22d3ee" stopOpacity="0.03" />
          </radialGradient>
        </defs>

        {/* document page */}
        <rect x="70" y="18" width="150" height="200" rx="12" className="hero-doc" />
        <line x1="92" y1="48" x2="198" y2="48" className="hero-line strong" />
        <line x1="92" y1="70" x2="198" y2="70" className="hero-line" />
        <line x1="92" y1="90" x2="180" y2="90" className="hero-line" />
        <line x1="92" y1="110" x2="198" y2="110" className="hero-line" />
        <line x1="92" y1="130" x2="168" y2="130" className="hero-line" />
        <line x1="92" y1="168" x2="198" y2="168" className="hero-line" />
        <line x1="92" y1="188" x2="186" y2="188" className="hero-line" />

        {/* lens glass over the middle lines */}
        <circle cx="168" cy="118" r="58" fill="url(#hero-glass)" />
        {/* magnified, highlighted lines inside the lens */}
        <line x1="128" y1="106" x2="208" y2="106" className="hero-line hot" />
        <line x1="128" y1="126" x2="196" y2="126" className="hero-line hot" />
        <line x1="128" y1="146" x2="182" y2="146" className="hero-line hot" />

        <circle
          cx="168"
          cy="118"
          r="58"
          fill="none"
          stroke="url(#hero-ring)"
          strokeWidth="11"
        />
        <line
          x1="210"
          y1="160"
          x2="262"
          y2="212"
          stroke="url(#hero-ring)"
          strokeWidth="17"
          strokeLinecap="round"
        />
        <path
          d="M132 88a44 44 0 0 1 20-14"
          fill="none"
          stroke="#ffffff"
          strokeOpacity="0.8"
          strokeWidth="7"
          strokeLinecap="round"
        />
      </svg>
      <span className="float-chip chip-pdf">PDF</span>
      <span className="float-chip chip-source">Source [1]</span>
      <span className="float-chip chip-page">Page 4</span>
      <span className="float-chip chip-score">Match 0.87</span>
    </div>
  );
}

// Safe mini-markdown for AI answers: **bold**, *italic*, `code`,
// bullet/numbered lists, headings and line breaks. No raw HTML is ever
// injected — everything becomes React nodes.
// "[1]" citations still become clickable chips, even inside bold text.
const INLINE_RE =
  /(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*\n]+\*|_[^_\n]+_|`[^`\n]+`|\[\d+\])/g;

function renderInline(text, sourceCount, onCite, keyPrefix) {
  return text.split(INLINE_RE).filter(Boolean).map((part, i) => {
    const key = `${keyPrefix}-${i}`;
    const cite = part.match(/^\[(\d+)\]$/);
    if (cite) {
      const n = Number(cite[1]);
      if (n >= 1 && n <= sourceCount) {
        return (
          <button
            key={key}
            type="button"
            className="cite-chip"
            onClick={() => onCite(n - 1)}
            aria-label={`Show source ${n}`}
          >
            {n}
          </button>
        );
      }
      return <span key={key}>{part}</span>;
    }
    if (part.startsWith("***") && part.endsWith("***") && part.length > 6) {
      return (
        <strong key={key}>
          <em>{renderInline(part.slice(3, -3), sourceCount, onCite, key)}</em>
        </strong>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={key}>
          {renderInline(part.slice(2, -2), sourceCount, onCite, key)}
        </strong>
      );
    }
    if (
      ((part.startsWith("*") && part.endsWith("*")) ||
        (part.startsWith("_") && part.endsWith("_"))) &&
      part.length > 2
    ) {
      return (
        <em key={key}>
          {renderInline(part.slice(1, -1), sourceCount, onCite, key)}
        </em>
      );
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={key}>{part.slice(1, -1)}</code>;
    }
    return <span key={key}>{part}</span>;
  });
}

function AnswerText({ text, sourceCount, onCite }) {
  const blocks = [];
  let list = null; // { type: "ul" | "ol", items: [] }
  let para = [];

  const flushPara = () => {
    if (para.length) blocks.push({ type: "p", lines: para });
    para = [];
  };
  const flushList = () => {
    if (list) blocks.push(list);
    list = null;
  };

  for (const rawLine of String(text || "").split(/\r?\n/)) {
    const line = rawLine.trim();
    const bullet = line.match(/^(?:[-*•])\s+(.*)$/);
    const numbered = line.match(/^\d+[.)]\s+(.*)$/);
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (!line) {
      flushPara();
      flushList();
    } else if (bullet) {
      flushPara();
      if (!list || list.type !== "ul") {
        flushList();
        list = { type: "ul", items: [] };
      }
      list.items.push(bullet[1]);
    } else if (numbered) {
      flushPara();
      if (!list || list.type !== "ol") {
        flushList();
        list = { type: "ol", items: [] };
      }
      list.items.push(numbered[1]);
    } else if (heading) {
      flushPara();
      flushList();
      blocks.push({ type: "p", lines: [`**${heading[1]}**`] });
    } else {
      flushList();
      para.push(line);
    }
  }
  flushPara();
  flushList();

  return (
    <div className="answer-text">
      {blocks.map((block, bi) => {
        if (block.type === "ul" || block.type === "ol") {
          const Tag = block.type;
          return (
            <Tag key={bi} className="answer-list">
              {block.items.map((item, ii) => (
                <li key={ii}>
                  {renderInline(item, sourceCount, onCite, `${bi}-${ii}`)}
                </li>
              ))}
            </Tag>
          );
        }
        return (
          <p key={bi} className="answer-para">
            {block.lines.map((line, li) => (
              <span key={li}>
                {li > 0 && <br />}
                {renderInline(line, sourceCount, onCite, `${bi}-${li}`)}
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}

export default function Chat({
  messages,
  asking,
  question,
  setQuestion,
  onAsk,
  hasDocuments,
}) {
  const chatEndRef = useRef(null);
  const sourceRefs = useRef({}); // "msgIndex-sourceIndex" -> card element
  const [highlight, setHighlight] = useState(""); // same key format

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, asking]);

  function scrollToSource(msgIndex, sourceIndex) {
    const key = `${msgIndex}-${sourceIndex}`;
    sourceRefs.current[key]?.scrollIntoView({
      behavior: "smooth",
      block: "center",
    });
    setHighlight(key);
    window.setTimeout(() => setHighlight(""), 1800);
  }

  const showHero = messages.length === 0;

  return (
    <>
      <div className="chat" aria-live="polite">
        {showHero && (
          <div className="hero">
            <HeroLens />
            <h1 className="rise" style={{ "--d": "80ms" }}>
              Ask your PDF anything.
              <br />
              <span className="grad-text">Get answers with sources.</span>
            </h1>
            <p className="rise" style={{ "--d": "160ms" }}>
              Upload any PDF — notes, a research paper, a report. DocuLens
              finds the answer inside it and shows the exact page it came
              from. It never makes things up.
            </p>
            <div className="hero-steps rise" style={{ "--d": "240ms" }}>
              <div className="hero-step step-violet">
                <span className="hero-step-num">1</span>
                <strong>Upload</strong>
                <span>Drop any text PDF</span>
              </div>
              <div className="hero-step step-teal">
                <span className="hero-step-num">2</span>
                <strong>Ask</strong>
                <span>Type your question</span>
              </div>
              <div className="hero-step step-amber">
                <span className="hero-step-num">3</span>
                <strong>Verify</strong>
                <span>Answer + exact page source</span>
              </div>
            </div>
            {!hasDocuments && (
              <button
                type="button"
                className="hero-cta rise"
                style={{ "--d": "320ms" }}
                onClick={() =>
                  document.getElementById("upload-dropzone")?.click()
                }
              >
                ⬆ Upload a PDF to start
              </button>
            )}
          </div>
        )}

        {messages.map((msg, i) =>
          msg.role === "user" ? (
            <div key={i} className="message user">
              <div className="msg-label label-you">You asked</div>
              <div className="bubble user-bubble">{msg.text}</div>
            </div>
          ) : (
            <div
              key={i}
              className={`message assistant ${msg.isError ? "is-error" : ""}`}
            >
              <div className="msg-label label-ai">
                {msg.isError ? "⚠ Something went wrong" : "✦ DocuLens answer"}
              </div>
              <div className="bubble ai-bubble">
                <AnswerText
                  text={msg.text}
                  sourceCount={msg.sources?.length || 0}
                  onCite={(j) => scrollToSource(i, j)}
                />
              </div>
              {msg.sources?.length > 0 && (
                <div className="sources">
                  <div className="sources-title">📚 Sources — the exact pages this answer came from. Click a number like [1] in the answer to jump to it.</div>
                  {msg.sources.map((source, j) => (
                    <SourceCard
                      key={j}
                      ref={(el) => {
                        sourceRefs.current[`${i}-${j}`] = el;
                      }}
                      source={source}
                      index={j}
                      highlighted={highlight === `${i}-${j}`}
                    />
                  ))}
                </div>
              )}
            </div>
          )
        )}

        {asking && (
          <div className="message assistant">
            <div
              className="bubble ai-bubble typing"
              aria-label="Searching your document"
            >
              <span className="dot" />
              <span className="dot" />
              <span className="dot" />
              <span className="typing-text">Searching your document…</span>
            </div>
          </div>
        )}
        <div ref={chatEndRef} />
      </div>

      {hasDocuments && !asking && (
        <div className="suggestions" aria-label="Starter questions">
          {STARTER_QUESTIONS.map((q, i) => (
            <button
              key={q}
              type="button"
              className="suggestion-chip rise"
              style={{ "--d": `${i * 60}ms` }}
              onClick={() => onAsk(q)}
            >
              {q}
            </button>
          ))}
        </div>
      )}

      <form
        className="ask-form"
        onSubmit={(e) => {
          e.preventDefault();
          onAsk(question);
        }}
      >
        <label className="sr-only" htmlFor="question-input">
          Ask a question about your document
        </label>
        <div className="ask-box">
          <input
            id="question-input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder={
              hasDocuments
                ? "Ask a question about your document…"
                : "Upload a PDF first, then ask anything…"
            }
            maxLength={2000}
            autoComplete="off"
          />
          <button
            type="submit"
            className="ask-btn"
            disabled={asking || !question.trim()}
            aria-label="Send question"
          >
            {asking ? <span className="spinner" /> : "Ask →"}
          </button>
        </div>
      </form>
    </>
  );
}
