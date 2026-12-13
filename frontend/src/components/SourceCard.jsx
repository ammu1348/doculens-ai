// SourceCard.jsx — one retrieved chunk shown under an AI answer.
// Shows where the answer came from: file, page, text snippet, match score.

import { forwardRef } from "react";

// forwardRef lets Chat.jsx scroll to this card when a [1] citation is clicked.
const SourceCard = forwardRef(function SourceCard(
  { source, index, highlighted },
  ref
) {
  const hasScore = typeof source.score === "number";
  const percent = hasScore
    ? Math.min(100, Math.round(source.score * 100))
    : 0;
  // Phase 6: say honestly how this chunk was ranked.
  const modeLabel =
    source.retrieval_mode === "hybrid"
      ? "Hybrid match"
      : source.retrieval === "overview"
        ? "Overview source"
        : "Match";
  const snippet =
    source.chunk_text.length > 320
      ? `${source.chunk_text.slice(0, 320)}…`
      : source.chunk_text;

  return (
    <article
      ref={ref}
      className={`source-card mode-${source.retrieval_mode === "hybrid" ? "hybrid" : source.retrieval === "overview" ? "overview" : "match"} ${highlighted ? "highlight" : ""}`}
      aria-label={`Source ${index + 1}, ${source.filename}, page ${source.page}`}
    >
      <div className="source-head">
        <span className="source-badge">[{index + 1}]</span>
        <span className="source-file">{source.filename}</span>
        <span className="source-page">📄 Page {source.page}</span>
      </div>
      <p className="source-text">{snippet}</p>
      <div className="score-row">
        <span className="score-label">{modeLabel}</span>
        <div
          className="score-bar"
          role="img"
          aria-label={`Match score ${percent} percent`}
        >
          {/* --w is read by the CSS grow animation */}
          <div className="score-fill" style={{ "--w": `${percent}%` }} />
        </div>
        <span className="score-value">
          {hasScore ? source.score.toFixed(2) : "Read from the start"}
        </span>
      </div>
    </article>
  );
});

export default SourceCard;
