// SourceCard.jsx — one retrieved chunk shown under an AI answer.
// Shows where the answer came from: file, page, text snippet, match score.

import { forwardRef } from "react";

// forwardRef lets Chat.jsx scroll to this card when a [1] citation is clicked.
const SourceCard = forwardRef(function SourceCard(
  { source, index, highlighted },
  ref
) {
  // Overview answers read the document from the start, so no keyword
  // match was measured. Show that honestly instead of "Match 0.00".
  const isOverview = source.retrieval === "overview" || !source.score;
  const percent = isOverview
    ? 0
    : Math.min(100, Math.round(source.score * 100));
  const snippet =
    source.chunk_text.length > 320
      ? `${source.chunk_text.slice(0, 320)}…`
      : source.chunk_text;

  return (
    <article
      ref={ref}
      className={`source-card ${highlighted ? "highlight" : ""}`}
      aria-label={`Source ${index + 1}, ${source.filename}, page ${source.page}`}
    >
      <div className="source-head">
        <span className="source-badge">[{index + 1}]</span>
        <span className="source-file">{source.filename}</span>
        <span className="source-page">Page {source.page}</span>
      </div>
      <p className="source-text">{snippet}</p>
      {isOverview ? (
        <div className="score-row">
          <span className="score-label">Overview source</span>
          <span className="score-value">Read from the start</span>
        </div>
      ) : (
        <div className="score-row">
          <span className="score-label">Match</span>
          <div
            className="score-bar"
            role="img"
            aria-label={`Match score ${percent} percent`}
          >
            {/* --w is read by the CSS grow animation */}
            <div className="score-fill" style={{ "--w": `${percent}%` }} />
          </div>
          <span className="score-value">{source.score.toFixed(2)}</span>
        </div>
      )}
    </article>
  );
});

export default SourceCard;
