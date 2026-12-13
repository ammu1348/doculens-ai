// EvalsPanel.jsx — grading the AI: score rings + per-question table.
// Retrieval hit rate = did we find the right chunk?
// Answer score = did the answer contain the expected keywords?

import { useEffect, useRef, useState } from "react";

// Animated circular progress ring with a counting-up number.
function ScoreRing({ percent, label, sublabel, gradId, delay = 0 }) {
  const [shown, setShown] = useState(0);
  const frameRef = useRef(null);
  const radius = 52;
  const circumference = 2 * Math.PI * radius;

  useEffect(() => {
    // Animate from 0 to the real value over ~1 second (ease-out).
    const target = percent ?? 0;
    const start = performance.now() + delay;
    const duration = 1000;
    function tick(now) {
      const t = Math.min(1, Math.max(0, (now - start) / duration));
      const eased = 1 - Math.pow(1 - t, 3);
      setShown(Math.round(target * eased));
      if (t < 1) frameRef.current = requestAnimationFrame(tick);
    }
    frameRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frameRef.current);
  }, [percent, delay]);

  const offset = circumference * (1 - Math.min(100, shown) / 100);

  return (
    <div className="ring-card rise" style={{ "--d": `${delay}ms` }}>
      <div className="ring-wrap">
        <svg viewBox="0 0 128 128" className="ring-svg" aria-hidden="true">
          <defs>
            <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor="#a78bfa" />
              <stop offset="1" stopColor="#22d3ee" />
            </linearGradient>
          </defs>
          <circle cx="64" cy="64" r={radius} className="ring-track" />
          <circle
            cx="64"
            cy="64"
            r={radius}
            className="ring-fill"
            stroke={`url(#${gradId})`}
            strokeDasharray={circumference}
            strokeDashoffset={offset}
          />
        </svg>
        <div className="ring-number">
          {percent === null || percent === undefined ? "—" : `${shown}%`}
        </div>
      </div>
      <div className="ring-label">{label}</div>
      <div className="ring-sub">{sublabel}</div>
    </div>
  );
}

export default function EvalsPanel({ report, running, onRun }) {
  const answersErrored =
    report?.summary?.answers_errored ??
    report?.results?.filter((r) =>
      String(r.answer_status || "").startsWith("error")
    ).length ??
    0;
  return (
    <div className="evals">
      <div className="evals-head">
        <div>
          <h2>Evals — grading the AI</h2>
          <p className="muted">
            Fifteen prepared questions are asked against a sample document.
            The score shows whether the lens is looking at the right pages —
            quality is measured, not guessed.
          </p>
        </div>
        <button className="run-evals-btn" onClick={onRun} disabled={running}>
          {running ? (
            <>
              <span className="spinner" /> Running evals…
            </>
          ) : (
            "▶ Run Evals"
          )}
        </button>
      </div>

      {report ? (
        <>
          <div className="eval-rings">
            <ScoreRing
              percent={report.summary.retrieval_hit_rate_percent}
              label="Retrieval hit rate"
              gradId="ring-grad-retrieval"
              delay={0}
              sublabel={`Right chunk found for ${report.summary.retrieval_hits} of ${report.summary.total_questions} questions`}
            />
            <ScoreRing
              percent={report.summary.answer_score_percent}
              label="Answer score"
              gradId="ring-grad-answer"
              delay={120}
              sublabel={
                report.summary.answer_score_percent === null
                  ? answersErrored > 0
                    ? "Answers could not run — Gemini error; retrieval only"
                    : "Not run — no API key configured"
                  : answersErrored > 0
                    ? `${report.summary.answers_run} of ${report.summary.total_questions} answers ran · ${answersErrored} Gemini errors`
                    : "Expected keywords found in the answers"
              }
            />
            <div className="ring-card info-card rise" style={{ "--d": "240ms" }}>
              <div className="info-big">{report.summary.total_questions}</div>
              <div className="ring-label">Test questions</div>
              <div className="ring-sub">
                {report.sample_chunks} chunks · top-{report.top_k} retrieval
              </div>
            </div>
          </div>

          <div className="table-wrap rise" style={{ "--d": "320ms" }}>
            <table className="eval-table">
              <thead>
                <tr>
                  <th>Result</th>
                  <th>Question</th>
                  <th>Expected keywords</th>
                  <th>Pages found</th>
                  <th>Answer score</th>
                </tr>
              </thead>
              <tbody>
                {report.results.map((r, i) => (
                  <tr
                    key={i}
                    className="rise"
                    style={{ "--d": `${360 + i * 40}ms` }}
                  >
                    <td>
                      <span className={`pill ${r.passed ? "pass" : "fail"}`}>
                        {r.passed ? "✓ Pass" : "✕ Fail"}
                      </span>
                    </td>
                    <td>{r.question}</td>
                    <td className="muted">{r.expected_keywords.join(", ")}</td>
                    <td>{r.retrieved_pages.join(", ") || "—"}</td>
                    <td>
                      {r.answer_score === null
                        ? String(r.answer_status || "").startsWith("error")
                          ? "Gemini error"
                          : "not run"
                        : `${Math.round(r.answer_score * 100)}%`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">
            Sample: {report.sample_document} · last run{" "}
            {new Date(report.ran_at).toLocaleString()}
          </p>
        </>
      ) : (
        <div className="evals-empty">
          <div className="evals-empty-icon" aria-hidden="true">◎</div>
          <p>
            No eval results yet. Press <strong>Run Evals</strong> above to
            grade the AI.
          </p>
        </div>
      )}
    </div>
  );
}
