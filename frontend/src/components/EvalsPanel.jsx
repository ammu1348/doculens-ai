// EvalsPanel.jsx — grading the AI: score rings + per-question table.
// Hit rate@3 = did we find the right chunk in the top 3?
// MRR = was the right chunk ranked first?
// Correct refusal = for questions whose answer is NOT in the document,
//   did the system refuse instead of guessing?
// Answer score = did the answer contain the expected keywords?

import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

// Animated circular progress ring with a counting-up number.
function ScoreRing({ percent, label, explain, sublabel, gradId, colors, accent, delay = 0 }) {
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
    <div className={`ring-card accent-${accent || "violet"} rise`} style={{ "--d": `${delay}ms` }}>
      <div className="ring-wrap">
        <svg viewBox="0 0 128 128" className="ring-svg" aria-hidden="true">
          <defs>
            <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor={colors?.[0] || "#a78bfa"} />
              <stop offset="1" stopColor={colors?.[1] || "#22d3ee"} />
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
      {explain && <div className="ring-explain">{explain}</div>}
      <div className="ring-sub">{sublabel}</div>
    </div>
  );
}

export default function EvalsPanel({ report, running, onRun }) {
  const [cacheStats, setCacheStats] = useState(null);
  const [judge, setJudge] = useState(null);
  const [judging, setJudging] = useState(false);

  // Semantic cache stats (Phase 9): hits = LLM calls saved.
  useEffect(() => {
    api("/cache/stats").then(setCacheStats).catch(() => setCacheStats(null));
  }, [report]);

  useEffect(() => {
    if (report?.judge) setJudge(report.judge);
  }, [report]);

  async function runJudge() {
    setJudging(true);
    try {
      setJudge(await api("/evals/judge", { method: "POST" }));
    } catch {
      setJudge({ status: "error" });
    } finally {
      setJudging(false);
    }
  }

  return (
    <div className="evals">
      <div className="evals-head">
        <div>
          <h2>📊 Evals — the AI report card</h2>
          <p className="muted">
            Forty-five prepared questions — direct, paraphrased, multi-hop
            and unanswerable — are asked against a sample document. The
            scores show whether the lens finds the right pages, ranks them
            first, and refuses when the answer is not there. Quality is
            measured, not guessed.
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
              label="Hit rate @3"
              explain="Did we find the right page?"
              accent="teal"
              colors={["#2dd4bf", "#34d399"]}
              gradId="ring-grad-retrieval"
              delay={0}
              sublabel={`Right chunk in top 3 for ${report.summary.retrieval_hits} of ${report.summary.answerable_questions ?? report.summary.total_questions} answerable questions`}
            />
            <ScoreRing
              percent={
                report.summary.mrr === null || report.summary.mrr === undefined
                  ? null
                  : Math.round(report.summary.mrr * 100)
              }
              label="MRR"
              explain="Was the right page ranked first?"
              accent="blue"
              colors={["#38bdf8", "#818cf8"]}
              gradId="ring-grad-mrr"
              delay={100}
              sublabel={
                report.summary.mrr === null || report.summary.mrr === undefined
                  ? "Not measured in this run"
                  : `Mean reciprocal rank ${report.summary.mrr.toFixed(3)} — 1.000 means the right chunk was always first`
              }
            />
            <ScoreRing
              percent={report.summary.correct_refusal_rate_percent}
              label="Correct refusal"
              explain="Did it say “not in the document” instead of guessing?"
              accent="amber"
              colors={["#fbbf24", "#fb923c"]}
              gradId="ring-grad-refusal"
              delay={200}
              sublabel={
                report.summary.correct_refusal_rate_percent === null ||
                report.summary.correct_refusal_rate_percent === undefined
                  ? "No unanswerable questions in this run"
                  : `Refused instead of guessing on ${report.summary.correct_refusals} of ${report.summary.unanswerable_questions} unanswerable questions`
              }
            />
            <ScoreRing
              percent={report.summary.answer_score_percent}
              label="Answer score"
              explain="Did the answer contain the right facts?"
              accent="violet"
              colors={["#a78bfa", "#e879f9"]}
              gradId="ring-grad-answer"
              delay={300}
              sublabel={
                report.summary.answer_score_percent === null
                  ? report.summary.answers_errored
                    ? `Gemini error on ${report.summary.answers_errored} answers — not counted as passes`
                    : "Not run — no API key configured"
                  : `Expected keywords in ${report.summary.answers_run} answers${report.summary.answers_errored ? ` · ${report.summary.answers_errored} errored` : ""}`
              }
            />
            {judge?.status === "run" && (
              <ScoreRing
                percent={Math.round(judge.avg_overall * 10)}
                label="LLM judge"
              explain="An AI examiner marks each answer out of 10"
              accent="pink"
              colors={["#f472b6", "#fb7185"]}
                gradId="ring-grad-judge"
                delay={350}
                sublabel={`Groundedness ${judge.avg_groundedness}/10 · correctness ${judge.avg_correctness}/10 over ${judge.judged} answers (${judge.excluded} excluded)`}
              />
            )}
            <div className="ring-card info-card accent-slate rise" style={{ "--d": "400ms" }}>
              <div className="info-big">{report.summary.total_questions}</div>
              <div className="ring-label">Test questions</div>
              <div className="ring-sub">
                {report.summary.answerable_questions ?? report.summary.total_questions} answerable
                {report.summary.unanswerable_questions
                  ? ` · ${report.summary.unanswerable_questions} unanswerable`
                  : ""}{" "}
                · {report.sample_chunks} chunks · top-{report.top_k} retrieval
                {report.refusal_threshold !== undefined
                  ? ` · refusal threshold ${report.refusal_threshold}`
                  : ""}
              </div>
            </div>
          </div>

          <div className="cache-strip rise" style={{ "--d": "430ms" }}>
            <span>
              <strong className="cache-title">⚡ Semantic cache</strong> — repeat questions answered instantly, no AI call:{" "}
              {cacheStats
                ? `${cacheStats.hits} hits · ${cacheStats.misses} misses` +
                  (cacheStats.hit_rate_percent !== null
                    ? ` · ${cacheStats.hit_rate_percent}% hit rate`
                    : "") +
                  ` · ${cacheStats.api_calls_saved} LLM calls saved`
                : "stats unavailable"}
            </span>
            <button
              className="judge-btn"
              onClick={runJudge}
              disabled={judging}
            >
              {judging ? "Judging…" : "⚖️ Run LLM Judge"}
            </button>
            {judge && judge.status !== "run" && (
              <span className="muted">
                {judge.status === "not_run_no_api_key"
                  ? "Judge not run — no API key configured"
                  : judge.status === "not_run_no_eligible_answers"
                    ? "Judge not run — no eligible answers yet"
                    : `Judge status: ${judge.status}`}
              </span>
            )}
          </div>

          <div className="table-wrap rise" style={{ "--d": "460ms" }}>
            <table className="eval-table">
              <thead>
                <tr>
                  <th>Result</th>
                  <th>Type</th>
                  <th>Question</th>
                  <th>Expected keywords</th>
                  <th>Pages found</th>
                  <th>Top score</th>
                  <th>Answer</th>
                </tr>
              </thead>
              <tbody>
                {report.results.map((r, i) => (
                  <tr
                    key={i}
                    className="rise"
                    style={{ "--d": `${500 + i * 25}ms` }}
                  >
                    <td>
                      <span className={`pill ${r.passed ? "pass" : "fail"}`}>
                        {r.passed ? "✓ Pass" : "✕ Fail"}
                      </span>
                    </td>
                    <td className="muted">
                      {(r.category || "direct").replace("_", "-")}
                    </td>
                    <td>{r.question}</td>
                    <td className="muted">
                      {r.expected_keywords.length
                        ? r.expected_keywords.join(", ")
                        : "— not in document"}
                    </td>
                    <td>{r.retrieved_pages.join(", ") || "—"}</td>
                    <td>
                      {typeof r.top_score === "number"
                        ? r.top_score.toFixed(3)
                        : "—"}
                      {r.rank ? <span className="muted"> · rank {r.rank}</span> : null}
                    </td>
                    <td>
                      {r.answerable === false
                        ? r.correct_refusal
                          ? "refused ✓"
                          : r.answer_status?.startsWith("error")
                            ? "Gemini error"
                            : "did not refuse"
                        : r.answer_score !== null && r.answer_score !== undefined
                          ? `${Math.round(r.answer_score * 100)}%`
                          : r.answer_status?.startsWith("error")
                            ? "Gemini error"
                            : r.refused
                              ? "wrongly refused"
                              : "not run"}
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
