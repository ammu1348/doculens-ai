// LensMark.jsx — the DocuLens logo: a magnifying lens over document lines.
// Pure SVG, so it stays sharp at every size and needs no image file.

export default function LensMark({ size = 40 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      role="img"
      aria-label="DocuLens AI logo"
      className="lens-mark"
    >
      <defs>
        <linearGradient id="lens-ring" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#a78bfa" />
          <stop offset="0.55" stopColor="#818cf8" />
          <stop offset="1" stopColor="#22d3ee" />
        </linearGradient>
        <radialGradient id="lens-glass" cx="0.35" cy="0.3" r="0.9">
          <stop offset="0" stopColor="#ffffff" stopOpacity="0.28" />
          <stop offset="0.5" stopColor="#818cf8" stopOpacity="0.10" />
          <stop offset="1" stopColor="#22d3ee" stopOpacity="0.04" />
        </radialGradient>
      </defs>

      {/* document behind the lens */}
      <rect x="10" y="6" width="34" height="44" rx="5" className="lens-doc" />
      <line x1="17" y1="16" x2="37" y2="16" className="lens-line" />
      <line x1="17" y1="23" x2="37" y2="23" className="lens-line" />
      <line x1="17" y1="30" x2="30" y2="30" className="lens-line" />

      {/* glass */}
      <circle cx="34" cy="34" r="17" fill="url(#lens-glass)" />
      {/* magnified lines inside the glass */}
      <line x1="25" y1="30" x2="43" y2="30" className="lens-line lens-line-hot" />
      <line x1="25" y1="37" x2="39" y2="37" className="lens-line lens-line-hot" />

      {/* ring + handle */}
      <circle
        cx="34"
        cy="34"
        r="17"
        fill="none"
        stroke="url(#lens-ring)"
        strokeWidth="5"
      />
      <line
        x1="46"
        y1="46"
        x2="58"
        y2="58"
        stroke="url(#lens-ring)"
        strokeWidth="7"
        strokeLinecap="round"
      />
      {/* shine */}
      <path
        d="M24 25a13 13 0 0 1 6-4"
        fill="none"
        stroke="#ffffff"
        strokeOpacity="0.75"
        strokeWidth="3"
        strokeLinecap="round"
      />
    </svg>
  );
}
