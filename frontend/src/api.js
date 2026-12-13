// api.js — one small helper for every backend call.
// VITE_API_URL comes from frontend/.env (local) or Vercel settings (live).
// If it is not set, we talk to the local backend on port 8000.

export const API_URL = (
  import.meta.env.VITE_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

export async function api(path, options = {}) {
  const response = await fetch(`${API_URL}${path}`, options);
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok) {
    // FastAPI errors come as { detail: "..." } or { detail: { message, sources } }
    const detail = data?.detail;
    const message =
      (typeof detail === "string" && detail) ||
      detail?.message ||
      `Request failed (HTTP ${response.status}). Is the backend running?`;
    const error = new Error(message);
    // /ask can fail (e.g. no API key) but still return the retrieved sources.
    error.sources = detail?.sources || [];
    throw error;
  }
  return data;
}
