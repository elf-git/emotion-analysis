// Where the browser sends API calls.
// Locally NEXT_PUBLIC_API_URL is unset: calls go to /api/... and next.config.mjs proxies them
// to the FastAPI server. In production it is the backend's public URL (an ngrok tunnel to the
// machine running the backend), so long video analyses are not cut off by a proxy time limit.
const API_BASE = (process.env.NEXT_PUBLIC_API_URL || '').replace(/\/+$/, '');

export const apiUrl = (path) => `${API_BASE}${path}`;

// ngrok's free plan answers browser requests with a warning page unless this header is sent.
const TUNNEL_HEADERS = API_BASE ? { 'ngrok-skip-browser-warning': '1' } : {};

export const apiFetch = (path, options = {}) =>
  fetch(apiUrl(path), { ...options, headers: { ...TUNNEL_HEADERS, ...options.headers } });

// A <video src> cannot send headers, so remote clips are fetched and played from a blob URL.
export const apiMediaUrl = async (path) => {
  if (!API_BASE) return path;
  const res = await apiFetch(path);
  if (!res.ok) throw new Error(`Video stream failed with status ${res.status}`);
  return URL.createObjectURL(await res.blob());
};
