// Where the browser sends API calls.
// Locally NEXT_PUBLIC_API_URL is unset: calls go to /api/... and next.config.mjs proxies them
// to the FastAPI server. In production it is the backend's own URL (the Hugging Face Space),
// so long video analyses are not cut off by a hosting proxy's time limit.
const API_BASE = (process.env.NEXT_PUBLIC_API_URL || '').replace(/\/+$/, '');

export const apiUrl = (path) => `${API_BASE}${path}`;
