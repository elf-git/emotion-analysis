// Local development proxies /api/* to the FastAPI server. In production the browser calls
// the backend directly through NEXT_PUBLIC_API_URL (see app/lib/api.js).
const BACKEND_URL = (process.env.BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

/** @type {import('next').NextConfig} */
const nextConfig = {
  // Hide the Next.js dev-mode badge in the corner of the page (production never shows it)
  devIndicators: false,
  // Video analysis takes longer than the 30 second default proxy limit
  experimental: {
    proxyTimeout: 600000,
  },
  async rewrites() {
    return [
      {
        source: '/api/:path*',
        destination: `${BACKEND_URL}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
