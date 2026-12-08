/** @type {import('next').NextConfig} */
const nextConfig = {
  // The FastAPI backend lives on a separate port during local dev. We
  // proxy /api/* to it so the browser can hit relative URLs and avoid
  // a CORS round trip. Production deployments would put both behind a
  // single reverse proxy and drop the rewrite.
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: "http://127.0.0.1:8000/:path*",
      },
    ];
  },
  reactStrictMode: true,
  // The /web demo lives under /web on the API; we don't proxy it here.
};

export default nextConfig;
