import path from "node:path";
import { fileURLToPath } from "node:url";

// Pin Turbopack to this app so a stray lockfile higher in the tree (e.g. ~/package-lock.json)
// is not treated as the monorepo root.
const __dirname = path.dirname(fileURLToPath(import.meta.url));

/** @type {import('next').NextConfig} */
const nextConfig = {
  turbopack: {
    root: __dirname,
  },
};

export default nextConfig;
