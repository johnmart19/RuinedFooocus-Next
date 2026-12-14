import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "node:path";

const host = process.env.TAURI_DEV_HOST;

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },
  clearScreen: false,
  build: {
    // Two chunks are large and load only when a 3D result is shown: three.js
    // (~660 kB) and Spark, the Gaussian splat renderer with its WebAssembly
    // (~2.7 MB). The app's own chunks stay under 400 kB.
    chunkSizeWarningLimit: 2800,
  },
  server: {
    port: 5173,
    strictPort: true,
    host: host || false,
    hmr: host
      ? {
          protocol: "ws",
          host,
          port: 5174,
        }
      : undefined,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:7860",
        changeOrigin: true,
        ws: true,
      },
      "/v1": {
        target: "http://127.0.0.1:7860",
        changeOrigin: true,
      },
      "/last_image": {
        target: "http://127.0.0.1:7860",
        changeOrigin: true,
      },
      "/gallery": {
        target: "http://127.0.0.1:7860",
        changeOrigin: true,
      },
    },
  },
});
