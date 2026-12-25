import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Vercel serves the site at the domain root, so '/' is the default. A project
// hosted under a path (GitHub Pages serves /<repo>/) must set VITE_BASE, or
// every absolute '/assets/...' URL would 404.
export default defineConfig({
  base: process.env.VITE_BASE || '/',
  plugins: [react()],
  build: { target: 'es2022', sourcemap: true },
  // onnxruntime-web ships prebuilt wasm; excluding it from dep optimisation
  // keeps the worker's dynamic wasm fetch working in dev.
  optimizeDeps: { exclude: ['onnxruntime-web'] },
});
