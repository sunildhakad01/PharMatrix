import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// base must match the GitHub Pages path. The repository is served at
// /PharMatrix/, so an absolute '/assets/...' URL would 404 there.
export default defineConfig({
  base: process.env.VITE_BASE ?? '/PharMatrix/',
  plugins: [react()],
  build: { target: 'es2022', sourcemap: true },
  // onnxruntime-web ships prebuilt wasm; excluding it from dep optimisation
  // keeps the worker's dynamic wasm fetch working in dev.
  optimizeDeps: { exclude: ['onnxruntime-web'] },
});
