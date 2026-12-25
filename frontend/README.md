# PharMatrix frontend

React and TypeScript, served as static files from GitHub Pages. There is no
backend: the model runs in the visitor's browser.

## How inference works

The encoder is a relational network over 47,031 nodes and more than a million
edges. It cannot run in a tab and does not need to, because its output for a
known drug is fixed once training ends. So:

- the **encoder** runs offline and its per-drug embeddings ship as
  `embeddings.bin` (1,552 x 64 float32, 397 KB);
- the **decoder** ships as `decoder.onnx` (10,369 parameters) and runs in a Web
  Worker through ONNX Runtime Web.

This is inference, not a lookup. The decoder evaluates whichever pair the
visitor picks, and "rank against all" scores 1,551 pairs at request time. A
precomputed table would need 1,203,576 entries and could still only answer
questions its author had anticipated.

The CPU-only `onnxruntime-web/wasm` entry point is used deliberately: the
default bundle pulls in the 29.5 MB WebGPU runtime against 14.8 MB here, for a
backend a 10,369-parameter network gains nothing from.

## Parity

`tests/e2e/parity.spec.ts` drives the real interface and checks every score
against `tests/fixtures/parity.json`, which Python produced from the same
`decoder.onnx` and `embeddings.bin` the page downloads. Agreement is within
1e-4. If the browser and Python disagreed, every published metric would describe
a different model from the one visitors run.

Regenerate the fixture whenever the model is re-exported:

```bash
python -m experiments.export_model --data-root <dir> --output frontend/public/model
python -m experiments.parity_fixture
```

## Commands

```bash
npm install
npm run dev
npm run build
npm test
npm run e2e
```

`npm run e2e` needs a Chromium binary; set `PLAYWRIGHT_CHROMIUM_PATH` if it is
not at `/opt/pw-browsers/chromium`.

## Base path

The build defaults to the domain root. GitHub Pages serves the site under
`/<repo>/`, so deployment sets `VITE_BASE=/PharMatrix/`.

`VITE_BASE` is read by `vite preview` as well as by `vite build`. When running
the e2e suite against a non-root build, set both, or the preview server will
serve the root path while the tests request `/PharMatrix/`:

```bash
VITE_BASE=/PharMatrix/ E2E_BASE_URL=http://127.0.0.1:4173/PharMatrix/ npm run e2e
```

Because the path is a variable rather than a constant, moving to a host that
serves from the root is a configuration change, not a rewrite.
