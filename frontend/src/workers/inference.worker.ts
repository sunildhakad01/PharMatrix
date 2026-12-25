/// <reference lib="webworker" />
/**
 * Runs the decoder off the main thread.
 *
 * Scoring one drug against all 1,551 others is a single batched call, but the
 * wasm work still blocks whatever thread it runs on, so it runs here and the
 * interface stays responsive.
 */
// The CPU-only entry point. The default export bundles the WebGPU (jsep)
// runtime, which is 29.5 MB of wasm against 14.8 MB here, for a backend this
// decoder never uses: a 10,369-parameter network gains nothing from the GPU and
// every visitor would pay the download.
import * as ort from 'onnxruntime-web/wasm';

import type { WorkerRequest, WorkerResponse } from '../model/protocol';

let session: ort.InferenceSession | null = null;

async function ensureSession(modelUrl: string): Promise<ort.InferenceSession> {
  if (session) return session;
  session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return session;
}

async function score(
  modelUrl: string,
  left: Float32Array,
  right: Float32Array,
  width: number,
): Promise<Float32Array> {
  const active = await ensureSession(modelUrl);
  const pairs = left.length / width;
  const feeds = {
    left: new ort.Tensor('float32', left, [pairs, width]),
    right: new ort.Tensor('float32', right, [pairs, width]),
  };
  const output = await active.run(feeds);
  const logit = output['logit'];
  if (!logit) {
    throw new Error('the decoder returned no "logit" output');
  }
  const logits = logit.data as Float32Array;
  // Sigmoid here rather than in the graph, so the exported model stays a pure
  // logit producer and Python-to-browser parity is checked on the raw value.
  const scores = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i += 1) {
    scores[i] = 1 / (1 + Math.exp(-(logits[i] as number)));
  }
  return scores;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const request = event.data;
  try {
    const scores = await score(request.modelUrl, request.left, request.right, request.width);
    const response: WorkerResponse = { id: request.id, ok: true, scores };
    (self as DedicatedWorkerGlobalScope).postMessage(response, [scores.buffer]);
  } catch (error) {
    const response: WorkerResponse = {
      id: request.id,
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    };
    (self as DedicatedWorkerGlobalScope).postMessage(response);
  }
};
