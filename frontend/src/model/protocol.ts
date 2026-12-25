/** Messages exchanged with the inference worker. */

export interface WorkerRequest {
  readonly id: number;
  readonly modelUrl: string;
  /** Concatenated left embeddings, pairs x width. */
  readonly left: Float32Array;
  readonly right: Float32Array;
  readonly width: number;
}

export type WorkerResponse =
  | { readonly id: number; readonly ok: true; readonly scores: Float32Array }
  | { readonly id: number; readonly ok: false; readonly error: string };
