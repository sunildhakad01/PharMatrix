import type { Artifacts } from './artifacts';
import { embeddingFor } from './artifacts';
import type { WorkerRequest, WorkerResponse } from './protocol';
import type { Drug, Prediction } from './types';

/**
 * Drives the inference worker.
 *
 * Every score shown in the interface comes through here, so this is the only
 * place that turns embeddings into numbers and the only place that can mark a
 * prediction as outside the evaluated population.
 */
export class InferenceEngine {
  private nextId = 0;
  private readonly pending = new Map<
    number,
    { resolve: (scores: Float32Array) => void; reject: (error: Error) => void }
  >();

  constructor(
    private readonly worker: Worker,
    private readonly artifacts: Artifacts,
    private readonly modelUrl: string,
  ) {
    this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const response = event.data;
      const waiting = this.pending.get(response.id);
      if (!waiting) return;
      this.pending.delete(response.id);
      if (response.ok) waiting.resolve(response.scores);
      else waiting.reject(new Error(response.error));
    };
    this.worker.onerror = (event) => {
      const error = new Error(event.message || 'the inference worker failed');
      for (const waiting of this.pending.values()) waiting.reject(error);
      this.pending.clear();
    };
  }

  private run(left: Float32Array, right: Float32Array): Promise<Float32Array> {
    const id = this.nextId++;
    const request: WorkerRequest = {
      id,
      modelUrl: this.modelUrl,
      left,
      right,
      width: this.artifacts.manifest.embedding_dim,
    };
    return new Promise<Float32Array>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage(request);
    });
  }

  private drug(id: string): Drug {
    const trained = new Set(this.artifacts.evaluation.drugs_in_training_set);
    return {
      id,
      name: this.artifacts.drugs.names[id] ?? id,
      inTrainingSet: trained.has(id),
    };
  }

  /** Score one pair. */
  async scorePair(leftId: string, rightId: string): Promise<Prediction> {
    const left = this.drug(leftId);
    const right = this.drug(rightId);
    const scores = await this.run(
      embeddingFor(this.artifacts, leftId),
      embeddingFor(this.artifacts, rightId),
    );
    const score = scores[0];
    if (score === undefined) throw new Error('the decoder returned no score');
    return {
      left,
      right,
      score,
      outsideEvaluatedPopulation: !left.inTrainingSet || !right.inTrainingSet,
    };
  }

  /**
   * Score one drug against every other drug, returning the top candidates.
   *
   * This is the case a lookup table could not serve: the ranking is computed at
   * request time over whichever drug the visitor picked.
   */
  async rankAgainstAll(drugId: string, limit = 25): Promise<readonly Prediction[]> {
    const width = this.artifacts.manifest.embedding_dim;
    const others = this.artifacts.drugs.order.filter((id) => id !== drugId);
    const anchor = embeddingFor(this.artifacts, drugId);

    const left = new Float32Array(others.length * width);
    const right = new Float32Array(others.length * width);
    for (let i = 0; i < others.length; i += 1) {
      left.set(anchor, i * width);
      right.set(embeddingFor(this.artifacts, others[i] as string), i * width);
    }

    const scores = await this.run(left, right);
    const anchorDrug = this.drug(drugId);
    return others
      .map((id, i) => {
        const other = this.drug(id);
        return {
          left: anchorDrug,
          right: other,
          score: scores[i] ?? 0,
          outsideEvaluatedPopulation: !anchorDrug.inTrainingSet || !other.inTrainingSet,
        };
      })
      .sort((a, b) => b.score - a.score)
      .slice(0, limit);
  }

  dispose(): void {
    this.worker.terminate();
    this.pending.clear();
  }
}
