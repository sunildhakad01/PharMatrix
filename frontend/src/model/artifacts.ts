import type { DrugIndex, Evaluation, Manifest } from './types';

/**
 * Fetch and validate the exported artefacts.
 *
 * The checks are not ceremony. If the embedding file and the drug order came
 * from different exports, every score shown would be for the wrong drug, and
 * nothing in the interface would look wrong.
 */
export interface Artifacts {
  readonly manifest: Manifest;
  readonly drugs: DrugIndex;
  readonly evaluation: Evaluation;
  readonly embeddings: Float32Array;
}

async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, signal ? { signal } : {});
  if (!response.ok) {
    throw new Error(`${url} returned ${response.status} ${response.statusText}`);
  }
  return (await response.json()) as T;
}

export async function loadArtifacts(baseUrl: string, signal?: AbortSignal): Promise<Artifacts> {
  const base = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const [manifest, drugs, evaluation] = await Promise.all([
    fetchJson<Manifest>(`${base}manifest.json`, signal),
    fetchJson<DrugIndex>(`${base}drugs.json`, signal),
    fetchJson<Evaluation>(`${base}evaluation.json`, signal),
  ]);

  const response = await fetch(`${base}embeddings.bin`, signal ? { signal } : {});
  if (!response.ok) {
    throw new Error(`${base}embeddings.bin returned ${response.status}`);
  }
  const embeddings = new Float32Array(await response.arrayBuffer());

  const expected = manifest.num_drugs * manifest.embedding_dim;
  if (embeddings.length !== expected) {
    throw new Error(
      `embeddings.bin holds ${embeddings.length} floats but the manifest declares ` +
        `${manifest.num_drugs} drugs x ${manifest.embedding_dim} dimensions = ${expected}. ` +
        'The artefacts are from different exports and must not be used.',
    );
  }
  if (drugs.order.length !== manifest.num_drugs) {
    throw new Error(
      `drugs.json lists ${drugs.order.length} drugs but the manifest declares ${manifest.num_drugs}.`,
    );
  }

  return { manifest, drugs, evaluation, embeddings };
}

/** The embedding row for a drug, as a copy the worker can transfer. */
export function embeddingFor(
  artifacts: Pick<Artifacts, 'embeddings' | 'manifest' | 'drugs'>,
  drugId: string,
): Float32Array {
  const index = artifacts.drugs.order.indexOf(drugId);
  if (index < 0) {
    throw new Error(`${drugId} is not in the exported drug set`);
  }
  const width = artifacts.manifest.embedding_dim;
  const start = index * width;
  return artifacts.embeddings.slice(start, start + width);
}
