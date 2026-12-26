/**
 * Shared-neighbour evidence for a drug pair.
 *
 * This is NOT an explanation of the model's score. On held-out pairs, evidence
 * weight correlates with the score at Spearman 0.076 and reaches AUROC 0.535 on
 * its own against the model's 0.9512 — see docs/explainability_findings.md. It
 * is biology a reader can check, shown next to a prediction it does not
 * account for, and the interface says exactly that.
 */

export interface EvidenceHeader {
  readonly num_drugs: number;
  readonly num_entries: number;
  readonly relations: readonly string[];
  /** Measured by experiments.explain_audit; null if it was not available. */
  readonly spearman_vs_model: number | null;
  readonly neighbours: readonly { kind: string; name: string; degree: number }[];
}

export interface SharedNeighbour {
  readonly kind: string;
  readonly name: string;
  readonly degree: number;
  readonly leftRelation: string;
  readonly rightRelation: string;
  readonly weight: number;
}

export class EvidenceTable {
  private readonly offsets: Uint32Array;
  private readonly neighbours: Uint32Array;
  private readonly relations: Uint8Array;

  constructor(
    private readonly header: EvidenceHeader,
    private readonly order: readonly string[],
    blob: ArrayBuffer,
  ) {
    // Same guard as the embeddings loader, and for the same reason: a table
    // built over a different drug list still indexes cleanly and silently
    // reports another drug's neighbours.
    if (header.num_drugs !== order.length) {
      throw new Error(
        `evidence.json covers ${header.num_drugs} drugs but the drug order has ${order.length}`,
      );
    }
    const drugs = header.num_drugs;
    const entries = header.num_entries;
    const expected = (drugs + 1) * 4 + entries * 4 + entries;
    if (blob.byteLength !== expected) {
      throw new Error(`evidence.bin is ${blob.byteLength} bytes, expected ${expected}`);
    }
    this.offsets = new Uint32Array(blob, 0, drugs + 1);
    this.neighbours = new Uint32Array(blob, (drugs + 1) * 4, entries);
    this.relations = new Uint8Array(blob, (drugs + 1) * 4 + entries * 4, entries);
  }

  /**
   * Entities both drugs connect to, most informative first.
   *
   * Each drug's neighbour ids are ascending, so this is a two-pointer merge
   * rather than a set build: the lists run to hundreds of entries and this runs
   * on every prediction.
   */
  get spearmanVsModel(): number | null {
    return this.header.spearman_vs_model;
  }

  shared(left: string, right: string, limit = 6): SharedNeighbour[] {
    const a = this.order.indexOf(left);
    const b = this.order.indexOf(right);
    if (a < 0 || b < 0) return [];

    const found: SharedNeighbour[] = [];
    let i = this.offsets[a] ?? 0;
    let j = this.offsets[b] ?? 0;
    const endA = this.offsets[a + 1] ?? 0;
    const endB = this.offsets[b + 1] ?? 0;

    while (i < endA && j < endB) {
      const left_id = this.neighbours[i] ?? 0;
      const right_id = this.neighbours[j] ?? 0;
      if (left_id < right_id) {
        i += 1;
      } else if (left_id > right_id) {
        j += 1;
      } else {
        const entry = this.header.neighbours[left_id];
        if (entry) {
          // Adamic-Adar: a neighbour shared with two drugs tells you far more
          // than a hub shared with eight hundred, and degree is already the
          // dominant shortcut on this data.
          const weight = entry.degree > 1 ? 1 / Math.log(entry.degree + 1) : 1;
          found.push({
            kind: entry.kind,
            name: entry.name,
            degree: entry.degree,
            leftRelation: this.header.relations[this.relations[i] ?? 0] ?? '',
            rightRelation: this.header.relations[this.relations[j] ?? 0] ?? '',
            weight,
          });
        }
        i += 1;
        j += 1;
      }
    }

    found.sort((x, y) => y.weight - x.weight || x.name.localeCompare(y.name));
    return found.slice(0, limit);
  }
}

export async function loadEvidence(
  baseUrl: string,
  order: readonly string[],
  signal?: AbortSignal,
): Promise<EvidenceTable> {
  const base = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const init = signal ? { signal } : {};
  const [headerResponse, blobResponse] = await Promise.all([
    fetch(`${base}evidence.json`, init),
    fetch(`${base}evidence.bin`, init),
  ]);
  if (!headerResponse.ok) throw new Error(`evidence.json returned ${headerResponse.status}`);
  if (!blobResponse.ok) throw new Error(`evidence.bin returned ${blobResponse.status}`);
  const header = (await headerResponse.json()) as EvidenceHeader;
  return new EvidenceTable(header, order, await blobResponse.arrayBuffer());
}
