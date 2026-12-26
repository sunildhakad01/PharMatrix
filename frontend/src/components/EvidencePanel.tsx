import type { SharedNeighbour } from '../model/evidence';

interface EvidencePanelProps {
  readonly shared: readonly SharedNeighbour[];
  /** Spearman correlation between evidence weight and model score. */
  readonly correlation: number;
}

/**
 * Shared biology for a pair, framed as what it is.
 *
 * The heading deliberately does not say "why" or "because". The audit measured
 * this evidence against the model's own ranking and found almost no
 * relationship, so a panel implying otherwise would be the exact overclaim the
 * measurement rules out.
 */
export function EvidencePanel({ shared, correlation }: EvidencePanelProps): JSX.Element {
  return (
    <section className="evidence" data-testid="evidence">
      <h4 className="evidence__heading">What these two drugs share in the knowledge graph</h4>
      <p className="evidence__caveat" data-testid="evidence-caveat">
        This is not why the model gave its score. Across held-out pairs, how much two drugs
        share tracks the model&rsquo;s ranking at a Spearman correlation of{' '}
        {correlation.toFixed(3)} &mdash; close to none. It is biology you can look up, shown
        beside a prediction it does not account for.
      </p>
      {shared.length === 0 ? (
        <p className="evidence__empty" data-testid="evidence-empty">
          These two drugs share nothing in the graph. That is an absence of recorded
          connections, not evidence that they do not interact.
        </p>
      ) : (
        <ul className="evidence__list">
          {shared.map((item) => (
            <li key={`${item.kind}:${item.name}`} className="evidence__item">
              <span className="evidence__name">{item.name}</span>
              <span className="evidence__kind">{item.kind}</span>
              <span className="evidence__degree">
                shared with {item.degree} {item.degree === 1 ? 'drug' : 'drugs'}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
