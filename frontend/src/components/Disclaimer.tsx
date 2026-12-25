/**
 * The disclaimer is not dismissible and is rendered before any prediction.
 * A visitor must not be able to reach a score without having passed it.
 */
export function Disclaimer(): JSX.Element {
  return (
    <aside className="disclaimer" role="note" data-testid="disclaimer">
      <strong>PharMatrix is an experimental biomedical research platform.</strong> Its predictions
      represent computational hypotheses and are not medical advice, verified clinical interaction
      assessments or recommendations for medication use.
    </aside>
  );
}
