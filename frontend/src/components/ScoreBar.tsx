interface ScoreBarProps {
  readonly score: number;
}

/**
 * Shows the score as a bar without naming a risk level.
 *
 * Deliberately no "high risk" or "safe" wording. The model predicts
 * DrugCentral class-level rules, and 59.5% of those pairs are unconfirmed by
 * DrugBank curation, so a score is evidence about a rule set and not about a
 * patient.
 */
export function ScoreBar({ score }: ScoreBarProps): JSX.Element {
  const percent = Math.round(score * 1000) / 10;
  return (
    <div className="score-bar" data-testid="score-bar">
      <div className="score-bar__track">
        <div className="score-bar__fill" style={{ width: `${percent}%` }} />
      </div>
      <span className="score-bar__value" data-testid="score-value">
        {score.toFixed(4)}
      </span>
    </div>
  );
}
