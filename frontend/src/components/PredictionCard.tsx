import { adjustBaseRate } from '../model/calibration';
import type { SharedNeighbour } from '../model/evidence';
import type { Evaluation, Prediction } from '../model/types';
import { EvidencePanel } from './EvidencePanel';
import { ScoreBar } from './ScoreBar';

interface PredictionCardProps {
  readonly prediction: Prediction;
  readonly evaluation: Evaluation;
  /** Null while the evidence tables are loading, or if they failed to load. */
  readonly shared: readonly SharedNeighbour[] | null;
  /** Spearman of evidence weight against model score; null if unmeasured. */
  readonly correlation: number | null;
}

export function PredictionCard({
  prediction,
  evaluation,
  shared,
  correlation,
}: PredictionCardProps): JSX.Element {
  const adjusted = adjustBaseRate(
    prediction.score,
    evaluation.evaluation_base_rate,
    evaluation.observed_base_rate,
  );
  const observedPercent = (evaluation.observed_base_rate * 100).toFixed(2);

  return (
    <article
      className="prediction"
      data-testid="prediction"
      // Identifies which pair this card is showing, so a reader (or a test)
      // can tell a freshly rendered score from a stale one.
      data-pair={`${prediction.left.id}|${prediction.right.id}`}
    >
      <h3 className="prediction__pair">
        {prediction.left.name} <span aria-hidden="true">+</span> {prediction.right.name}
      </h3>
      <ScoreBar score={prediction.score} />

      {prediction.outsideEvaluatedPopulation ? (
        <p className="prediction__warning" data-testid="outside-population">
          At least one of these drugs was not in the training label set. The drug-disjoint
          evaluation found no reliable generalisation to such drugs, so this score is not
          supported by any measurement.
        </p>
      ) : null}

      <p className="prediction__baserate" data-testid="base-rate">
        The model is trained against one sampled non-pair per pair, so this score
        is a probability under 50% prevalence. Only {observedPercent}% of the{' '}
        {evaluation.num_possible_pairs.toLocaleString()} possible pairs among these
        drugs carry a label. At that rate this score corresponds to about{' '}
        <strong data-testid="adjusted-score">{(adjusted * 100).toFixed(1)}%</strong>.
      </p>

      {shared && correlation !== null ? (
        <EvidencePanel shared={shared} correlation={correlation} />
      ) : null}

      <dl className="prediction__provenance">
        <dt>Model</dt>
        <dd>
          R-GCN over Hetionet, {evaluation.num_parameters.toLocaleString()} parameters
        </dd>
        <dt>Measured on</dt>
        <dd>
          {evaluation.protocol.replace('_', ' ')} split, {evaluation.negative_sampling.replace('_', '-')}{' '}
          negatives
        </dd>
        <dt>Held-out AUROC</dt>
        <dd data-testid="evaluation-auroc">{evaluation.test_auroc.toFixed(4)}</dd>
        <dt>Calibration</dt>
        <dd>
          expected calibration error {evaluation.test_ece.toFixed(4)}, fitted temperature{' '}
          {evaluation.fitted_temperature.toFixed(3)}
        </dd>
        <dt>Labels</dt>
        <dd>
          {evaluation.label_source}; {Math.round(evaluation.label_agreement_with_drugbank * 1000) / 10}%
          confirmed by DrugBank-curated pairs
        </dd>
      </dl>

      <p className="prediction__note">
        The score is the decoder output after a sigmoid. It is well calibrated against the
        sampled distribution it was measured on, which is not the same as a probability that
        this pair interacts — see the note above. It predicts a DrugCentral class-level rule,
        not a verified clinical interaction.
      </p>
    </article>
  );
}
