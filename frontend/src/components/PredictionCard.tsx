import type { Evaluation, Prediction } from '../model/types';
import { ScoreBar } from './ScoreBar';

interface PredictionCardProps {
  readonly prediction: Prediction;
  readonly evaluation: Evaluation;
}

export function PredictionCard({ prediction, evaluation }: PredictionCardProps): JSX.Element {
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
        <dt>Labels</dt>
        <dd>
          {evaluation.label_source}; {Math.round(evaluation.label_agreement_with_drugbank * 1000) / 10}%
          confirmed by DrugBank-curated pairs
        </dd>
      </dl>

      <p className="prediction__note">
        The score is the decoder output after a sigmoid. It is not a calibrated probability and it
        predicts a class-level rule, not a verified clinical interaction.
      </p>
    </article>
  );
}
