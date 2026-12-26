/** Shapes of the artefacts written by `python -m experiments.export_model`. */

export interface Manifest {
  readonly num_drugs: number;
  readonly embedding_dim: number;
  readonly decoder_parameters: number;
  readonly max_absolute_difference: number;
  readonly embedding_checksum: string;
  readonly drug_order_checksum: string;
  readonly parity_tolerance: number;
}

export interface DrugIndex {
  readonly order: readonly string[];
  readonly names: Readonly<Record<string, string>>;
}

/** Provenance of the exported model's measured performance. */
export interface Evaluation {
  readonly protocol: string;
  readonly negative_sampling: string;
  readonly seed: number;
  readonly test_auroc: number;
  readonly test_average_precision: number;
  readonly validation_auroc: number;
  readonly best_epoch: number;
  readonly num_parameters: number;
  readonly num_training_positives: number;
  readonly label_source: string;
  readonly label_agreement_with_drugbank: number;
  readonly test_ece: number;
  readonly fitted_temperature: number;
  /** Positive rate of the evaluation folds: 0.5, one sampled negative each. */
  readonly evaluation_base_rate: number;
  /** Rate at which possible pairs among these drugs carry a label. */
  readonly observed_base_rate: number;
  readonly num_possible_pairs: number;
  readonly base_rate_note: string;
  readonly drugs_in_training_set: readonly string[];
  readonly inductive_warning: string;
}

export interface Drug {
  readonly id: string;
  readonly name: string;
  /** False when the drug was not in the training label set. */
  readonly inTrainingSet: boolean;
}

export interface Prediction {
  readonly left: Drug;
  readonly right: Drug;
  /** Decoder output passed through a sigmoid. Not a calibrated probability. */
  readonly score: number;
  /** True when either drug sits outside the evaluated population. */
  readonly outsideEvaluatedPopulation: boolean;
}
