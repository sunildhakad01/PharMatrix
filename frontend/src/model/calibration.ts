/**
 * Re-express a score under the rate at which pairs actually carry labels.
 *
 * The model is trained and evaluated against one sampled negative per positive,
 * so a score is a probability under 50% prevalence. Among the labelled drugs,
 * only about 4.87% of possible pairs carry a label. Showing the raw score alone
 * invites reading 0.90 as near-certainty when it corresponds to roughly one in
 * three.
 *
 * The correction is a constant shift in log odds, which cannot reorder anything:
 * the ranked list is identical either way.
 */
export function adjustBaseRate(
  score: number,
  fittedRate: number,
  targetRate: number,
): number {
  const epsilon = 1e-7;
  const clamped = Math.min(Math.max(score, epsilon), 1 - epsilon);
  const logit = Math.log(clamped / (1 - clamped));
  const shift =
    Math.log(targetRate / (1 - targetRate)) - Math.log(fittedRate / (1 - fittedRate));
  return 1 / (1 + Math.exp(-(logit + shift)));
}
