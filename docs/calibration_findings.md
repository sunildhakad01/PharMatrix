# Calibration findings

Does a score of 0.9 mean anything? Three seeds, random-pair split, degree-aware
negatives. The temperature is fitted on validation and every number below is
measured on test. Figures are read from `reports/calibration.json`.

## The model is already calibrated — against the wrong base rate

| | ECE | Brier | Reliability | Resolution |
| --- | --- | --- | --- | --- |
| Uncalibrated | 0.0285 ± 0.0077 | 0.0881 | 0.00188 | 0.1630 |
| Temperature-scaled | 0.0278 ± 0.0066 | 0.0880 | 0.00186 | 0.1633 |

Fitted temperature: **1.099 ± 0.080**.

Temperature scaling buys 0.0007 ECE. That is nothing, and the honest conclusion
is that **this model does not need calibrating**: a temperature of 1.1 is
within noise of 1.0, and the reliability term of the Brier decomposition is
already 0.0019 against a resolution of 0.163 — almost all of the Brier score is
useful discrimination rather than miscalibration.

The machinery is kept anyway, because "we checked and it was already calibrated"
is a measurement, while "we did not check" is an assumption. AUROC was identical
before and after to four decimals in all three seeds, which is the ranking
invariance of temperature scaling showing up empirically rather than only in a
unit test.

## The number that actually misleads

The evaluation folds carry one sampled negative per positive, so their base rate
is 50% by construction. Real pairs are nothing like that: among 833 drugs there
are **346,528 possible pairs and 16,864 carry a label — 4.87%**.

A score calibrated against a 50% base rate is therefore P(positive | balanced
sampling), not P(this pair interacts). Correcting the prior gives:

| Score shown by the model | Probability at the 4.87% rate |
| --- | --- |
| 0.50 | 4.9% |
| 0.70 | 10.7% |
| 0.90 | **31.5%** |
| 0.95 | **49.3%** |
| 0.99 | 83.5% |
| 0.999 | 98.1% |

So a pair the model scores 0.90 — which reads as near-certain — corresponds to
roughly a one-in-three chance of carrying a DrugCentral class-level label. A
score of 0.95 is a coin flip. **This is the single most misleading thing the
interface could present**, and it is not a flaw in the model: the model is
answering the question it was trained on. It is a flaw in reading a
balanced-sampling probability as a population probability.

Every published AUROC in the drug-interaction literature that uses 1:1 negative
sampling has this property. It is rarely stated.

## Caveats on the correction

The prior shift assumes the score distribution within each class is unchanged by
the sampling. That is not exactly true here: negatives are drawn degree-aware
rather than uniformly, so they are not a random sample of unobserved pairs. The
adjusted column is an estimate and is reported next to the raw score, never in
place of it.

Two further limits, both already recorded elsewhere and both pushing the same
way:

- Negatives are *unobserved* pairs, not verified non-interactions, so a
  confident positive the label set calls wrong may simply be undocumented.
- Labels are DrugCentral class-level rules with 40.5% agreement against
  DrugBank-curated pairs, so the thing being predicted is itself noisy.

The 4.87% figure is also specific to the 833 drugs that carry labels. It is not
an estimate of how often arbitrary drug pairs interact.
