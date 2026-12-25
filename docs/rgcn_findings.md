# R-GCN findings

Relational graph network over the licensed Hetionet subgraph, trained on
DrugCentral class-expanded labels. Three seeds, AUROC as mean ± standard
deviation, same protocols, samplers and seeds as `docs/baseline_findings.md`.
Figures are read from `reports/rgcn_results.json` and
`reports/rgcn_no_embedding.json`.

## Against the baselines

| Protocol | Negatives | R-GCN | Best baseline | Difference |
| --- | --- | --- | --- | --- |
| Random pair | Uniform | **0.9767 ± 0.0053** | 0.9659 (random forest) | +0.0107 |
| Random pair | Degree-aware | **0.9621 ± 0.0017** | 0.9343 (random forest) | +0.0278 |
| Drug-disjoint | Uniform | 0.7035 ± 0.0317 | 0.7636 (random forest) | −0.0601 |
| Drug-disjoint | Degree-aware | 0.5767 ± 0.0214 | 0.5492 (molecular similarity) | +0.0276 |

The transductive result is a genuine improvement. Under degree-aware negatives,
where the popularity shortcut is largely removed, the R-GCN gains 0.028 AUROC
over the strongest feature baseline, and it is the only model that improves on
the harder sampler rather than collapsing toward it.

**The drug-disjoint rows are not a trained model's performance.** See below.

## The inductive setting: training actively hurts

Early stopping selected **epoch 0 or 1** in every drug-disjoint run, across both
samplers, all three seeds, and both with and without the learned embedding. The
reported drug-disjoint numbers are therefore those of a model at or near
initialisation. They should not be read as what a converged model achieves.

The curve shows why. Drug-disjoint, degree-aware negatives, no embedding, seed 0:

| Epoch | Train loss | Validation AUROC |
| --- | --- | --- |
| 0 | 0.6967 | 0.5771 |
| 1 | 0.6927 | **0.6380** |
| 2 | 0.6885 | 0.6234 |
| 4 | 0.6680 | 0.5039 |
| 8 | 0.6103 | 0.4799 |
| 12 | 0.5763 | 0.4151 |
| 15 | 0.5568 | 0.3908 |

Training loss falls steadily and monotonically. Validation AUROC peaks at epoch
1 and then declines past chance to 0.39. The model is not failing to learn: it
is learning something that is *inverted* in the held-out drug population. Every
gradient step that improves the fit on drugs it has seen makes its ranking on
drugs it has not seen worse.

This is the central negative result of the project so far, and it is a stronger
statement than "inductive generalisation is hard". It says that on this
graph-and-label combination the learnable signal is specific to the drugs in
training, and that more training is actively counterproductive for new drugs.
Any inductive claim PharMatrix makes must therefore clear not just a chance
baseline but this: that training the model at all made it worse.

One consequence for reporting: a paper that trained to convergence and reported
only final test AUROC on an inductive split would report something near 0.39 —
below chance — or, if it early-stopped without saying so, would report an
untrained network's score as a trained one's.

## The learned embedding is 96% of the parameters and buys almost nothing

| Protocol | Negatives | With embedding | Without | Difference |
| --- | --- | --- | --- | --- |
| Random pair | Uniform | 0.9767 ± 0.0053 | 0.9745 ± 0.0039 | −0.0022 |
| Random pair | Degree-aware | 0.9621 ± 0.0017 | 0.9503 ± 0.0011 | −0.0118 |
| Drug-disjoint | Uniform | 0.7035 ± 0.0317 | 0.6179 ± 0.1438 | −0.0856 |
| Drug-disjoint | Degree-aware | 0.5767 ± 0.0214 | 0.6055 ± 0.0140 | +0.0288 |

Removing the per-node embedding table drops the model from **1,578,529 to
55,105 parameters**, a 96.5% reduction, and costs 0.012 AUROC in the transductive
setting that matters most. The table is almost all of the model's size and
almost none of its accuracy.

I had expected removing it to fix the inductive collapse, on the reasoning that a
learned row cannot transfer to a drug held out of training. It did not: epoch 0
was still selected. The hypothesis was wrong, and the collapse has some other
cause that the present experiments do not identify. The embedding ablation does
change the inductive numbers — degree-aware improves by 0.029, uniform worsens
by 0.086 with a very wide spread (±0.1438) — but since both are
near-initialisation models, those differences describe initialisation, not
learning.

The 55k-parameter model is nonetheless the better candidate for export: it is
28× smaller at nearly equal transductive accuracy.

## Limitations

- Labels are class-level DrugCentral rules, 40.5% confirmed against
  DrugBank-curated pairs, so absolute numbers describe prediction of those rules.
- The lightweight profile trains on 11 compound-centric relations, not all 17
  licensed ones. Which relations matter is an open ablation.
- Three seeds vary split and sampler, not the label set.
- No hyperparameter search has been run; the transductive comparison may
  therefore understate both the baselines and this model.
- The inductive collapse is reported, not explained. Identifying its mechanism is
  the next experiment, not a settled result.
