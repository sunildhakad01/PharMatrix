# Explainability: what the graph can and cannot tell you

## Summary

PharMatrix retrieves **graph evidence** for a drug pair — the entities both
drugs connect to, and by which relations — and deliberately does **not** call it
an explanation of the model.

That is not modesty. It is measured. On held-out pairs, evidence weight
correlates with the model's score at **Spearman 0.076**, and evidence weight used
on its own as a classifier reaches **AUROC 0.535** against the model's 0.9512.
The shared mechanistic structure a reader would naturally take as "why" accounts
for almost none of the model's ranking.

Anything presenting these paths as the model's reasoning would be telling a
plausible story next to a prediction it does not account for.

## What was measured

`experiments.explain_audit`, seed 0, random-pair split with degree-aware
negatives, 3,372 held-out pairs.

| Quantity | Value |
| --- | --- |
| Pairs with any shared-neighbour evidence | 3,126 of 3,372 (92.7%) |
| Spearman, evidence weight vs model score | **0.076** (p = 9.7e-06) |
| Spearman, restricted to pairs with evidence | 0.044 |
| AUROC, evidence weight alone | **0.535** |
| AUROC, evidence weight where evidence exists | 0.522 |
| AUROC, the model | 0.9512 |

**The p-value is not the story.** At n = 3,372 a correlation of 0.076 is
statistically distinguishable from zero while being substantively negligible: it
explains about 0.6% of rank variance. Reporting significance without effect size
here would be a way of dressing up a null result as a positive one.

## How the evidence is built

For a pair, every entity both drugs connect to by a non-inverse, informative
relation — genes, side effects, pharmacologic classes, pathways. Each is weighted
**1 / log(degree + 1)**, the Adamic-Adar form, so a gene shared with two drugs
outranks a hub shared with eight hundred. Given that degree alone reaches 0.9229
AUROC on this data, leaving shared hubs unweighted would simply reproduce the
popularity shortcut under a new name.

Two exclusions matter:

- **The interaction relation is never evidence.** A shared interaction partner is
  the label leaking back as explanation.
- **The evidence index is built from the graph *without* training interaction
  edges.** Using the augmented graph would let training labels reappear as
  mechanism.

## Why the correlation might be so low

Stated as candidates, not conclusions:

1. **The model may be using degree and feature similarity, not mechanism.** The
   baselines already showed a 0.9229 degree-only AUROC. If the model's ranking is
   substantially a popularity and chemistry signal, evidence weighted *against*
   popularity would be expected to decorrelate from it — which is what is seen.
2. **Two-hop sharing may be the wrong granularity.** The encoder aggregates over
   a multi-hop neighbourhood with learned relation weights; an unweighted count
   of shared neighbours is a different object.
3. **The labels are class-level rules.** Only 40.5% are confirmed by
   DrugBank-curated pairs, so a chunk of positives are pharmacological-class
   co-membership, which need not produce shared graph neighbours at all.

Distinguishing these requires an attribution method that interrogates the model
rather than the graph, which is not implemented here.

## What the evidence is still good for

A reader can check a retrieved path against the literature. "Both drugs bind
CYP2D6" is checkable; a score of 0.91 is not. A prediction with a plausible,
verifiable mechanism is a better candidate for follow-up than one without — and
that holds even though the mechanism does not explain the score.

The interface presents it on those terms, and states the 0.076 figure rather
than hiding it.

## Two bugs worth recording

The first implementation keyed each drug's neighbourhood by node slot alone.
Node indices in this graph are **per kind**, so Gene slot 0 and Side Effect slot
0 are different entities that both index as 0, and one silently overwrote the
other — drugs lost real neighbours from their evidence. A test comparing a
fixture where a gene and a side effect shared an index caught it. The key is now
`(kind, slot)`.

The second shipped, briefly, and is the more instructive. The evidence table was
built over the 833 drugs that carry labels, while the browser looks a drug up by
its position in `drugs.json`, which lists all 1,552 Hetionet compounds. The
indices disagreed, so every panel reported some other drug's neighbours — and
because a wrong neighbour list looks exactly like a right one, nothing appeared
broken. It surfaced only because a screenshot claimed aspirin and apixaban share
nothing, which is false: they share CYP2C8 (Entrez 1558) and several
bleeding-related side effects, among them haematemesis, melaena and
gastrointestinal haemorrhage.

The embeddings loader already guards against precisely this, with a comment
saying that a mismatched drug order would score every pair wrongly while looking
fine. The guard was not reproduced for evidence. It is now, in both places: the
export is built over `drugs.json`'s order, and the reader refuses a table whose
drug count disagrees with the order it was handed.

The first version of the end-to-end test passed throughout, because it checked
the wording of the caveat and not whether the evidence was right. It now asserts
that a pair known to share biology shows some.

## Not done

- **No model-interrogating attribution.** Gradient, occlusion and relation-
  ablation methods would say what the model uses; shared neighbours do not.
- **No path lengths beyond two.** Longer metapaths are where mechanism often
  lives, and are not enumerated.
- **No claim that high-weight evidence means a real interaction.** It means the
  two drugs share something uncommon in a knowledge graph with substantial
  missingness.
