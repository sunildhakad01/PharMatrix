# Research context and literature review

## How this was assembled, and what that limits

Every work cited here was looked up and its bibliographic details confirmed
before being written down. Nothing is cited from memory, because a plausible
citation that does not exist is worse than no citation.

Two limits follow from how it was done, and they bound what this document can
claim. First, the bibliographic APIs (OpenAlex, Crossref, Semantic Scholar,
arXiv) are blocked by this environment's network policy, so verification went
through web search against publisher and PMC pages. Second, for most of these
works what was read was the abstract, the publisher record and summary pages —
not the full text. Claims below are therefore stated at the resolution those
sources support, and specific numbers from other people's papers are attributed
rather than asserted. Where a paper is used to support a methodological
position, that position is one its abstract states.

A reader checking this review should treat the reference list as verified and
the characterisations as paraphrase.

## The question this project sits inside

Drug-drug interaction prediction is usually posed as link prediction over a
biomedical graph: represent drugs, proteins, diseases and side effects as nodes,
represent known relationships as typed edges, and ask which drug-drug edges are
missing. The appeal is that mechanism is encoded structurally — two drugs
metabolised by the same enzyme are two hops apart — so a model can in principle
recover interactions that no single data source records.

PharMatrix takes that framing and tests it honestly rather than demonstrating
it. The measurements that follow are in `docs/baseline_findings.md`,
`docs/rgcn_findings.md` and `docs/calibration_findings.md`.

## The graph

**Himmelstein et al. (2017)** built Hetionet, integrating 29 public resources
into a heterogeneous network of 47,031 nodes across 11 types and roughly 2.25
million edges across 24 types, and used it to score 209,168 compound-disease
pairs for repurposing. Loading the published v1.0 archive reproduces 47,031
nodes and 2,250,197 edges exactly, which is a useful check that the artefact
matches the paper.

Two things that matter for this project are not visible from the paper's
headline description. Hetionet contains **no drug-drug interaction edge type** —
the only compound-compound relation is `resembles`, which is chemical similarity
— so interaction labels must come from elsewhere. And although the project is
described as openly licensed, its nodes carry **per-element licences**: Compound
nodes are CC BY-NC 4.0 (from DrugBank) and Side Effect nodes CC BY-NC-SA 4.0,
while about 48% of edges carry no declared licence at all. PharMatrix therefore
trains on the redistributable subset, 1,162,248 edges across 17 of the 24
metaedges.

## Models

**Schlichtkrull et al. (2018)** introduced the relational graph convolutional
network, which gives each relation its own transformation and controls the
resulting parameter growth with **basis decomposition**: each relation's weight
matrix is a weighted sum of shared basis matrices, with only the mixing
coefficients relation-specific. The paper presents this as weight sharing
between relation types and expects it to reduce overfitting on rare relations.
PharMatrix's encoder is a direct implementation of this, chosen partly so the
message passing stays auditable — the project's central claim is about which
edges reach the encoder.

**Zitnik, Agrawal and Leskovec (2018)** built Decagon, a graph convolutional
model for multirelational link prediction over protein-protein, drug-protein and
drug-drug edges, treating each of 964 polypharmacy side effects as its own edge
type. It is the reference point for graph-based interaction prediction, and
notably the authors report better performance on side effects with a strong
molecular basis than on those without — an early signal that what these models
capture is uneven across interaction mechanisms.

## Evaluation, which is where this literature is weakest

Three independent lines of work say that performance in this area is easy to
overstate, and all three are corroborated by PharMatrix's own measurements.

**Degree is a strong baseline.** **Zietz et al. (2024)** derive an "edge prior" —
the probability an edge exists given node degree alone, obtained by
degree-preserving permutation — and report that it shows good discrimination and
calibration across 20 biomedical networks drawn from Hetionet. Their
recommendation is explicit: use it as a baseline to estimate how much of a
method's performance is non-specific. PharMatrix finds the same thing from the
other direction. On a random-pair split with uniform negatives, **drug degree
alone reaches AUROC 0.9229** against 0.9659 for the best feature model: roughly
95% of the headline number needs no biology, structure or graph reasoning.
Degree-aware negative sampling drops the degree baseline to 0.6856 and is
therefore the default for every claim this project makes.

That this comes from the Hetionet authors' own group is worth noting. The
critique is not external scepticism; it is the field correcting itself.

**Random pair splits leak.** **Celebi et al. (2019)** evaluated knowledge graph
embedding methods for DDI prediction under what they call realistic settings,
proposing drug-wise and pairwise disjoint cross-validation in place of random
pair splits. PharMatrix adopts the drug-disjoint protocol, and additionally
enforces that no drug absent from training appears in both evaluation folds —
which, on this data, required discarding 238 bridging pairs.

**Unseen drugs are a different problem.** **Dewulf, Stock and De Baets (2021)**
separate DDI prediction into cold-start subtasks by how many of the two drugs
are new, reporting AUROC from 0.957 on the easiest to 0.843 on the hardest using
the Decagon benchmark, and warn that interaction data for a held-out drug must
never reach training.

PharMatrix's inductive result is considerably worse than theirs, and the
difference is informative rather than embarrassing. Under drug-disjoint splits
with degree-aware negatives, **no baseline exceeds AUROC 0.5492** and the R-GCN
reaches 0.5767 — but at epoch 0 or 1, because validation AUROC peaks immediately
and then falls below chance while training loss keeps improving. Training makes
the model worse on unseen drugs. Three factors plausibly separate this from
Dewulf et al.: different labels (DrugCentral class rules rather than Decagon's
side-effect edges), degree-aware rather than uniform negatives, and the
population-matching constraint described below. Which of these dominates is not
established here.

A methodological note that may be useful to others: a first run of the
drug-disjoint evaluation produced AUROC of 0.07 to 0.29 — far below chance. That
was not a result but a population mismatch. Every positive in a drug-disjoint
fold touches a held-out drug by construction, but negatives drawn from the whole
drug population touched one only 33.7% of the time, so the classes differed by
held-out membership rather than by interaction and every degree feature
separated them backwards. Below-chance AUROC in this setting is almost always
this bug.

## Calibration, and the base rate nobody states

**Guo et al. (2017)** showed that modern neural networks are poorly calibrated
despite high accuracy, and introduced **temperature scaling** — a
single-parameter variant of Platt scaling that cannot change the predicted
ranking, so discrimination is untouched. They attribute expected calibration
error to Naeini et al. (2015).

PharMatrix measures this and finds the opposite of the paper's headline: the
model is **already calibrated**. Fitted temperature is 1.099 ± 0.080, expected
calibration error 0.0285, and the reliability term of the Brier decomposition is
0.0019 against a resolution of 0.163. Temperature scaling buys 0.0007 ECE —
nothing. This is not a contradiction of Guo et al.: their result concerns deep
image classifiers trained to near-zero training error, and a 55,105-parameter
link predictor early-stopped on validation AUROC is a different regime.

The more consequential finding is one this literature rarely states. Evaluation
sets in DDI prediction are typically built with one sampled negative per
positive, so their base rate is 50% by construction. Among PharMatrix's 833
labelled drugs there are 346,528 possible pairs and 16,864 carry a label — a
rate of **4.87%**. A score calibrated against the balanced set is therefore
P(positive | balanced sampling), not P(this pair interacts). Correcting the
prior, a score of **0.90 corresponds to roughly 31.5%** and 0.95 to about 49.3%.

This distortion applies to any result in this field that samples negatives 1:1,
which is most of them. It is not a modelling error — the model answers the
question it was trained on — but presenting such a score to a reader as a
probability of interaction is misleading, and PharMatrix's interface states the
correction on every prediction.

## What the labels actually are

A caveat that bounds every number above. PharMatrix's labels are DrugCentral
**class-level rules** expanded to drug pairs, because Hetionet carries no
interaction edges and the obvious alternatives are not redistributable:
ChCh-Miner derives from DrugBank 5.0, and TWOSIDES/OFFSIDES publish no licence
and key on RxNorm without an available crosswalk. Expansion yields 16,864 pairs
over 833 drugs, of which **only 40.5% are confirmed by DrugBank-curated pairs**.
Whether that reflects over-generation by class rules or incompleteness in
DrugBank cannot be determined from the data and is likely both.

Sampled negatives are also unobserved pairs, not verified non-interactions, so
reported precision is a lower bound: a "false positive" may be an undocumented
real interaction.

## Gaps this review leaves open

- **The inductive collapse is unexplained.** An embedding-table ablation refuted
  the obvious hypothesis. Whether the mechanism is specific to class-level
  labels, to degree-aware sampling, or general to this graph is unresolved.
- **No systematic comparison against published numbers.** PharMatrix uses
  different labels from Decagon and from Celebi et al., so its figures are not
  directly comparable to theirs, and no attempt is made here to pretend
  otherwise.
- **Full texts were not read** for most works cited, as stated at the top.
- **Mechanistic edge types** (enzyme inhibition, transporter competition) are not
  modelled, because Hetionet's `Compound-binds-Gene` does not state direction of
  effect and inferring one would be fabrication.

## References

1. Himmelstein, D. S., Lizee, A., Hessler, C., Brueggeman, L., Chen, S. L.,
   Hadley, D., Green, A., Khankhanian, P., & Baranzini, S. E. (2017). Systematic
   integration of biomedical knowledge prioritizes drugs for repurposing.
   *eLife*, 6, e26726. <https://doi.org/10.7554/eLife.26726>
2. Zitnik, M., Agrawal, M., & Leskovec, J. (2018). Modeling polypharmacy side
   effects with graph convolutional networks. *Bioinformatics*, 34(13).
   arXiv:1802.00543. <https://arxiv.org/abs/1802.00543>
3. Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., &
   Welling, M. (2018). Modeling relational data with graph convolutional
   networks. *Proceedings of the 15th Extended Semantic Web Conference (ESWC)*,
   Springer. arXiv:1703.06103. <https://arxiv.org/abs/1703.06103>
4. Celebi, R., Uyar, H., Yasar, E., Gumus, O., Dikenelli, O., & Dumontier, M.
   (2019). Evaluation of knowledge graph embedding approaches for drug-drug
   interaction prediction in realistic settings. *BMC Bioinformatics*, 20, 726.
   <https://doi.org/10.1186/s12859-019-3284-5>
5. Zietz, M., Himmelstein, D. S., Kloster, K., Williams, C., Nagle, M. W., &
   Greene, C. S. (2024). The probability of edge existence due to node degree: a
   baseline for network-based predictions. *GigaScience*.
   <https://doi.org/10.1093/gigascience/giae001>
6. Dewulf, P., Stock, M., & De Baets, B. (2021). Cold-start problems in
   data-driven prediction of drug-drug interaction effects. *Pharmaceuticals*,
   14(5), 429. <https://doi.org/10.3390/ph14050429>
7. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of
   modern neural networks. *Proceedings of the 34th International Conference on
   Machine Learning (ICML)*, PMLR 70, 1321-1330.
   <https://proceedings.mlr.press/v70/guo17a.html>

### Data sources

- Hetionet v1.0, Zenodo, DOI 10.5281/zenodo.268568. Per-element licences as
  described above.
- DrugCentral, interaction rules and identifier crosswalk, CC BY 4.0.
