# Portfolio and profile copy

Ready-to-paste descriptions of PharMatrix at a few different lengths. Figures
here match the measured results; update them if the numbers change.

---

## One line

Graph neural network that predicts drug-drug interactions and runs entirely in
the browser — with the evaluation shortcuts measured and published, not hidden.

---

## GitHub profile README card

```markdown
### 🧬 [PharMatrix](https://github.com/sunildhakad01/PharMatrix) · [Live demo](https://sunildhakad01.github.io/PharMatrix/)

A heterogeneous biomedical knowledge graph and R-GCN for drug-drug interaction
prediction, running **entirely in the browser** via ONNX Runtime Web — no
server, no database, no API keys.

Built on Hetionet (47k nodes, 2.25M edges) with per-element licence filtering,
and evaluated honestly: I measured that **drug degree alone scores 0.9229
AUROC** under conventional sampling, so the headline numbers use degree-aware
negatives instead. The interface states what a score means at the real 4.87%
base rate, and an audit showing the graph "explanations" correlate with the
model at only **Spearman 0.076** is published rather than omitted.

`PyTorch` `R-GCN` `ONNX Runtime Web` `React` `TypeScript` `RDKit` `GitHub Actions`
```

---

## Résumé / CV entry

**PharMatrix — Graph-Based Pharmaceutical Interaction Intelligence**
*Solo project · Python, PyTorch, ONNX, React, TypeScript*

- Built a drug-drug interaction prediction system on a 47,031-node biomedical
  knowledge graph, achieving 0.9621 AUROC with a relational graph neural network
  against a 0.9343 best classical baseline.
- Deployed trained inference to the browser via ONNX Runtime Web with verified
  Python-to-browser numerical parity (1.9e-06), serving a 55,105-parameter model
  from static hosting with zero infrastructure cost.
- Identified and quantified three evaluation failure modes common in this
  literature — degree leakage (0.9229 AUROC from node degree alone), inductive
  collapse on unseen drugs, and a 50% vs 4.87% base-rate distortion — and
  surfaced each in the deployed interface.
- Parsed per-element dataset licences to restrict training to the
  redistributable 51.7% of the graph, avoiding redistribution of restricted
  DrugBank-derived data.
- Engineered for reproducibility: byte-identical model exports from a seed,
  a technical report generated from results files with CI drift detection, and
  159 automated tests across Python and browser.

---

## Interview talking points

**The result I am proudest of is a negative one.** I built shared-neighbour
evidence retrieval so a user could see *why* two drugs might interact. Then I
audited whether it actually tracked the model's output. It correlates at
Spearman 0.076 — effectively not at all. Rather than ship it as an
"explanation", the interface now shows it as checkable biology and states that
it does not account for the score.

**The bug that taught me most** shipped silently. The evidence table was indexed
over 833 labelled drugs while the browser looked drugs up in a 1,552-entry list,
so every panel showed a different drug's neighbours. It passed CI and all eight
browser tests, because a wrong neighbour list is indistinguishable from a right
one. I only caught it by screenshotting the live page and noticing that aspirin
and apixaban were reported to share nothing, when they share CYP2C8 and three
bleeding-related side effects. The embeddings loader already guarded against
exactly this failure; I had not reproduced the guard for evidence.

**On evaluation.** The first drug-disjoint run scored 0.07 AUROC — far below
chance. That is almost always a bug, and it was: every positive touched a
held-out drug by construction, while negatives drawn from the whole population
did so only 33.7% of the time, so the classes differed by held-out membership
rather than by interaction.

---

## Repository metadata

GitHub's description, website link and topics drive how the repository appears
in search and on a profile, and they are not stored in the repository — they are
settings. Run this once, from anywhere you are signed in to `gh`:

```bash
gh api repos/sunildhakad01/PharMatrix -X PATCH \
  -f description="Graph neural network for drug-drug interaction prediction over a biomedical knowledge graph, running entirely in the browser. No server, no database." \
  -f homepage="https://sunildhakad01.github.io/PharMatrix/"

gh api repos/sunildhakad01/PharMatrix/topics -X PUT \
  -f names[]=drug-drug-interaction \
  -f names[]=knowledge-graph \
  -f names[]=graph-neural-network \
  -f names[]=link-prediction \
  -f names[]=bioinformatics \
  -f names[]=computational-biology \
  -f names[]=biomedical-informatics \
  -f names[]=drug-discovery \
  -f names[]=pharmacovigilance \
  -f names[]=hetionet \
  -f names[]=pytorch \
  -f names[]=onnx \
  -f names[]=onnxruntime-web \
  -f names[]=webassembly \
  -f names[]=rdkit \
  -f names[]=machine-learning \
  -f names[]=react \
  -f names[]=typescript \
  -f names[]=github-pages \
  -f names[]=reproducible-research
```

Or in the browser: open the repository, click the gear beside **About**, and
paste the description, the site URL and the topics there.

Twenty topics is GitHub's maximum. They are ordered so the distinctive ones come
first: `drug-drug-interaction`, `knowledge-graph` and `graph-neural-network` are
what someone looking for this kind of work actually searches for, while
`machine-learning` alone is too crowded to surface anything.
