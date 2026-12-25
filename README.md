# PharMatrix

**Graph-Based Pharmaceutical Interaction Intelligence**

*Connecting molecules. Uncovering interactions.*

A heterogeneous biomedical knowledge graph and graph neural network framework for
drug-drug interaction prediction, molecular relationship discovery and explainable
pharmaceutical intelligence.

> **PharMatrix is an experimental biomedical research platform. Its predictions
> represent computational hypotheses and are not medical advice, verified clinical
> interaction assessments or recommendations for medication use.**

---

## Status

Early development. This README records only what has actually been built and
measured. Sections for benchmark results, screenshots and the live application
appear once those exist — there are no placeholder metrics here by design.

| Stage | State |
| --- | --- |
| Dataset selection and licence verification | Done |
| Knowledge graph construction | In progress |
| Molecular feature engineering | Verified feasible |
| Baseline models | Not started |
| Graph neural network | Not started |
| Browser inference | Not started |
| GitHub Pages deployment | Not started |

## Research question

> Can heterogeneous graph neural networks and biomedical knowledge graph
> embeddings identify plausible drug-drug interactions by learning relationships
> among drugs, molecular targets, enzymes, diseases and adverse effects?

The architecture is not assumed to beat every baseline. Conventional molecular
similarity and feature-based models are implemented first, under identical
evaluation protocols, and negative results are reported.

## Data

| Source | Role | Licence |
| --- | --- | --- |
| [Hetionet v1.0](https://github.com/hetio/hetionet) (doi:10.5281/zenodo.268568) | Biomedical graph backbone | Per-element; see below |
| [DrugCentral](https://drugcentral.org/) (2023-11-01 dump) | Interaction labels and severity | CC BY 4.0 |

Measured from the archives themselves, not quoted from papers:

- Hetionet v1.0: **47,031 nodes** across 11 types, **2,250,197 edges** across 24
  types, of which **1,552 are Compound nodes**.
- Hetionet contains **no drug-drug interaction edge type**. Its only
  compound-compound relation is `Compound-resembles-Compound` (chemical
  similarity), so interaction labels must be sourced separately.
- All **1,552 of 1,552** compound InChI strings parse in RDKit, so molecular
  descriptors and fingerprints are computed offline with no external API.
- DrugCentral's `ddi` table is **class-level**: 7,621 rules between drug classes.
  Expanded through class membership it yields **16,864 drug pairs over 833 drugs**
  that are present in Hetionet, with source-backed severity levels.

### An honest caveat on the labels

The class-expanded DrugCentral pairs were checked against the DrugBank-curated
pairs in BioSNAP ChCh-Miner, restricted to pairs whose both drugs appear in both
sets. **Only 40.5% (6,373 of 15,723) are confirmed.** Whether this reflects
over-generation by the class expansion or incompleteness in DrugBank cannot be
determined from the data, and is likely both. These labels are therefore treated
as *class-level interaction rules*, not curated ground truth, and the interface
never presents them as a documented pair-level interaction.

### Licensing

Hetionet is **not** uniformly CC0, despite its repository-level statement. Each
node and edge carries its own `license`, and the restrictive ones govern:
Compound nodes are CC BY-NC 4.0 (DrugBank) and Side Effect nodes are
CC BY-NC-SA 4.0 (SIDER 4.1). Roughly **1.08 million of the 2.25 million edges
carry no declared licence**, and are excluded from anything PharMatrix
republishes. Consequently the published data bundle is non-commercial, and
share-alike where side-effect data is included, even though the code is MIT.

See [`docs/data_licensing.md`](docs/data_licensing.md). Nothing here is legal
advice.

## Architecture

Training happens offline in GitHub Actions. Inference happens in the user's
browser: GitHub Pages cannot run Python or hold a graph database, so the trained
graph encoder's drug embeddings are precomputed and exported alongside a
lightweight trained decoder that runs under ONNX Runtime Web. No external
inference API and no hosted database are involved.

```
Drug A molecular features ─┐
Drug A graph embedding  ───┤
                           ├──► pairwise decoder ──► interaction-likelihood score
Drug B graph embedding  ───┤
Drug B molecular features ─┘
```

The decoder runs real trained inference. It is not a precomputed lookup table of
drug pairs.

## Deployment

The site is static and runs the model in the visitor's browser, so GitHub Pages
serves it with no backend and nothing to pay for.

**One manual step is required once.** The `Deploy to GitHub Pages` workflow
cannot create the Pages site itself: the Actions token is refused with
`Resource not accessible by integration`, because creating a Pages site needs
administration rights the default token does not get. In the repository, open
**Settings -> Pages** and set **Source** to **GitHub Actions**. Re-run the
workflow and it will publish; every later push deploys automatically.

The deploy job runs the browser parity suite before publishing, so a build whose
scores disagree with Python is never served.

## Licence

Source code: [MIT](LICENSE). Data: not MIT — see the licensing note above and
`docs/data_licensing.md`.

## Citation

See [`CITATION.cff`](CITATION.cff). If you use PharMatrix, please also cite the
underlying data sources: Himmelstein et al., *eLife* 2017 (Hetionet) and
Avram et al., *Nucleic Acids Research* (DrugCentral).
