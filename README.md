<h1 align="center">PharMatrix</h1>

<p align="center">
  <strong>Graph-Based Pharmaceutical Interaction Intelligence</strong><br>
  <em>Connecting molecules. Uncovering interactions.</em>
</p>

<p align="center">
  <a href="https://sunildhakad01.github.io/PharMatrix/"><strong>▶ Try the live demo</strong></a>
  ·
  <a href="docs/technical_report.md">Technical report</a>
  ·
  <a href="docs/research_and_literature_review.md">Literature review</a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-R--GCN-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="ONNX Runtime Web" src="https://img.shields.io/badge/ONNX%20Runtime-Web-005CED?logo=onnx&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black">
  <img alt="Licence" src="https://img.shields.io/badge/code-MIT-green">
</p>

---

I built PharMatrix to answer a question that sounds simple and is not: **can a
graph neural network find plausible drug-drug interactions by learning how
drugs, proteins, diseases and side effects connect to one another?**

The answer turned out to be more interesting than a benchmark number. Building
it honestly meant measuring the shortcuts that make this task look easier than
it is — and then publishing those measurements instead of the flattering
version.

A trained graph neural network runs **entirely in your browser**. No inference
server, no database, no API keys, nothing to pay for.

> **PharMatrix is an experimental biomedical research platform. Its predictions
> represent computational hypotheses and are not medical advice, verified
> clinical interaction assessments or recommendations for medication use.**

---

## What it does

Pick two drugs. The model scores how likely they are to interact, in your
browser, in milliseconds — then tells you honestly what that score does and does
not mean.

| | |
| --- | --- |
| **Pair scoring** | Score any two of 1,552 drugs with a real trained model, not a lookup table |
| **Ranking** | Rank all other drugs against one, scored at request time |
| **Graph evidence** | See the genes, side effects and pathways two drugs share |
| **Calibrated honesty** | Every score is shown alongside what it means at the real-world base rate |
| **Provenance** | Every prediction carries its model, protocol, label source and measured AUROC |

## Applications

**Pharmacovigilance triage.** Interaction catalogues are incomplete, and
checking every unlisted pair experimentally is impossible. A ranked shortlist of
plausible pairs is a way to decide what to look at first.

**Polypharmacy research.** Patients on many medications face combinations no
trial ever tested. Scoring across a full regimen surfaces pairs worth a
pharmacist's attention.

**Drug repurposing support.** The same knowledge graph that encodes interaction
risk also encodes mechanism. A candidate's neighbourhood — shared targets,
shared pathways, shared adverse effects — is evidence about where else it might
act.

**Mechanistic hypothesis generation.** When two drugs share an enzyme such as
CYP2C8, that is a checkable, literature-backed reason to investigate a
combination, independent of any model score.

**A teaching example of evaluation done properly.** The degree-baseline result,
the drug-disjoint collapse and the base-rate correction are all reproducible
here. If you teach or review machine learning on biomedical graphs, this
repository is a worked example of the failure modes.

**A reference implementation for serverless ML.** A trained PyTorch model
exported to ONNX, verified for numerical parity, and served as a static site
from GitHub Pages — useful well beyond biomedicine.

> **Not an application:** clinical decision-making. Nothing here should
> influence anyone's medication.

## What makes it different

Most work in this area reports a high AUROC and stops. I measured why those
numbers are high, and the results are uncomfortable:

🔍 **Degree alone scores 0.9229.** Under the sampling this literature usually
uses, simply knowing how many interactions a drug already has gets you most of
the way to a "state of the art" score. No biology, no graph reasoning, no
chemistry. Every headline claim here uses degree-aware negatives instead.

🧪 **Unseen drugs don't work, and I say so.** On a drug-disjoint split,
validation AUROC peaks within one or two epochs and then falls *below chance*
while training loss keeps improving. I tested the obvious explanation — that the
embedding table memorises known drugs — and it was **refuted**. The cause is
recorded as unknown rather than explained away.

📊 **A score of 0.90 means about one in three.** Evaluation sets are built at
50% prevalence; only 4.87% of real pairs carry a label. The interface corrects
for this on every single prediction.

🧩 **The "explanation" doesn't explain.** I built shared-neighbour evidence
retrieval, then audited whether it tracks the model. It correlates at **Spearman
0.076**. So the interface shows it as checkable biology and states, in its own
words, that it is *not* why the model scored the pair.

⚖️ **Licensing was treated as a real constraint.** Hetionet is widely described
as open; it isn't uniformly. I parsed the per-element licences and train only on
the redistributable 51.7%.

## Results

Held-out AUROC, three seeds, mean ± standard deviation. Every figure is read
from a results file — none is typed into this document.

| Protocol | Negatives | R-GCN | Best baseline |
| --- | --- | --- | --- |
| Random pair | Degree-aware | **0.9621 ± 0.0017** | 0.9343 (random forest) |
| Random pair | Uniform | 0.9767 ± 0.0053 | 0.9659 (random forest) |
| Drug-disjoint | Degree-aware | 0.5767 ± 0.0214 | 0.5492 (molecular similarity) |
| Drug-disjoint | Uniform | 0.7035 ± 0.0317 | 0.7636 (random forest) |

The shipped model scores **0.9512** test AUROC with **55,105 parameters** — 28×
smaller than the full variant, for 0.012 AUROC, because artefacts have to travel
over static hosting.

Full analysis: [technical report](docs/technical_report.md) ·
[baselines](docs/baseline_findings.md) · [R-GCN](docs/rgcn_findings.md) ·
[calibration](docs/calibration_findings.md) ·
[explainability](docs/explainability_findings.md)

## How it works

Training runs offline. Inference runs in your browser. GitHub Pages cannot
execute Python or host a graph database, so the trained encoder's drug
embeddings are precomputed and shipped alongside a small trained decoder running
under ONNX Runtime Web.

```
Drug A molecular features ─┐
Drug A graph embedding  ───┤
                           ├──► pairwise decoder ──► interaction-likelihood score
Drug B graph embedding  ───┤
Drug B molecular features ─┘
```

**The decoder performs real trained inference.** It is not a precomputed table
of drug pairs. Python and browser outputs are verified to agree to 1.9e-06
before anything is published; export refuses to proceed if parity fails, and the
browser parity suite runs in CI against a real Chromium.

**Stack.** PyTorch (R-GCN with basis decomposition, written directly rather than
via PyTorch Geometric) · RDKit · scikit-learn and XGBoost for baselines · ONNX
Runtime Web · React 18 + TypeScript (strict) + Vite · Playwright · GitHub
Actions · GitHub Pages.

**Engineering notes.** The exported model is byte-for-byte reproducible from its
seed — which required fixing both unseeded weight initialisation and
thread-dependent `index_add_` accumulation. The technical report is *generated*
from the results files, and CI fails if it drifts. 151 Python tests and 8
browser tests run on every push.

## Data

| Source | Role | Licence |
| --- | --- | --- |
| [Hetionet v1.0](https://github.com/hetio/hetionet) (doi:10.5281/zenodo.268568) | Biomedical graph backbone | Per-element — see below |
| [DrugCentral](https://drugcentral.org/) | Interaction labels and severity | CC BY 4.0 |

Measured from the archives, not quoted from papers: **47,031 nodes** and
**2,250,197 edges** across 24 relation types, of which **1,162,248 edges
(51.7%)** are redistributable. All **1,552 of 1,552** compound InChI strings
parse in RDKit. DrugCentral's class-level rules expand to **16,864 pairs over
833 drugs**.

**An honest caveat.** Only **40.5%** of those class-expanded pairs are confirmed
by DrugBank-curated pairs. Whether that reflects over-generation by the class
expansion or incompleteness in DrugBank cannot be determined from the data, and
is likely both. They are treated as *class-level interaction rules*, never as
curated ground truth, and the interface never presents them as documented
pair-level interactions.

Full detail: [`docs/data_licensing.md`](docs/data_licensing.md).

## Run it yourself

```bash
git clone https://github.com/sunildhakad01/PharMatrix.git
cd PharMatrix
pip install -e '.[models,export,dev]'
```

Put the raw datasets under `data/` (see [`data/README.md`](data/README.md) —
they are deliberately not committed), then:

```bash
python -m experiments.train_rgcn --data-root data --config configs/research.yaml
```

`configs/lightweight.yaml` is the fast profile for checking a change runs;
`configs/research.yaml` is the sweep behind the published tables. Flags override
a profile, and an unknown key is an error rather than something quietly ignored.

The frontend:

```bash
cd frontend && npm install && npm run dev
```

## Limitations

I would rather you read these than discover them.

- **Labels are class-level rules**, 40.5% confirmed against curated pairs. This
  bounds every number above.
- **Negatives are unobserved pairs, not verified non-interactions.** A "false
  positive" may be a real undocumented interaction.
- **No generalisation to unseen drugs**, and the mechanism is unexplained.
- **No mechanistic edge types.** Hetionet's `Compound-binds-Gene` does not state
  direction of effect, so enzyme inhibition and induction are not modelled.
  Inferring them would be fabrication.
- **Graph evidence is not a model explanation** (Spearman 0.076).

## Deployment

The site is static and runs the model in the visitor's browser, so GitHub Pages
serves it with no backend. One manual step is needed once: in **Settings →
Pages**, set **Source** to **GitHub Actions**. The Actions token cannot create
the Pages site itself. Every push deploys automatically after that.

## About

Built by **Sunil Dhakad**.

I wanted a project that would hold up to someone actually reading it — where the
evaluation is defensible, the caveats are in the interface rather than a
footnote, and the uncomfortable results are reported alongside the good ones.
The degree baseline, the inductive collapse and the explainability null result
are all findings I could have quietly omitted. They are the parts I am most
pleased with.

[GitHub](https://github.com/sunildhakad01) · [Live demo](https://sunildhakad01.github.io/PharMatrix/)

## Licence and citation

Source code: [MIT](LICENSE). **Data: not MIT** — the published bundle is
non-commercial and share-alike in part; see
[`docs/data_licensing.md`](docs/data_licensing.md).

Citation metadata is in [`CITATION.cff`](CITATION.cff). Please also cite the
underlying sources: Himmelstein et al., *eLife* 6:e26726 (2017) for Hetionet,
and Avram et al., *Nucleic Acids Research* 51(D1):D1276–D1287 for DrugCentral.
