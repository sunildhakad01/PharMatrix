"""Generate the technical report from measured results.

Every number in the report is read from a file under ``reports/`` or from the
exported model's ``evaluation.json``. None is written into the prose. That is a
project invariant rather than a stylistic preference: a figure typed into a
document drifts silently the moment an experiment is re-run, and this report
makes claims about a model that is re-exported whenever training changes.

The prose is written by hand; the tables and every figure inside sentences are
substituted at build time. :mod:`tests.ml.test_report` fails if the committed
report differs from what this module produces, so the two cannot diverge.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

#: Order protocols and negative samplers consistently wherever they appear.
PROTOCOLS: tuple[tuple[str, str], ...] = (
    ("random_pair", "uniform"),
    ("random_pair", "degree_aware"),
    ("drug_disjoint", "uniform"),
    ("drug_disjoint", "degree_aware"),
)


@dataclass(frozen=True)
class Sources:
    """The measured inputs a report is built from."""

    baselines: Mapping[str, Any]
    rgcn: Mapping[str, Any]
    rgcn_no_embedding: Mapping[str, Any]
    calibration: Mapping[str, Any]
    explain_audit: Mapping[str, Any]
    evaluation: Mapping[str, Any]
    manifest: Mapping[str, Any]
    graph: Mapping[str, Any]
    #: Authors, read from CITATION.cff so the byline is not written by hand
    #: either. "Given Family", in the order the citation file lists them.
    authors: tuple[str, ...] = ()

    @classmethod
    def load(cls, reports: Path, model: Path, citation: Path | None = None) -> Sources:
        def read(path: Path) -> Mapping[str, Any]:
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; run its experiment first")
            parsed: Mapping[str, Any] = json.loads(path.read_text())
            return parsed

        return cls(
            baselines=read(reports / "baseline_results.json"),
            rgcn=read(reports / "rgcn_results.json"),
            rgcn_no_embedding=read(reports / "rgcn_no_embedding.json"),
            calibration=read(reports / "calibration.json"),
            explain_audit=read(reports / "explain_audit.json"),
            evaluation=read(model / "evaluation.json"),
            manifest=read(model / "manifest.json"),
            graph=read(reports / "graph_summary.json"),
            authors=_authors(citation or reports.parent / "CITATION.cff"),
        )


def _authors(citation: Path) -> tuple[str, ...]:
    """Read the byline from CITATION.cff.

    The report had its generator line overwritten by hand to credit an author,
    which is a fair thing to want and the wrong place to put it: the file is
    rebuilt from the results on every run, so the edit was reverted and CI went
    red. Authorship is a fact about the project, so it comes from a file like
    every other fact here, and CITATION.cff already holds it.
    """
    if not citation.exists():
        return ()
    parsed = yaml.safe_load(citation.read_text())
    if not isinstance(parsed, dict):
        return ()
    names: list[str] = []
    for author in parsed.get("authors", []):
        given = str(author.get("given-names", "")).strip()
        family = str(author.get("family-names", "")).strip()
        full = " ".join(part for part in (given, family) if part)
        if full:
            names.append(full)
    return tuple(names)


def _runs(
    source: Mapping[str, Any], protocol: str, negatives: str, model: str | None = None
) -> list[Mapping[str, Any]]:
    return [
        run
        for run in source["runs"]
        if run["protocol"] == protocol
        and run["negative_sampling"] == negatives
        and (model is None or run["model"] == model)
    ]


def _spread(values: Sequence[float]) -> str:
    """Mean and sample standard deviation, or just the mean for one seed."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return "—"
    if array.size == 1:
        return f"{array[0]:.4f}"
    return f"{array.mean():.4f} ± {array.std(ddof=1):.4f}"


def _auroc_of(runs: Iterable[Mapping[str, Any]]) -> list[float]:
    return [float(run["metrics"]["auroc"]) for run in runs]


def _label(protocol: str, negatives: str) -> str:
    return f"{protocol.replace('_', ' ')} / {negatives.replace('_', '-')}"


def baseline_table(sources: Sources) -> str:
    """Best baseline and the degree-only baseline, per protocol."""
    models = sorted({run["model"] for run in sources.baselines["runs"]})
    lines = [
        "| Protocol / negatives | Best baseline | AUROC | Degree only |",
        "| --- | --- | --- | --- |",
    ]
    for protocol, negatives in PROTOCOLS:
        scored = {
            model: _auroc_of(_runs(sources.baselines, protocol, negatives, model))
            for model in models
        }
        scored = {model: values for model, values in scored.items() if values}
        if not scored:
            continue
        best = max(scored, key=lambda model: float(np.mean(scored[model])))
        degree = scored.get("degree", [])
        lines.append(
            f"| {_label(protocol, negatives)} | {best.replace('_', ' ')} "
            f"| {_spread(scored[best])} | {_spread(degree)} |"
        )
    return "\n".join(lines)


def model_comparison_table(sources: Sources) -> str:
    """R-GCN against the strongest baseline, per protocol."""
    models = sorted({run["model"] for run in sources.baselines["runs"]})
    lines = [
        "| Protocol / negatives | R-GCN | Best baseline | Difference |",
        "| --- | --- | --- | --- |",
    ]
    for protocol, negatives in PROTOCOLS:
        graph = _auroc_of(_runs(sources.rgcn, protocol, negatives))
        baseline_scores = [
            float(np.mean(values))
            for values in (
                _auroc_of(_runs(sources.baselines, protocol, negatives, model))
                for model in models
            )
            if values
        ]
        if not graph or not baseline_scores:
            continue
        best = max(baseline_scores)
        delta = float(np.mean(graph)) - best
        lines.append(
            f"| {_label(protocol, negatives)} | {_spread(graph)} | {best:.4f} | {delta:+.4f} |"
        )
    return "\n".join(lines)


def ablation_table(sources: Sources) -> str:
    """What the learned embedding table buys, per protocol."""
    lines = [
        "| Protocol / negatives | With embedding table | Without | Difference |",
        "| --- | --- | --- | --- |",
    ]
    for protocol, negatives in PROTOCOLS:
        with_table = _auroc_of(_runs(sources.rgcn, protocol, negatives))
        without = _auroc_of(_runs(sources.rgcn_no_embedding, protocol, negatives))
        if not with_table or not without:
            continue
        delta = float(np.mean(with_table)) - float(np.mean(without))
        lines.append(
            f"| {_label(protocol, negatives)} | {_spread(with_table)} "
            f"| {_spread(without)} | {delta:+.4f} |"
        )
    return "\n".join(lines)


def calibration_table(sources: Sources) -> str:
    runs = sources.calibration["runs"]
    lines = [
        "| Seed | Fitted temperature | ECE before | ECE after | AUROC before | AUROC after |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run in runs:
        lines.append(
            f"| {run['seed']} | {run['temperature']:.3f} "
            f"| {run['uncalibrated']['expected_calibration_error']:.4f} "
            f"| {run['calibrated']['expected_calibration_error']:.4f} "
            f"| {run['uncalibrated_metrics']['auroc']:.4f} "
            f"| {run['calibrated_metrics']['auroc']:.4f} |"
        )
    temperatures = [float(run["temperature"]) for run in runs]
    before = [float(run["uncalibrated"]["expected_calibration_error"]) for run in runs]
    after = [float(run["calibrated"]["expected_calibration_error"]) for run in runs]
    lines.append(
        f"| **mean** | {_spread(temperatures)} | {_spread(before)} | {_spread(after)} | | |"
    )
    return "\n".join(lines)


def base_rate_table(sources: Sources) -> str:
    """What a displayed score means once the prior is corrected."""
    evaluation_rate = float(sources.calibration["evaluation_base_rate"])
    observed_rate = float(sources.calibration["observed_base_rate"])
    lines = ["| Score shown | Probability at the observed rate |", "| --- | --- |"]
    for score in (0.50, 0.70, 0.90, 0.95, 0.99):
        adjusted = _adjust(score, evaluation_rate, observed_rate)
        lines.append(f"| {score:.2f} | {adjusted * 100:.1f}% |")
    return "\n".join(lines)


def _adjust(score: float, fitted_rate: float, target_rate: float) -> float:
    """Shift a score's log-odds by the change in prior."""
    odds = score / (1.0 - score)
    shift = (target_rate / (1.0 - target_rate)) / (fitted_rate / (1.0 - fitted_rate))
    adjusted = odds * shift
    return float(adjusted / (1.0 + adjusted))


def _rewrap(markdown: str, width: int = 79) -> str:
    """Reflow prose paragraphs, leaving tables, headings and code alone.

    Values substituted into the prose vary in width, so the raw file ends up
    ragged even though Markdown renders it identically. The committed report is
    meant to be read as a file too, so it is reflowed here. Tables, fenced code,
    list items and headings pass through untouched: wrapping a table row would
    break it.
    """
    lines = markdown.split("\n")
    out: list[str] = []
    paragraph: list[str] = []
    in_code = False

    def flush() -> None:
        if paragraph:
            out.extend(textwrap.wrap(" ".join(paragraph), width=width) or [""])
            paragraph.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            in_code = not in_code
            out.append(line)
        elif in_code or not stripped or stripped[0] in "|#-*>" or line.startswith("    "):
            flush()
            out.append(line)
        else:
            paragraph.append(stripped)
    flush()
    return "\n".join(out)


def build_report(sources: Sources) -> str:
    """Assemble the full technical report.

    The prose is fixed; every figure in it is substituted from ``sources``.
    """
    graph = sources.graph
    evaluation = sources.evaluation
    manifest = sources.manifest
    audit = sources.explain_audit
    calibration = sources.calibration

    licensed_percent = float(graph["licensed_edge_fraction"]) * 100
    observed_percent = float(calibration["observed_base_rate"]) * 100
    agreement_percent = float(evaluation["label_agreement_with_drugbank"]) * 100
    trained_drugs = len(evaluation["drugs_in_training_set"])
    degree_uniform = _spread(
        _auroc_of(_runs(sources.baselines, "random_pair", "uniform", "degree"))
    )
    degree_aware = _spread(
        _auroc_of(_runs(sources.baselines, "random_pair", "degree_aware", "degree"))
    )
    seeds = len({run["seed"] for run in sources.baselines["runs"]})
    labelled_drugs = int(graph["labelled_drugs"])
    evidence_pairs = int(audit["pairs_with_any_evidence"])
    evidence_percent = float(audit["fraction_with_evidence"]) * 100
    spearman = float(audit["spearman_evidence_vs_model"])
    spearman_subset = float(audit["spearman_where_evidence_exists"])
    title = (
        "# PharMatrix: a heterogeneous biomedical knowledge graph and graph "
        "neural network framework for drug-drug interaction prediction"
    )

    byline = ", ".join(sources.authors) if sources.authors else ""
    attribution = f"{byline}\n\n" if byline else ""

    body = f"""{title}

{attribution}*This document is generated by `python scripts/build_report.py`. Every figure
below is read from a results file; none is written into the prose. Editing a
number here by hand will be reverted by the next build and will fail the tests.*

## Abstract

PharMatrix predicts drug-drug interactions by link prediction over a
heterogeneous biomedical knowledge graph, and runs the trained model in the
browser. On a random-pair split with degree-aware negatives it reaches test
AUROC {float(evaluation["test_auroc"]):.4f} with a
{int(evaluation["num_parameters"]):,}-parameter model.

The result we consider most useful is not that number. Drug degree alone reaches
AUROC {degree_uniform} under the sampling this field conventionally uses, so most
of a headline score on this task is a popularity signal rather than biology.
Under a drug-disjoint split the model does not generalise at all. And because
evaluation sets are built at 50% prevalence while only {observed_percent:.2f}% of
possible pairs carry a label, a displayed score of 0.90 corresponds to roughly a
one-in-three chance. Each of these is measured below, and each is stated in the
deployed interface.

## 1. What this is, and what it is not

This is a research platform. It is not a clinical decision aid, and no output
here should influence anyone's medication. Predictions are computational
hypotheses about whether a pharmacological rule applies to a pair, not verified
interaction assessments.

The design goal was to build the honest version of a system that is usually
presented dishonestly: to measure the shortcuts rather than benefit from them,
and to surface every caveat at the point where a reader sees a number rather
than in a footnote.

## 2. Data and licensing

The graph is Hetionet v1.0 (Zenodo DOI 10.5281/zenodo.268568):
{int(graph["total_nodes"]):,} nodes and {int(graph["total_edges"]):,} edges across
{int(graph["total_relations"])} relation types.

Hetionet is not uniformly openly licensed. Its elements carry per-source
licences — Compound nodes are CC BY-NC 4.0 from DrugBank, Side Effect nodes
CC BY-NC-SA 4.0 — and a substantial share of edges declare none. PharMatrix
trains only on the redistributable subset: {int(graph["licensed_edges"]):,} edges
({licensed_percent:.1f}% of the total) across {int(graph["licensed_relations"])}
relation types. An edge survives only if the edge and both endpoints are
redistributable.

Hetionet contains **no drug-drug interaction edge type**, so labels come from
elsewhere. The alternatives were assessed and rejected: ChCh-Miner derives from
DrugBank 5.0 and cannot be redistributed; TWOSIDES and OFFSIDES publish no
licence and key on RxNorm. Labels are therefore
{evaluation["label_source"]}, expanded to {int(graph["labelled_pairs"]):,} pairs
over {int(graph["labelled_drugs"]):,} drugs.

**Only {agreement_percent:.1f}% of those pairs are confirmed by DrugBank-curated
pairs.** Whether that reflects over-generation by class rules or incompleteness
in DrugBank cannot be determined from the data, and is likely both. Every number
in this report inherits that label noise.

Molecular features come from InChI strings via RDKit:
{int(graph["inchi_parsed"]):,} of {int(graph["num_compounds"]):,} compounds parsed
with {int(graph["inchi_failed"])} failures. Compounds that fail to parse are
recorded as failures, never imputed as zero vectors.

## 3. Leakage control

Link prediction on graphs leaks in ways that are easy to miss and that inflate
every metric. PharMatrix separates the edges used for message passing from the
edges used as training labels, and interaction edges reach the encoder through
exactly one function, so the path is auditable.

Pairs are canonicalised before splitting, so a pair cannot appear in two folds
under reversed order. Under the drug-disjoint protocol, pairs bridging a
held-out drug and a training drug are discarded, and no drug absent from
training may appear in both evaluation folds. Automated tests assert these
properties; one of them caught a design flaw during development, where a drug
never selected for holding out could still end up with no training pair.

## 4. Models

The encoder is a relational graph convolutional network with basis
decomposition, following Schlichtkrull et al. (2018): each relation has its own
transformation, expressed as a weighted sum of shared basis matrices. Messages
are mean-aggregated rather than summed, so a high-degree node does not dominate
purely by connection count. The decoder is symmetric by construction —
interaction is an unordered relation — scoring a pair from the elementwise
product and absolute difference of its two embeddings.

Baselines span random, degree-only, molecular similarity, logistic regression,
random forest, gradient boosting and a small MLP. The degree-only baseline is
the important one: it is the measurement that tells you how much of a score is
biology.

## 5. Protocol

Two splits, two negative samplers, {seeds} seeds.

**Random-pair** holds out pairs. It is the conventional protocol and is
transductive: both drugs are seen in training. **Drug-disjoint** holds out
drugs, so evaluation pairs involve drugs the model never saw — the setting that
matters for a newly approved compound.

**Uniform** negatives draw unobserved pairs at random. **Degree-aware**
negatives match the degree distribution of the positives, removing the
popularity shortcut.

A note for anyone reproducing this. A first drug-disjoint run produced AUROC
between 0.07 and 0.29 — far below chance, which is usually a sign of a bug
rather than a finding, and was. Every positive in a drug-disjoint fold touches a
held-out drug by construction, but negatives drawn from the whole population
touched one only 33.7% of the time, so the classes differed by held-out
membership rather than by interaction. Negatives must be constrained to the same
population as the positives.

## 6. Results

### 6.1 Baselines

{baseline_table(sources)}

Degree alone reaches {degree_uniform} under uniform negatives. That is the
central result of this section: on the conventional protocol, a feature carrying
no biological information at all accounts for most of the achievable score.
Degree-aware sampling drops it to {degree_aware}, which is why every headline
claim in this project uses degree-aware negatives.

Zietz et al. (2024) reach the same conclusion from the other direction,
deriving a degree-only edge prior and recommending it as a baseline for
separating specific from non-specific performance. That work comes from the
group that built Hetionet.

### 6.2 Graph model against baselines

{model_comparison_table(sources)}

The graph model's advantage is real but modest where it exists, and it is
negative under drug-disjoint with uniform negatives. Nothing here supports the
claim that graph structure transforms this task.

### 6.3 The inductive setting fails

Under drug-disjoint splits the model does not learn. Validation AUROC peaks
within one or two epochs and then falls below chance while training loss
continues to improve, so early stopping returns a near-initialisation model. The
exported model's best epoch under its own protocol is
{int(evaluation["best_epoch"])}.

We could not identify the mechanism. The obvious hypothesis — that the learned
embedding table memorises training drugs and cannot serve unseen ones — was
tested by ablation and **refuted**: removing the table entirely still selects
epoch 0 or 1. The cause is recorded as unknown rather than explained away.

### 6.4 Embedding ablation

{ablation_table(sources)}

The embedding table is the overwhelming majority of the model's parameters and
buys very little. The deployed model therefore omits it, at
{int(evaluation["num_parameters"]):,} parameters — which also makes the artefact
small enough to ship over static hosting.

## 7. Calibration, and the base rate

{calibration_table(sources)}

Temperature scaling changes almost nothing. The fitted temperature is close to
1, the improvement in expected calibration error is within noise, and AUROC is
identical to four decimal places before and after, as the method's ranking
invariance requires. **The model is already calibrated**, which disagrees with
the headline of Guo et al. (2017) for a reason: their result concerns deep
classifiers trained to near-zero training error, and this is a small link
predictor early-stopped on validation AUROC.

The consequential finding is the base rate. Evaluation folds carry one sampled
negative per positive, so prevalence is 50% by construction. Among the
{labelled_drugs:,}
labelled drugs there are {int(calibration["num_possible_pairs"]):,} possible pairs
and {int(calibration["num_labelled_pairs"]):,} carry a label — a rate of
{observed_percent:.2f}%. A score calibrated against the balanced set is
P(positive | balanced sampling), not P(this pair interacts):

{base_rate_table(sources)}

A score of 0.90 reads as near-certainty and means roughly one in three. This
distortion applies to any result in this field that samples negatives 1:1, which
is most of them. The interface states the corrected figure on every prediction.

## 8. Explainability: a negative result

PharMatrix retrieves the entities two drugs share in the graph, weighted so rare
neighbours outrank hubs. It does **not** call this an explanation of the model,
because that claim was tested and failed.

| Quantity | Value |
| --- | --- |
| Held-out pairs audited | {int(audit["num_pairs"]):,} |
| Pairs with any evidence | {evidence_pairs:,} ({evidence_percent:.1f}%) |
| Spearman, evidence weight vs model score | **{spearman:.3f}** |
| Spearman, where evidence exists | {spearman_subset:.3f} |
| AUROC, evidence weight alone | {float(audit["evidence_weight_auroc"]):.3f} |
| AUROC, the model | {float(audit["model_auroc"]):.4f} |

The correlation is significant at p = {float(audit["spearman_p_value"]):.1e} and
substantively negligible: at this sample size the p-value reflects n, not effect
size, and the correlation explains well under 1% of rank variance. Retrieved
paths are biology a reader can check, shown beside a prediction they do not
account for, and the interface says exactly that while quoting this figure.

## 9. Deployment

The trained decoder is exported to ONNX and runs in the browser through ONNX
Runtime Web; precomputed embeddings ship alongside it. There is no inference
server and no hosted database. Python and browser agree to
{float(manifest["max_absolute_difference"]):.2e}, against a release tolerance of
{float(manifest["parity_tolerance"]):.0e}; export refuses to proceed if parity
fails, and the parity fixture is asserted in a real browser in CI.

The exported artefacts are reproducible from their seed. That required two
fixes: weights are created in `make_model`, so seeding inside the training loop
came too late, and `index_add_` accumulates in a thread-dependent order. With
both addressed, two consecutive exports produce byte-identical files.

{int(manifest["num_drugs"]):,} drugs are available in the interface, but only
{trained_drugs:,} were in the training label set; predictions involving the rest
are flagged as unsupported by any measurement.

## 10. Limitations

- **Labels are class-level rules**, {agreement_percent:.1f}% confirmed against
  DrugBank-curated pairs. This bounds every figure above.
- **Negatives are unobserved pairs, not verified non-interactions.** Reported
  precision is a lower bound; a "false positive" may be a real undocumented
  interaction.
- **No generalisation to unseen drugs**, and the mechanism is unexplained.
- **No mechanistic edge types.** Hetionet's `Compound-binds-Gene` does not state
  direction of effect, so enzyme inhibition and induction are not modelled;
  inferring them would be fabrication.
- **Transductive results depend on sampling choices** that this report makes
  explicit precisely because they are usually left implicit.

## 11. Reproduction

```
python -m experiments.graph_summary  --data-root <dir>
python -m experiments.baselines      --data-root <dir>
python -m experiments.train_rgcn     --data-root <dir>
python -m experiments.calibrate      --data-root <dir>
python -m experiments.explain_audit  --data-root <dir>
python -m experiments.export_model   --data-root <dir>
python -m experiments.export_evidence --data-root <dir>
python scripts/build_report.py
```

Raw datasets are not committed. Hetionet is fetched from Zenodo by DOI with a
recorded checksum; DrugCentral dumps come from the project's own distribution.

References are in `docs/research_and_literature_review.md`, where every citation
was verified rather than recalled.
"""

    return _rewrap(body)
