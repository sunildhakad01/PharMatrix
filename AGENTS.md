# Notes for coding agents

PharMatrix predicts drug-drug interactions over a heterogeneous biomedical
knowledge graph. Write the name as **PharMatrix**, always with a capital P and M;
the Python package is `pharmatrix`.

Full title: PharMatrix — Graph-Based Pharmaceutical Interaction Intelligence.
Tagline: Connecting molecules. Uncovering interactions.

## Commands

| Task | Command |
| --- | --- |
| Python checks | `ruff check . && ruff format --check . && mypy && pytest` |
| Prepare data | `python -m pharmatrix.data.prepare --config configs/lightweight.yaml` |
| Train | `python -m pharmatrix.training.run --config configs/lightweight.yaml` |
| Benchmark | `python -m experiments.benchmark --profile quick` |
| Export browser model | `python -m pharmatrix.export.onnx_bundle` |
| Parity check | `pytest tests/inference -m parity` |
| Frontend checks | `cd frontend && npm test && npm run build` |
| End-to-end | build with `VITE_API_URL=`, then `npm run e2e` |

## Invariants

- **No test edge may reach the encoder.** Validation and test interaction edges
  are excluded from the message-passing adjacency, not just from the loss.
- Canonicalize drug pairs (sorted DrugBank IDs) before splitting, or the same
  pair leaks across folds in reverse order.
- Sampled negatives are *unobserved*, never verified non-interactions. Never
  call a low score evidence of safety.
- Keep the four evidence categories distinct and never merge them: curated
  pair-level interaction, class-level interaction rule, model prediction,
  observational adverse-event association.
- DrugCentral labels are expanded from **class-level** rules. Only 40.5% agree
  with DrugBank-curated pairs, so they are not curated ground truth and carry
  label noise. Say so wherever they are surfaced.
- Licences are per node and per edge, not per dataset. Anything republished must
  pass `REDISTRIBUTABLE_LICENCES`; elements with no declared licence are excluded.
- Numbers in docs, the README or the interface come from generated artifacts or
  measured runs, never from literals.
- `pharmatrix/` core data and graph code must not import torch, so data prep runs
  on a small runner.
- Browser inference must be numerically verified against the Python model before
  any deployment.

## Do not

Add paid services, external inference APIs, hosted databases, secrets in the
frontend, or raw datasets to git history. Do not commit DrugBank-derived label
sets. Do not skip failing tests. Do not infer enzyme inhibition or induction from
a generic `Compound-binds-Gene` edge: Hetionet does not record direction of
effect, and no Enzyme or Transporter node type exists in v1.0.
