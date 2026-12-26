# Contributing to PharMatrix

Thank you for considering a contribution. PharMatrix is a research platform, so
the bar here is less about style than about whether a change can be trusted to
mean what it says.

## The checks

```
ruff check . && ruff format --check . && mypy && pytest
python scripts/build_report.py --check
cd frontend && npx tsc -b --noEmit && npm run build && npx playwright test --trace off
```

CI runs all of these. `--check` on the report fails if a results file changed
without the report being rebuilt.

## Scientific invariants

These are not preferences. A change that breaks one of them will be asked to
change, however good the rest of it is.

- **Never fabricate.** No invented datasets, biomedical relationships,
  citations, or statistics. If a number appears in a document, it comes from a
  file under `reports/` or from a live run.
- **Never hardcode a prediction**, and never substitute a random or placeholder
  score for trained inference.
- **No test edge may reach the encoder.** Interaction edges enter the graph
  through `with_interaction_edges` and nowhere else. If you need another path,
  that is a design discussion, not an implementation detail.
- **Canonicalise pairs before splitting.** A pair reversed is the same pair.
- **Keep evidence categories apart.** A curated clinical interaction, a
  class-level rule, an observational association and a model prediction are four
  different things and must not be merged into one label.
- **Only create a mechanistic edge type where the source explicitly supports
  it.** A generic drug-protein edge does not state inhibition or induction.
- **No restricted data in the repository.** DrugBank-derived data is not
  redistributed here. Check a source's licence before adding it, and record the
  licence next to the loader.
- **No paid services, secrets in the frontend, or raw datasets committed.**

## Reporting results

If a change moves a number, re-run the affected experiment and rebuild the
report rather than editing the figure. Use `configs/research.yaml` for anything
you intend to publish; `configs/lightweight.yaml` is for checking that code
runs, and one seed gives no spread.

Report what you measured, including when it disagrees with what you expected. A
negative result stated plainly is worth more here than a positive one that needs
a caveat to survive.

## Tests

New behaviour needs a test. Tests that would have caught a real bug are
especially welcome — several in this repository exist because something shipped
broken, and their docstrings say so.

Prefer a test that asserts the property you care about over one that asserts the
current output. A test that passes while the feature is wrong is worse than no
test, because it is evidence of correctness that is not correctness.

## Commits

Conventional-commit style (`feat:`, `fix:`, `docs:`, `test:`, `perf:`, `ci:`).
Explain in the body why the change is right, not just what it does.
