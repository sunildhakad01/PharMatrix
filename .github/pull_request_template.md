## What this changes

<!-- The change, and why it is right. -->

## How it was verified

<!--
What you ran and what it said. If a number moved, say which experiment you
re-ran. "Tests pass" is less useful than the output that convinced you.
-->

## Checks

- [ ] `ruff check . && ruff format --check . && mypy && pytest`
- [ ] `python scripts/build_report.py --check` (rebuild if a result changed)
- [ ] Frontend, if touched: `npx tsc -b --noEmit && npm run build && npx playwright test --trace off`

## Scientific invariants

Tick what applies, and say so plainly if something does not.

- [ ] No fabricated data, relationships, citations or statistics.
- [ ] Every number in a document comes from a results file or a live run.
- [ ] No test edge reaches the encoder; interaction edges still enter only
      through `with_interaction_edges`.
- [ ] Evidence categories are not conflated.
- [ ] No restricted or raw datasets added.
- [ ] Claims in docs and in the interface match what was measured.

## Anything you are unsure about

<!-- Open questions are welcome here. -->
