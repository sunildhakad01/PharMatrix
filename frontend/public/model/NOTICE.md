# Provenance of these artefacts

These files are derived from:

- **Hetionet v1.0** — graph structure and compound identifiers and names.
  Compound nodes carry **CC BY-NC 4.0** (originally from DrugBank), Side Effect
  nodes **CC BY-NC-SA 4.0**. Hetionet's own README describes the project as CC0,
  but its per-node licences are not uniformly CC0; this bundle follows the
  per-element licences.
- **DrugCentral** — class-level interaction rules used as training labels,
  **CC BY 4.0**.

No DrugBank data file is redistributed here. `drugs.json` carries DrugBank
*identifiers and names* as Hetionet publishes them, under Hetionet's CC BY-NC 4.0
terms for those nodes.

`embeddings.bin` and `decoder.onnx` are learned parameters. Because they are
derived from the above, this bundle as a whole is **non-commercial and
share-alike**. The PharMatrix source code is MIT; that licence does not extend to
these files.

Nothing here is legal advice.
