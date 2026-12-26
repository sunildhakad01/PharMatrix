# Data

**Raw datasets are not committed to this repository**, and should not be. This
directory is where you put them locally; `--data-root` points here.

```
data/
  hetionet/hetionet-v1.0.json.bz2
  drugcentral/ddi.copy
  drugcentral/tbl_drug_class.copy
  drugcentral/tbl_struct2drgclass.copy
  drugcentral/tbl_identifier.copy
```

## Hetionet v1.0

Zenodo, DOI [10.5281/zenodo.268568](https://doi.org/10.5281/zenodo.268568).
SHA-256 `b91a8621a87f2054e2a39c59921a31f944d775db1f92be95f7fd4f5d16577d48`.

Hetionet is **not uniformly openly licensed**. Elements carry per-source
licences: Compound nodes are CC BY-NC 4.0 (from DrugBank), Side Effect nodes
CC BY-NC-SA 4.0, and roughly half of all edges declare no licence. The loader
preserves this metadata per element, and `redistributable_subset()` keeps an
edge only when the edge and both of its endpoints may be redistributed. Nothing
derived from the non-redistributable portion is published from here.

## DrugCentral

Dumps are distributed by the DrugCentral project. The interaction table is
licensed CC BY 4.0. Its `ddi` table is **class-level**: rules between drug
classes, which this project expands to pairs and labels `class_rule` — never
`curated_pair`. Only 40.5% of expanded pairs are confirmed by DrugBank-curated
pairs; see `docs/technical_report.md`.

## What must not go here

DrugBank files, or anything derived from them, beyond what Hetionet already
publishes under its own terms. ChCh-Miner derives from DrugBank 5.0 and is not
used for this reason. TWOSIDES and OFFSIDES publish no licence.
