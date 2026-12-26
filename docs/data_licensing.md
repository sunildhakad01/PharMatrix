# Data licensing

A record of what may and may not be redistributed from this project, and why.
Nothing here is legal advice.

## The short version

The **code** is MIT. The **data bundle shipped to the browser is not**: it is
non-commercial, and share-alike wherever side-effect data is involved. These are
separate questions and are kept separate deliberately.

## Hetionet is not uniformly CC0

Hetionet's repository describes the project as openly licensed, and that is true
of the integration work. It is not true of every element inside it. Each node
and edge in `hetionet-v1.0.json.bz2` carries its own `license` field, and the
restrictive ones govern anything derived from them.

| Node type | Licence | Upstream source |
| --- | --- | --- |
| Compound | CC BY-NC 4.0 | DrugBank |
| Side Effect | CC BY-NC-SA 4.0 | SIDER 4.1 |
| Pharmacologic Class | CC BY 4.0 | FDA / DrugCentral |
| Molecular Function, Biological Process, Cellular Component | CC BY 4.0 | Gene Ontology |
| Gene | CC0 | Entrez Gene |

Measured from the archive: **47,031 nodes and 2,250,197 edges across 24 relation
types**, of which **1,162,248 edges (51.7%) across 17 relation types** are
redistributable. The remainder carry no declared licence at all.

An edge is kept only when the edge **and both of its endpoints** are
redistributable. A permissively licensed edge between two restricted nodes is
still restricted in practice, because the endpoints identify the entities.

Because Compound nodes are CC BY-NC and Side Effect nodes CC BY-NC-SA, anything
PharMatrix publishes that is derived from them inherits those terms. The
exported embeddings are derived from compounds. The data bundle is therefore
**non-commercial**, and **share-alike** where side effects contributed.

See `pharmatrix/data/hetionet.py`, where this is implemented rather than
asserted: `REDISTRIBUTABLE_LICENCES` is explicit, and
`Hetnet.redistributable_subset()` is the only path by which edges reach the
graph builder.

## Interaction labels

Hetionet has **no drug-drug interaction edge type**, so labels had to come from
elsewhere. Three candidates were assessed:

| Candidate | Size | Verdict |
| --- | --- | --- |
| BioSNAP **ChCh-Miner** | 48,514 edges | **Rejected.** Derived from DrugBank 5.0; redistribution is not permitted. |
| **TWOSIDES / OFFSIDES** | large | **Rejected.** The distribution states no licence, and it keys on RxNorm with no available crosswalk. |
| **DrugCentral** `ddi` | 7,621 class-level rules | **Used.** CC BY 4.0. |

ChCh-Miner is used in exactly one place and never redistributed: as a *local
check* of how many class-expanded pairs are confirmed by DrugBank-curated ones.
That measurement (40.5%) is reported; the data behind it is not published.

## What is never committed

- Raw datasets of any kind. See `data/README.md`.
- DrugBank files, or artefacts derived from them beyond what Hetionet already
  publishes under its own terms.
- Any dataset whose licence is absent or unclear.

## Attribution

If you use this work, cite the underlying sources as well as PharMatrix:

- Himmelstein, D. S., *et al.* (2017). Systematic integration of biomedical
  knowledge prioritizes drugs for repurposing. *eLife*, 6, e26726.
  <https://doi.org/10.7554/eLife.26726>
- Avram, S., Wilson, T. B., Curpan, R., Halip, L., Borota, A., Bora, A.,
  Bologa, C. G., Holmes, J., Knockel, J., Yang, J. J., & Oprea, T. I.
  DrugCentral 2023 extends human clinical data and integrates veterinary drugs.
  *Nucleic Acids Research*, 51(D1), D1276–D1287.
  <https://doi.org/10.1093/nar/gkac1085>
