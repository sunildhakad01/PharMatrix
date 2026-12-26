"""Record the constructed graph's shape, so the report need not assert it.

Usage::

    python -m experiments.graph_summary --data-root <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pharmatrix.data.drugcentral import load_interaction_labels
from pharmatrix.data.hetionet import iter_compound_inchi, load_hetnet
from pharmatrix.graph.hetero import build_graph
from pharmatrix.molecular.features import featurize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/graph_summary.json"))
    args = parser.parse_args()

    hetnet = load_hetnet(next(args.data_root.glob("**/hetionet-v1.0.json.bz2")))
    full = build_graph(hetnet, redistributable_only=False)
    licensed = build_graph(hetnet)

    compounds = {node.identifier for node in hetnet.compounds()}
    drugcentral = args.data_root / "drugcentral"
    labels = load_interaction_labels(
        drugcentral / "ddi.copy",
        drugcentral / "tbl_drug_class.copy",
        drugcentral / "tbl_struct2drgclass.copy",
        drugcentral / "tbl_identifier.copy",
        restrict_to=compounds,
    )
    features = featurize(dict(iter_compound_inchi(hetnet)))

    summary = {
        "total_nodes": full.total_nodes(),
        "total_edges": full.total_edges(),
        "total_relations": len(full.relations),
        "licensed_edges": licensed.total_edges(),
        "licensed_relations": len(licensed.relations),
        "licensed_edge_fraction": licensed.total_edges() / full.total_edges(),
        "node_kinds": {kind: full.num_nodes(kind) for kind in full.node_kinds()},
        "num_compounds": full.num_nodes("Compound"),
        "inchi_parsed": len(features.drug_ids),
        "inchi_failed": len(features.failed),
        "labelled_pairs": len(labels),
        "labelled_drugs": len({drug for label in labels for drug in label.pair}),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    for key, value in summary.items():
        if not isinstance(value, dict):
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
