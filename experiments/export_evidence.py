"""Write the browser's evidence tables.

Usage::

    python -m experiments.export_evidence --data-root <dir> --output frontend/public/model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pharmatrix.data.drugcentral import load_interaction_labels
from pharmatrix.data.hetionet import load_hetnet
from pharmatrix.explain.evidence import EvidenceIndex
from pharmatrix.explain.export import export_evidence
from pharmatrix.graph.hetero import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("frontend/public/model"))
    parser.add_argument("--audit", type=Path, default=Path("reports/explain_audit.json"))
    args = parser.parse_args()

    hetnet = load_hetnet(next(args.data_root.glob("**/hetionet-v1.0.json.bz2")))
    compounds = {node.identifier for node in hetnet.compounds()}
    drugcentral = args.data_root / "drugcentral"
    labels = load_interaction_labels(
        drugcentral / "ddi.copy",
        drugcentral / "tbl_drug_class.copy",
        drugcentral / "tbl_struct2drgclass.copy",
        drugcentral / "tbl_identifier.copy",
        restrict_to=compounds,
    )
    drugs = sorted({drug for label in labels for drug in label.pair})

    # Built WITHOUT interaction edges: see docs/explainability_findings.md.
    # The correlation shown in the interface is measured, never written in.
    spearman: float | None = None
    if args.audit.exists():
        spearman = float(json.loads(args.audit.read_text())["spearman_evidence_vs_model"])
    else:
        print(f"warning: {args.audit} missing; the interface will omit the correlation")

    index = EvidenceIndex(build_graph(hetnet))
    result = export_evidence(index, drugs, args.output, spearman_vs_model=spearman)
    print(
        f"{result.num_drugs} drugs, {result.num_neighbours} shared neighbours, "
        f"{result.num_entries} entries, {result.blob_bytes} bytes"
    )


if __name__ == "__main__":
    main()
