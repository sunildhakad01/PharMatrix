"""Write the browser's evidence tables.

Usage::

    python -m experiments.export_evidence --data-root <dir> --output frontend/public/model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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

    # The browser finds a drug by its position in drugs.json, so the evidence
    # table must be built over exactly that order. Deriving the order from the
    # labelled drugs instead gave a table of 833 rows indexed by positions in a
    # 1,552-entry list: every panel showed another drug's neighbours, and
    # nothing in the interface looked wrong.
    order_file = args.output / "drugs.json"
    if not order_file.exists():
        raise SystemExit(f"{order_file} is missing; export the model before the evidence")
    drug_order: list[str] = list(json.loads(order_file.read_text())["order"])

    hetnet = load_hetnet(next(args.data_root.glob("**/hetionet-v1.0.json.bz2")))
    # Built WITHOUT interaction edges: see docs/explainability_findings.md.
    # The correlation shown in the interface is measured, never written in.
    spearman: float | None = None
    if args.audit.exists():
        spearman = float(json.loads(args.audit.read_text())["spearman_evidence_vs_model"])
    else:
        print(f"warning: {args.audit} missing; the interface will omit the correlation")

    # Hetionet keys side effects by UMLS CUI and genes by Entrez id.
    names = {(node.kind, node.identifier): node.name for node in hetnet.nodes}

    index = EvidenceIndex(build_graph(hetnet))
    result = export_evidence(
        index, drug_order, args.output, spearman_vs_model=spearman, names=names
    )
    print(
        f"{result.num_drugs} drugs, {result.num_neighbours} shared neighbours, "
        f"{result.num_entries} entries, {result.blob_bytes} bytes"
    )


if __name__ == "__main__":
    main()
