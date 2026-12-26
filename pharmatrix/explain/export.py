"""Export pair evidence for the browser.

A neighbour only one drug touches can never be *shared* evidence, so it is
dropped: on this graph that removes most of the 115,082 drug-neighbour entries
and is lossless for the pair query the interface runs.

The layout mirrors the embeddings export: a small JSON header naming the tables
and a binary blob of indices, so the browser does no parsing beyond
``Uint32Array``. Offsets are cumulative, so drug ``i`` owns the slice
``neighbours[offsets[i] : offsets[i + 1]]``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pharmatrix.explain.evidence import EvidenceIndex


@dataclass(frozen=True)
class EvidenceExport:
    """Where the evidence artefacts were written, and how big they are."""

    header: Path
    blob: Path
    num_drugs: int
    num_neighbours: int
    num_entries: int
    blob_bytes: int


def export_evidence(
    index: EvidenceIndex,
    drugs: list[str],
    output: Path,
    *,
    min_shared: int = 2,
    spearman_vs_model: float | None = None,
    names: dict[tuple[str, str], str] | None = None,
) -> EvidenceExport:
    """Write the drug-to-neighbour table for the given drugs.

    ``min_shared`` drops neighbours attached to fewer than this many of
    ``drugs``. The default of 2 is the only lossless setting for pair queries.

    ``spearman_vs_model`` travels with the tables so the interface can state how
    weakly this evidence tracks the model without a number written into the
    page. It comes from :mod:`experiments.explain_audit`.

    ``names`` maps (kind, identifier) to a human-readable label. Hetionet keys
    side effects by UMLS CUI and genes by Entrez id, so without it the interface
    shows a reader "C0017181" where it means "gastrointestinal haemorrhage".
    Identifiers are kept as a fallback rather than being dropped.
    """
    adjacency = {drug: index._adjacency.get(drug, {}) for drug in drugs}

    counts: dict[tuple[str, int], int] = {}
    for neighbours in adjacency.values():
        for key in neighbours:
            counts[key] = counts.get(key, 0) + 1
    kept = sorted(key for key, count in counts.items() if count >= min_shared)
    slot_of = {key: i for i, key in enumerate(kept)}

    relations = sorted({r for n in adjacency.values() for r in n.values()})
    relation_of = {name: i for i, name in enumerate(relations)}

    offsets = [0]
    neighbour_ids: list[int] = []
    relation_ids: list[int] = []
    for drug in drugs:
        for key, relation in sorted(adjacency[drug].items()):
            slot = slot_of.get(key)
            if slot is None:
                continue
            neighbour_ids.append(slot)
            relation_ids.append(relation_of[relation])
        offsets.append(len(neighbour_ids))

    output.mkdir(parents=True, exist_ok=True)
    blob = output / "evidence.bin"
    payload = (
        np.array(offsets, dtype="<u4").tobytes()
        + np.array(neighbour_ids, dtype="<u4").tobytes()
        + np.array(relation_ids, dtype="<u1").tobytes()
    )
    blob.write_bytes(payload)

    header = output / "evidence.json"
    header.write_text(
        json.dumps(
            {
                "num_drugs": len(drugs),
                "num_entries": len(neighbour_ids),
                "spearman_vs_model": spearman_vs_model,
                "relations": relations,
                "neighbours": [
                    {
                        "kind": kind,
                        "name": _label(index, kind, slot, names),
                        "degree": counts[kind, slot],
                    }
                    for kind, slot in kept
                ],
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    return EvidenceExport(
        header=header,
        blob=blob,
        num_drugs=len(drugs),
        num_neighbours=len(kept),
        num_entries=len(neighbour_ids),
        blob_bytes=len(payload),
    )


def _label(
    index: EvidenceIndex,
    kind: str,
    slot: int,
    names: dict[tuple[str, str], str] | None,
) -> str:
    """A readable name where one exists, else the raw identifier."""
    identifier = index.graph.identifiers_by_kind[kind][slot]
    if names is None:
        return identifier
    return names.get((kind, identifier), identifier)
