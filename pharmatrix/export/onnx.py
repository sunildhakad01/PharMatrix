"""Export the trained model for inference in the browser.

The split matters. The encoder is a relational network over 47,031 nodes and
over a million edges; it cannot run in a browser tab and does not need to. Its
output for a known drug is fixed once training ends, so the encoder runs offline
and its per-drug embeddings are shipped as a numeric array.

What ships as a model is the decoder: a small network that takes two drug
embeddings and returns a score. That is real trained inference and not a lookup
table, because the decoder evaluates a pair the browser chooses at runtime. A
lookup table would need every pair scored in advance, which is 346,528 entries
for 833 drugs and, more importantly, could never score a drug pair the table's
author did not anticipate.

A number computed in Python and a number computed in the browser must agree
before anything is deployed, so :func:`verify_parity` checks the exported graph
against the live module and the export refuses to proceed if they differ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pharmatrix.models.gnn.rgcn import PharMatrixModel, SymmetricDecoder

#: Tolerance for Python-to-ONNX agreement. float32 arithmetic reorders under a
#: different runtime, so bitwise equality is not available; this bound is tight
#: enough that no score would change its displayed value or its rank.
PARITY_TOLERANCE = 1e-5


@dataclass(frozen=True)
class ExportManifest:
    """What was exported, recorded so the frontend can check it loaded the pair."""

    num_drugs: int
    embedding_dim: int
    decoder_parameters: int
    max_absolute_difference: float
    embedding_checksum: str
    drug_order_checksum: str

    def as_dict(self) -> dict[str, object]:
        return {
            "num_drugs": self.num_drugs,
            "embedding_dim": self.embedding_dim,
            "decoder_parameters": self.decoder_parameters,
            "max_absolute_difference": self.max_absolute_difference,
            "embedding_checksum": self.embedding_checksum,
            "drug_order_checksum": self.drug_order_checksum,
            "parity_tolerance": PARITY_TOLERANCE,
        }


def _checksum(array: np.ndarray) -> str:
    """A stable digest of an array's bytes."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def export_decoder(decoder: SymmetricDecoder, embedding_dim: int, destination: Path) -> None:
    """Write the decoder to ONNX with a dynamic pair-count axis.

    The batch axis is dynamic so the browser can score one pair or a whole
    ranked candidate list with the same graph.
    """
    decoder = decoder.eval()
    example_left = torch.zeros(1, embedding_dim)
    example_right = torch.zeros(1, embedding_dim)
    destination.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        decoder,
        (example_left, example_right),
        str(destination),
        input_names=["left", "right"],
        output_names=["logit"],
        dynamic_axes={
            "left": {0: "pairs"},
            "right": {0: "pairs"},
            "logit": {0: "pairs"},
        },
        opset_version=17,
        # Keep the weights inside the .onnx file. ONNX Runtime Web has to be
        # told explicitly where a sidecar .onnx.data lives, and a second fetch
        # is one more thing to get wrong on a static host for the sake of 41 KB.
        external_data=False,
    )


def verify_parity(
    decoder: SymmetricDecoder,
    onnx_path: Path,
    embeddings: np.ndarray,
    *,
    num_samples: int = 512,
    seed: int = 0,
) -> float:
    """Compare ONNX output with the live module on random real pairs.

    Returns the largest absolute difference. Raises if it exceeds
    :data:`PARITY_TOLERANCE`, because a frontend that disagrees with the
    published Python numbers would make every reported metric unverifiable.
    """
    import onnxruntime  # imported here so the core package need not depend on it

    rng = np.random.default_rng(seed)
    count = embeddings.shape[0]
    left_ids = rng.integers(0, count, size=num_samples)
    right_ids = rng.integers(0, count, size=num_samples)
    left = embeddings[left_ids].astype(np.float32)
    right = embeddings[right_ids].astype(np.float32)

    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    exported = np.asarray(session.run(["logit"], {"left": left, "right": right})[0]).ravel()

    decoder = decoder.eval()
    with torch.no_grad():
        native = decoder(torch.from_numpy(left), torch.from_numpy(right)).numpy().ravel()

    difference = float(np.max(np.abs(exported - native)))
    if difference > PARITY_TOLERANCE:
        raise ValueError(
            f"ONNX output diverges from the Python module by {difference:.3e}, above the "
            f"{PARITY_TOLERANCE:.0e} tolerance. The export must not be deployed: the browser "
            "would show numbers that the published evaluation does not support."
        )
    return difference


def export_for_browser(
    model: PharMatrixModel,
    embeddings: np.ndarray,
    drug_ids: list[str],
    destination: Path,
    *,
    drug_names: dict[str, str] | None = None,
) -> ExportManifest:
    """Write everything the frontend needs, and verify it before returning.

    Produces ``decoder.onnx``, ``embeddings.bin`` (float32, row-major,
    num_drugs x embedding_dim), ``drugs.json`` and ``manifest.json``. The
    embeddings ship as raw bytes rather than JSON because 833 x 64 float32 is
    213 KB raw against roughly 1 MB as text, and the browser can read it into a
    typed array without parsing.
    """
    if embeddings.shape[0] != len(drug_ids):
        raise ValueError(
            f"{embeddings.shape[0]} embedding rows against {len(drug_ids)} drug identifiers"
        )

    destination.mkdir(parents=True, exist_ok=True)
    embedding_dim = int(embeddings.shape[1])
    rows = np.ascontiguousarray(embeddings.astype(np.float32))

    onnx_path = destination / "decoder.onnx"
    export_decoder(model.decoder, embedding_dim, onnx_path)
    difference = verify_parity(model.decoder, onnx_path, rows)

    (destination / "embeddings.bin").write_bytes(rows.tobytes())

    names = drug_names or {}
    (destination / "drugs.json").write_text(
        json.dumps(
            {
                "order": drug_ids,
                "names": {
                    identifier: names[identifier]
                    for identifier in drug_ids
                    if identifier in names
                },
            },
            indent=2,
        )
    )

    manifest = ExportManifest(
        num_drugs=len(drug_ids),
        embedding_dim=embedding_dim,
        decoder_parameters=sum(p.numel() for p in model.decoder.parameters()),
        max_absolute_difference=difference,
        embedding_checksum=_checksum(rows),
        drug_order_checksum=_checksum(np.array(drug_ids, dtype="U32")),
    )
    (destination / "manifest.json").write_text(json.dumps(manifest.as_dict(), indent=2))
    return manifest
