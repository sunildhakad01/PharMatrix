"""Export and Python-to-browser parity tests.

The parity check is the one that matters for honesty: every number the interface
shows has to be the number the Python evaluation produced, or the published
metrics describe a different model from the deployed one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

import torch

from pharmatrix.export.onnx import (
    PARITY_TOLERANCE,
    export_decoder,
    export_for_browser,
    verify_parity,
)
from pharmatrix.models.gnn.rgcn import PharMatrixModel, RGCNConfig

EMBEDDING_DIM = 16


@pytest.fixture
def model() -> PharMatrixModel:
    torch.manual_seed(0)
    return PharMatrixModel(
        RGCNConfig(
            num_nodes=40,
            num_relations=2,
            feature_dim=4,
            hidden_dim=EMBEDDING_DIM,
            embedding_dim=8,
            num_layers=2,
            num_bases=2,
            dropout=0.0,
            decoder_hidden_dim=16,
        )
    ).eval()


@pytest.fixture
def embeddings() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(12, EMBEDDING_DIM)).astype(np.float32)


def test_exported_decoder_matches_python(
    model: PharMatrixModel, embeddings: np.ndarray, tmp_path: Path
) -> None:
    path = tmp_path / "decoder.onnx"
    export_decoder(model.decoder, EMBEDDING_DIM, path)

    difference = verify_parity(model.decoder, path, embeddings)

    assert difference <= PARITY_TOLERANCE


def test_parity_failure_is_raised_not_warned(
    model: PharMatrixModel, embeddings: np.ndarray, tmp_path: Path
) -> None:
    """A diverging export must stop the pipeline, not pass with a note."""
    path = tmp_path / "decoder.onnx"
    export_decoder(model.decoder, EMBEDDING_DIM, path)

    # Perturb the live module so it no longer agrees with the exported graph.
    with torch.no_grad():
        for parameter in model.decoder.parameters():
            parameter.add_(1.0)

    with pytest.raises(ValueError, match="must not be deployed"):
        verify_parity(model.decoder, path, embeddings)


def test_exported_decoder_handles_a_variable_number_of_pairs(
    model: PharMatrixModel, tmp_path: Path
) -> None:
    """The browser scores one pair or a ranked list with the same graph."""
    import onnxruntime

    path = tmp_path / "decoder.onnx"
    export_decoder(model.decoder, EMBEDDING_DIM, path)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    for count in (1, 7, 64):
        left = np.zeros((count, EMBEDDING_DIM), dtype=np.float32)
        right = np.zeros((count, EMBEDDING_DIM), dtype=np.float32)
        output = session.run(["logit"], {"left": left, "right": right})[0]
        assert np.asarray(output).ravel().shape == (count,)


def test_exported_decoder_is_symmetric(model: PharMatrixModel, tmp_path: Path) -> None:
    """Order invariance must survive the export, not only hold in Python."""
    import onnxruntime

    path = tmp_path / "decoder.onnx"
    export_decoder(model.decoder, EMBEDDING_DIM, path)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1)
    left = rng.normal(size=(10, EMBEDDING_DIM)).astype(np.float32)
    right = rng.normal(size=(10, EMBEDDING_DIM)).astype(np.float32)

    forward = np.asarray(session.run(["logit"], {"left": left, "right": right})[0]).ravel()
    backward = np.asarray(session.run(["logit"], {"left": right, "right": left})[0]).ravel()

    assert np.allclose(forward, backward, atol=1e-5)


def test_export_writes_every_artefact_the_frontend_needs(
    model: PharMatrixModel, embeddings: np.ndarray, tmp_path: Path
) -> None:
    drug_ids = [f"DB{i:05d}" for i in range(embeddings.shape[0])]

    manifest = export_for_browser(model, embeddings, drug_ids, tmp_path)

    for name in ("decoder.onnx", "embeddings.bin", "drugs.json", "manifest.json"):
        assert (tmp_path / name).exists(), name
    assert manifest.num_drugs == len(drug_ids)
    assert manifest.embedding_dim == EMBEDDING_DIM
    assert manifest.max_absolute_difference <= PARITY_TOLERANCE


def test_embeddings_round_trip_through_the_binary_file(
    model: PharMatrixModel, embeddings: np.ndarray, tmp_path: Path
) -> None:
    """What the browser reads must be what Python wrote."""
    drug_ids = [f"DB{i:05d}" for i in range(embeddings.shape[0])]
    export_for_browser(model, embeddings, drug_ids, tmp_path)

    raw = np.frombuffer((tmp_path / "embeddings.bin").read_bytes(), dtype=np.float32)

    assert np.array_equal(raw.reshape(embeddings.shape), embeddings)


def test_export_rejects_a_row_count_mismatch(
    model: PharMatrixModel, embeddings: np.ndarray, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="embedding rows"):
        export_for_browser(model, embeddings, ["DB00001"], tmp_path)
