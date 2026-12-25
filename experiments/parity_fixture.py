"""Emit the fixture the browser parity test checks against.

Reads the exported artefacts exactly as the browser does: the ONNX decoder and
the raw float32 embeddings. Scores computed here are what the deployed page must
reproduce, so the assertion runs against the same bytes the visitor downloads
rather than against a model rebuilt in Python.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("frontend/public/model"))
    parser.add_argument(
        "--output", type=Path, default=Path("frontend/tests/fixtures/parity.json")
    )
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()

    manifest = json.loads((args.model_dir / "manifest.json").read_text())
    drugs = json.loads((args.model_dir / "drugs.json").read_text())
    evaluation = json.loads((args.model_dir / "evaluation.json").read_text())
    width = int(manifest["embedding_dim"])
    order: list[str] = list(drugs["order"])

    embeddings = np.frombuffer(
        (args.model_dir / "embeddings.bin").read_bytes(), dtype=np.float32
    )
    embeddings = embeddings.reshape(len(order), width)

    # Prefer drugs the model was actually evaluated on, so the fixture exercises
    # the supported path rather than the flagged one.
    trained = [d for d in evaluation["drugs_in_training_set"] if d in set(order)]
    rng = np.random.default_rng(0)
    chosen = rng.choice(len(trained), size=(args.pairs, 2), replace=True)

    index = {identifier: i for i, identifier in enumerate(order)}
    pairs: list[tuple[str, str]] = []
    for left_i, right_i in chosen:
        left, right = trained[int(left_i)], trained[int(right_i)]
        if left != right:
            pairs.append((left, right))

    session = onnxruntime.InferenceSession(
        str(args.model_dir / "decoder.onnx"), providers=["CPUExecutionProvider"]
    )
    left_rows = np.stack([embeddings[index[a]] for a, _ in pairs]).astype(np.float32)
    right_rows = np.stack([embeddings[index[b]] for _, b in pairs]).astype(np.float32)
    logits = np.asarray(
        session.run(["logit"], {"left": left_rows, "right": right_rows})[0]
    ).ravel()
    scores = 1.0 / (1.0 + np.exp(-logits))

    records = [
        {
            "left": left,
            "right": right,
            "leftName": drugs["names"].get(left, left),
            "rightName": drugs["names"].get(right, right),
            "logit": float(logit),
            "score": float(score),
        }
        for (left, right), logit, score in zip(pairs, logits, scores, strict=True)
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "tolerance": 1e-4,
                "embedding_checksum": manifest["embedding_checksum"],
                "drug_order_checksum": manifest["drug_order_checksum"],
                "pairs": records,
            },
            indent=2,
        )
    )
    print(f"wrote {len(records)} pairs to {args.output}")
    print(f"  score range {scores.min():.6f} to {scores.max():.6f}")


if __name__ == "__main__":
    main()
