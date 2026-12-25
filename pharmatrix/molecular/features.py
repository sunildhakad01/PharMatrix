"""Molecular descriptors and fingerprints, computed offline from InChI.

Every one of Hetionet v1.0's 1,552 Compound nodes carries an InChI string, and
all 1,552 parse in RDKit, so PharMatrix needs no structure lookup service. That
matters for reproducibility: the molecular layer depends only on the archived
Hetionet release, not on a live API whose contents drift.

Nothing here may consult an interaction label. These features describe a single
molecule, so they are safe to compute before splitting; pairwise features that
combine two drugs live in :mod:`pharmatrix.features`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

# RDKit logs a warning per unparsed molecule. Failures are counted and reported
# explicitly instead, so the stream is silenced rather than ignored.
RDLogger.DisableLog("rdApp.*")

MORGAN_BITS: Final[int] = 2048
MORGAN_RADIUS: Final[int] = 2
MACCS_BITS: Final[int] = 167

# Descriptor names in a fixed order. The order is part of the exported artifact
# contract: the browser reads these columns positionally, so appending is safe
# and reordering is not.
DESCRIPTOR_NAMES: Final[tuple[str, ...]] = (
    "molecular_weight",
    "logp",
    "tpsa",
    "num_h_donors",
    "num_h_acceptors",
    "num_rotatable_bonds",
    "num_aromatic_rings",
    "num_heavy_atoms",
    "fraction_csp3",
    "formal_charge",
    "num_rings",
    "bertz_complexity",
)


@dataclass
class MolecularFeatures:
    """Per-drug molecular features, aligned by ``drug_ids``."""

    drug_ids: list[str] = field(default_factory=list)
    descriptors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    morgan: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.uint8))
    maccs: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.uint8))
    failed: list[str] = field(default_factory=list)

    def index_of(self, drug_id: str) -> int:
        return self.drug_ids.index(drug_id)

    def __len__(self) -> int:
        return len(self.drug_ids)


def descriptors_for(mol: Chem.Mol) -> list[float]:
    """Compute the descriptor vector for one molecule, in DESCRIPTOR_NAMES order."""
    return [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        float(Descriptors.NumHDonors(mol)),
        float(Descriptors.NumHAcceptors(mol)),
        float(Descriptors.NumRotatableBonds(mol)),
        float(Descriptors.NumAromaticRings(mol)),
        float(mol.GetNumHeavyAtoms()),
        Descriptors.FractionCSP3(mol),
        float(Chem.GetFormalCharge(mol)),
        float(Descriptors.RingCount(mol)),
        Descriptors.BertzCT(mol),
    ]


def featurize(inchi_by_drug: dict[str, str]) -> MolecularFeatures:
    """Build descriptors and fingerprints for every drug that parses.

    Drugs whose InChI does not parse are reported in ``failed`` and omitted from
    the matrices, rather than silently filled with zeros: a zero descriptor row
    is a real molecule's plausible value, so imputing one would be
    indistinguishable from a measurement.
    """
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
    )

    drug_ids: list[str] = []
    descriptor_rows: list[list[float]] = []
    morgan_rows: list[np.ndarray] = []
    maccs_rows: list[np.ndarray] = []
    failed: list[str] = []

    for drug_id in sorted(inchi_by_drug):
        mol = Chem.MolFromInchi(inchi_by_drug[drug_id])
        if mol is None:
            failed.append(drug_id)
            continue
        drug_ids.append(drug_id)
        descriptor_rows.append(descriptors_for(mol))
        morgan_rows.append(np.frombuffer(generator.GetFingerprintAsNumPy(mol), dtype=np.uint8))
        maccs_rows.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)[:MACCS_BITS])

    return MolecularFeatures(
        drug_ids=drug_ids,
        descriptors=np.asarray(descriptor_rows, dtype=np.float32).reshape(
            len(drug_ids), len(DESCRIPTOR_NAMES)
        ),
        morgan=np.asarray(morgan_rows, dtype=np.uint8).reshape(len(drug_ids), MORGAN_BITS),
        maccs=np.asarray(maccs_rows, dtype=np.uint8).reshape(len(drug_ids), MACCS_BITS),
        failed=failed,
    )


def tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    """Tanimoto similarity between two binary fingerprint vectors."""
    both = int(np.count_nonzero(a & b))
    if both == 0:
        return 0.0
    either = int(np.count_nonzero(a | b))
    return both / either


def tanimoto_matrix(fingerprints: np.ndarray) -> np.ndarray:
    """All-pairs Tanimoto similarity for a binary fingerprint matrix.

    Computed as intersection / (|a| + |b| - intersection) over the whole matrix
    at once; for 1,552 drugs that is a 1,552 x 1,552 float32 matrix, which is
    small enough to hold and far faster than pairwise Python loops.
    """
    bits = fingerprints.astype(np.float32)
    intersection = bits @ bits.T
    counts = bits.sum(axis=1, keepdims=True)
    union = counts + counts.T - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        similarity = np.where(union > 0, intersection / union, 0.0)
    return similarity.astype(np.float32)
