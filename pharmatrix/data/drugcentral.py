"""DrugCentral interaction labels, expanded from class-level rules.

DrugCentral's ``ddi`` table does not list drug pairs. It lists 7,621 rules
between *drug classes* — "Monoamine Oxidase Inhibitors" interacts with
"Amphetamines" — each with a risk level. Pair-level labels are obtained by
expanding each rule across class membership (``struct2drgclass``) and mapping
structures to DrugBank identifiers (``identifier``), which is what joins them to
Hetionet.

That expansion is an assumption, and a measured one. Checked against the
DrugBank-curated pairs in BioSNAP ChCh-Miner, restricted to pairs whose both
drugs appear in both sets so that absence is informative, **only 40.5%
(6,373 of 15,723) of expanded pairs are confirmed**. Whether the expansion
over-generates or DrugBank is incomplete cannot be decided from the data, and is
probably both. So these are *class-level interaction rules*, carrying real label
noise, and must never be presented as curated pair-level ground truth.

DrugCentral is CC BY 4.0, which is why it is the label set PharMatrix may
redistribute. Source: the 2023-11-01 PostgreSQL dump.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

#: DrugCentral's risk vocabulary, ordered least to most severe. The ordering is
#: used only to keep the most severe rule when several apply to one pair; it is
#: DrugCentral's own vocabulary and is not rescaled or reinterpreted.
RISK_ORDER: tuple[str, ...] = (
    "Potentially significant",
    "Significant",
    "Avoid combination",
    "Contraindicated",
    "Critical",
)
_RISK_RANK = {risk: rank for rank, risk in enumerate(RISK_ORDER)}


class EvidenceCategory(StrEnum):
    """How a displayed interaction is supported.

    These are kept distinct everywhere, per the project's invariants. Collapsing
    them is what turns a computational hypothesis into an apparent clinical fact.
    """

    CURATED_PAIR = "curated_pair"
    CLASS_RULE = "class_rule"
    MODEL_PREDICTION = "model_prediction"
    OBSERVATIONAL = "observational"


@dataclass(frozen=True)
class InteractionLabel:
    """One drug pair asserted to interact, with its provenance."""

    drug_a: str
    drug_b: str
    risk: str
    evidence: EvidenceCategory
    rule_source: str

    def __post_init__(self) -> None:
        if self.drug_a > self.drug_b:
            raise ValueError(
                f"pair must be canonicalised before construction: {self.drug_a} > {self.drug_b}"
            )

    @property
    def pair(self) -> tuple[str, str]:
        return (self.drug_a, self.drug_b)


def canonical_pair(drug_a: str, drug_b: str) -> tuple[str, str]:
    """Order a drug pair deterministically.

    Interaction is symmetric, so (A,B) and (B,A) are the same example. Without
    canonicalisation the same pair can land in train in one order and in test in
    the other, which leaks the label. Every pair enters the pipeline through
    this function.
    """
    if drug_a == drug_b:
        raise ValueError(f"a drug cannot pair with itself: {drug_a}")
    return (drug_a, drug_b) if drug_a < drug_b else (drug_b, drug_a)


def read_copy_block(path: str | Path) -> Iterator[dict[str, str]]:
    """Read one ``COPY ... FROM stdin`` block out of a PostgreSQL dump.

    The file is expected to start with the ``COPY`` header, whose parenthesised
    column list names the fields, and to end at the ``\\.`` terminator. Values
    are tab-separated; ``\\N`` is NULL and is yielded as an empty string.
    """
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
        if not header.startswith("COPY "):
            raise ValueError(f"{path} does not begin with a COPY header")
        columns = [
            c.strip() for c in header[header.index("(") + 1 : header.index(")")].split(",")
        ]
        for line in handle:
            line = line.rstrip("\n")
            if line == "\\.":
                return
            values = ["" if v == "\\N" else v for v in line.split("\t")]
            if len(values) != len(columns):
                continue
            yield dict(zip(columns, values, strict=True))


def load_interaction_labels(
    ddi_path: str | Path,
    drug_class_path: str | Path,
    struct2drgclass_path: str | Path,
    identifier_path: str | Path,
    restrict_to: set[str] | None = None,
) -> list[InteractionLabel]:
    """Expand DrugCentral's class-level rules into canonical pair labels.

    ``restrict_to`` keeps only pairs whose both drugs are in that set, which is
    how the labels are limited to drugs present in the knowledge graph.

    Where several rules cover one pair, the most severe risk is kept. A pair is
    emitted once, canonically ordered.
    """
    class_names = {row["id"]: row["name"] for row in read_copy_block(drug_class_path)}
    classes_by_name: dict[str, set[str]] = defaultdict(set)
    for class_id, name in class_names.items():
        classes_by_name[name].add(class_id)

    members: dict[str, set[str]] = defaultdict(set)
    for row in read_copy_block(struct2drgclass_path):
        members[row["drug_class_id"]].add(row["struct_id"])

    drugbank_by_struct: dict[str, str] = {}
    for row in read_copy_block(identifier_path):
        if row["id_type"] in {"DRUGBANK_ID", "DRUGBANK"}:
            drugbank_by_struct[row["struct_id"]] = row["identifier"]

    best: dict[tuple[str, str], tuple[str, str]] = {}
    for rule in read_copy_block(ddi_path):
        left = _members_of(rule["drug_class1"], classes_by_name, members)
        right = _members_of(rule["drug_class2"], classes_by_name, members)
        risk = rule["ddi_risk"]
        source = rule["source_id"]
        for struct_a in left:
            for struct_b in right:
                drug_a = drugbank_by_struct.get(struct_a)
                drug_b = drugbank_by_struct.get(struct_b)
                if not drug_a or not drug_b or drug_a == drug_b:
                    continue
                if restrict_to is not None and (
                    drug_a not in restrict_to or drug_b not in restrict_to
                ):
                    continue
                pair = canonical_pair(drug_a, drug_b)
                current = best.get(pair)
                if current is None or _RISK_RANK.get(risk, -1) > _RISK_RANK.get(current[0], -1):
                    best[pair] = (risk, source)

    return [
        InteractionLabel(
            drug_a=pair[0],
            drug_b=pair[1],
            risk=risk,
            evidence=EvidenceCategory.CLASS_RULE,
            rule_source=source,
        )
        for pair, (risk, source) in sorted(best.items())
    ]


def _members_of(
    class_name: str,
    classes_by_name: dict[str, set[str]],
    members: dict[str, set[str]],
) -> set[str]:
    structs: set[str] = set()
    for class_id in classes_by_name.get(class_name, set()):
        structs |= members.get(class_id, set())
    return structs
