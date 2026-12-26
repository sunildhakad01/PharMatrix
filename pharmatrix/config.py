"""Experiment profiles loaded from YAML.

A profile names a whole run — seeds, epochs, model width, which protocols and
negative samplers to sweep — so an experiment can be reproduced from a file
rather than from a remembered command line.

Unknown keys are rejected rather than ignored. That is the point of the
validation here: a mistyped key that silently does nothing is the most expensive
kind of configuration bug, because the run completes and the results look
plausible. This project has already lost a run to a filter that silently matched
nothing, and that was with explicit flags.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

#: Splits the experiments know how to build.
PROTOCOLS: frozenset[str] = frozenset({"random_pair", "drug_disjoint"})
#: Negative samplers the experiments know how to build.
NEGATIVE_SAMPLERS: frozenset[str] = frozenset({"uniform", "degree_aware"})


class ConfigError(ValueError):
    """A profile that cannot be used as written."""


@dataclass(frozen=True)
class ExperimentConfig:
    """One reproducible experiment profile."""

    name: str
    seeds: int = 1
    epochs: int = 120
    hidden_dim: int = 64
    #: Width of the learned per-node embedding; 0 removes it entirely.
    embedding_dim: int = 32
    protocols: tuple[str, ...] = ("random_pair", "drug_disjoint")
    negative_sampling: tuple[str, ...] = ("uniform", "degree_aware")

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigError("a profile needs a name")
        for field_name in ("seeds", "epochs", "hidden_dim"):
            if getattr(self, field_name) < 1:
                raise ConfigError(f"{field_name} must be at least 1")
        if self.embedding_dim < 0:
            raise ConfigError("embedding_dim must be 0 or more; 0 removes the table")
        for value in self.protocols:
            if value not in PROTOCOLS:
                raise ConfigError(
                    f"unknown protocol {value!r}; expected one of {sorted(PROTOCOLS)}"
                )
        for value in self.negative_sampling:
            if value not in NEGATIVE_SAMPLERS:
                raise ConfigError(
                    f"unknown negative sampler {value!r}; "
                    f"expected one of {sorted(NEGATIVE_SAMPLERS)}"
                )
        if not self.protocols:
            raise ConfigError("at least one protocol is needed")
        if not self.negative_sampling:
            raise ConfigError("at least one negative sampler is needed")


def load_config(path: Path) -> ExperimentConfig:
    """Read a profile, rejecting anything it does not understand."""
    if not path.exists():
        raise ConfigError(f"{path} does not exist")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping, got {type(raw).__name__}")
    return config_from_mapping(raw, source=str(path))


def config_from_mapping(raw: dict[str, Any], *, source: str = "<mapping>") -> ExperimentConfig:
    known = {field.name for field in fields(ExperimentConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(
            f"{source} has unknown keys {unknown}; expected some of {sorted(known)}"
        )
    values = dict(raw)
    for key in ("protocols", "negative_sampling"):
        if key in values:
            value = values[key]
            if isinstance(value, str):
                raise ConfigError(f"{key} must be a list, not a single string")
            values[key] = tuple(value)
    return ExperimentConfig(**values)
