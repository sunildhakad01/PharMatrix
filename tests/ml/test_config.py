"""Experiment profiles, and the typos they must refuse."""

from __future__ import annotations

from pathlib import Path

import pytest

from pharmatrix.config import (
    ConfigError,
    ExperimentConfig,
    config_from_mapping,
    load_config,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize("name", ["lightweight", "research"])
def test_shipped_profiles_load(name: str) -> None:
    config = load_config(CONFIGS / f"{name}.yaml")
    assert config.name == name
    assert config.seeds >= 1


def test_the_research_profile_sweeps_everything_the_tables_report() -> None:
    """The published tables are a 4-way sweep; the profile must match them."""
    config = load_config(CONFIGS / "research.yaml")
    assert set(config.protocols) == {"random_pair", "drug_disjoint"}
    assert set(config.negative_sampling) == {"uniform", "degree_aware"}
    assert config.seeds == 3


def test_the_lightweight_profile_uses_degree_aware_negatives() -> None:
    """Even the smoke profile must not measure popularity by default."""
    config = load_config(CONFIGS / "lightweight.yaml")
    assert config.negative_sampling == ("degree_aware",)


def test_a_mistyped_key_is_rejected_rather_than_ignored() -> None:
    """The expensive bug: a run that completes and silently ignores a setting."""
    with pytest.raises(ConfigError, match="unknown keys"):
        config_from_mapping({"name": "x", "epoch": 10})


def test_a_string_where_a_list_belongs_is_rejected() -> None:
    """ "random_pair" would otherwise iterate as characters."""
    with pytest.raises(ConfigError, match="must be a list"):
        config_from_mapping({"name": "x", "protocols": "random_pair"})


def test_an_unknown_protocol_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown protocol"):
        config_from_mapping({"name": "x", "protocols": ["nonsense"]})


def test_an_unknown_negative_sampler_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown negative sampler"):
        config_from_mapping({"name": "x", "negative_sampling": ["nonsense"]})


@pytest.mark.parametrize("field", ["seeds", "epochs", "hidden_dim"])
def test_non_positive_settings_are_rejected(field: str) -> None:
    with pytest.raises(ConfigError, match="at least 1"):
        config_from_mapping({"name": "x", field: 0})


def test_zero_embedding_dim_is_allowed_because_it_means_no_table() -> None:
    assert config_from_mapping({"name": "x", "embedding_dim": 0}).embedding_dim == 0


def test_negative_embedding_dim_is_rejected() -> None:
    with pytest.raises(ConfigError, match="0 or more"):
        config_from_mapping({"name": "x", "embedding_dim": -1})


def test_an_empty_protocol_list_is_rejected() -> None:
    """A sweep over nothing writes an empty results file and looks like a pass."""
    with pytest.raises(ConfigError, match="at least one protocol"):
        ExperimentConfig(name="x", protocols=())


def test_a_missing_file_says_so(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(tmp_path / "absent.yaml")


def test_a_non_mapping_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- one\n- two\n")
    with pytest.raises(ConfigError, match="must contain a mapping"):
        load_config(path)


def test_repository_metadata_files_are_valid() -> None:
    """CITATION.cff and the issue templates are parsed by GitHub, not by us.

    A malformed one degrades silently: the citation widget disappears, or a
    template stops being offered, and nothing fails locally.
    """
    import yaml

    root = CONFIGS.parent
    citation = yaml.safe_load((root / "CITATION.cff").read_text())
    assert citation["cff-version"] == "1.2.0"
    assert citation["title"].startswith("PharMatrix:")
    assert citation["authors"], "a citation needs an author"

    for template in sorted((root / ".github" / "ISSUE_TEMPLATE").glob("*.yml")):
        parsed = yaml.safe_load(template.read_text())
        assert isinstance(parsed, dict), template
        if template.name != "config.yml":
            assert parsed.get("name"), f"{template} needs a name"
            assert parsed.get("body"), f"{template} needs a body"
