"""The report must stay in step with the results it claims to summarise."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pharmatrix.reporting.report import Sources, build_report

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs" / "technical_report.md"


def _sources() -> Sources:
    return Sources.load(ROOT / "reports", ROOT / "frontend" / "public" / "model")


@pytest.mark.skipif(not REPORT.exists(), reason="report not built")
def test_committed_report_matches_the_results_files() -> None:
    """Catches a figure edited by hand, or results re-run without rebuilding."""
    assert REPORT.read_text() == build_report(_sources()), (
        "docs/technical_report.md is stale; run python scripts/build_report.py"
    )


@pytest.mark.skipif(not REPORT.exists(), reason="report not built")
def test_headline_numbers_come_from_the_exported_model() -> None:
    """The report's own figures must trace back to a file, not to prose."""
    evaluation = json.loads(
        (ROOT / "frontend" / "public" / "model" / "evaluation.json").read_text()
    )
    text = REPORT.read_text()
    assert f"{float(evaluation['test_auroc']):.4f}" in text
    assert f"{int(evaluation['num_parameters']):,}" in text


@pytest.mark.skipif(not REPORT.exists(), reason="report not built")
def test_the_report_states_its_limitations() -> None:
    """A report that drops its caveats would still build and still be wrong."""
    text = REPORT.read_text().lower()
    for required in (
        "not a clinical decision aid",
        "class-level rules",
        "not verified non-interactions",
        "unexplained",
    ):
        assert required in text, f"the report no longer says: {required}"


def test_missing_results_fail_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run its experiment first"):
        Sources.load(tmp_path, tmp_path)
