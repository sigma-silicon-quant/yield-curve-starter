from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest

from ycurve.market import Market, build_market, load_snapshot


@pytest.fixture(scope="session")
def raw() -> dict[str, Any]:
    return load_snapshot()


@pytest.fixture(scope="session")
def mkt(raw: dict[str, Any]) -> Market:
    return build_market(raw)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark tests ``pending`` until their milestone is listed as completed in pyproject.toml."""
    cfg = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    done = set(cfg["tool"]["ycurve"]["completed_milestones"])
    for item in items:
        milestones = {
            m.name for m in item.iter_markers() if m.name in {f"m{k}" for k in range(1, 7)}
        }
        if not milestones <= done:
            item.add_marker(pytest.mark.pending)
