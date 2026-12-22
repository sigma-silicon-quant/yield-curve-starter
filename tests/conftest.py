from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ycurve.market import Market, build_market, load_snapshot


@pytest.fixture(scope="session")
def raw() -> dict[str, Any]:
    return load_snapshot()


@pytest.fixture(scope="session")
def mkt(raw: dict[str, Any]) -> Market:
    return build_market(raw)


@pytest.fixture(scope="session")
def three_factor_world() -> tuple[pd.DataFrame, np.ndarray]:
    """Simulated par yields (percent) driven by exactly three orthogonal factors, and those factors.

    Simulated, so the right answer is known. The real history is not needed to run the tests.
    """
    ten = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
    raw = np.stack([np.ones(8), np.log(ten), (np.log(ten) - 1.8) ** 2], axis=1)
    w, _ = np.linalg.qr(raw)
    w = w * np.sign(w[-1])
    rng = np.random.default_rng(7)
    moves = rng.normal(size=(900, 3)) * np.array([13.0, 5.0, 2.0])
    moves -= 0.02 * np.cumsum(moves, axis=0)  # keep the levels from wandering off
    levels = 4.0 + 0.2 * np.log(ten) + np.cumsum(moves @ w.T, axis=0) / 100.0
    days = pd.bdate_range("2020-01-01", periods=900)
    return pd.DataFrame(levels, index=days, columns=pd.Index(ten, name="tenor")), w


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark tests ``pending`` until their milestone is listed as completed in pyproject.toml."""
    cfg = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    done = set(cfg["tool"]["ycurve"]["completed_milestones"])
    for item in items:
        milestones = {
            m.name for m in item.iter_markers() if m.name in {f"m{k}" for k in range(1, 9)}
        }
        if not milestones <= done:
            item.add_marker(pytest.mark.pending)
