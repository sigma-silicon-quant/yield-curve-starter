"""M7: PCA of curve moves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.multivariate.pca import PCA

from ycurve.history import HISTORY_FILE, load_history, yield_changes
from ycurve.pca import fit_pca

pytestmark = pytest.mark.m7
REAL = Path(__file__).parents[1] / HISTORY_FILE
World = tuple[pd.DataFrame, np.ndarray]


def test_changes_are_in_bp_and_do_not_overlap() -> None:
    lv = pd.DataFrame({2.0: [4.00, 4.01, 4.03, 4.00, 4.10]})
    np.testing.assert_allclose(yield_changes(lv)[2.0], [1.0, 2.0, -3.0, 10.0])
    np.testing.assert_allclose(yield_changes(lv, 2)[2.0], [3.0, 7.0])


def test_loadings_are_orthonormal_and_shares_sum_to_one(three_factor_world: World) -> None:
    p = fit_pca(yield_changes(three_factor_world[0]))
    np.testing.assert_allclose(p.loadings.T @ p.loadings, np.eye(8), atol=1e-12)
    assert p.shares.sum() == pytest.approx(1.0)
    assert np.all(np.diff(p.variances) <= 0)


def test_recovers_known_factors(three_factor_world: World) -> None:
    lv, w = three_factor_world
    p = fit_pca(yield_changes(lv))
    assert p.shares[:3].sum() == pytest.approx(1.0, abs=1e-10)
    # each estimated factor points the same way as the true one, sign included
    assert np.all(np.sum(p.loadings[:, :3] * w, axis=0) > 0.99)


def test_long_end_loads_positively(three_factor_world: World) -> None:
    assert np.all(fit_pca(yield_changes(three_factor_world[0])).loadings[-1] >= 0)


def test_scores_rebuild_the_moves(three_factor_world: World) -> None:
    ch = yield_changes(three_factor_world[0])
    p = fit_pca(ch)
    np.testing.assert_allclose(p.scores(ch) @ p.loadings.T, ch.to_numpy(), atol=1e-9)
    np.testing.assert_allclose(p.scores(ch).var(axis=0, ddof=1), p.variances, atol=1e-9)


def test_one_sd_move(three_factor_world: World) -> None:
    p = fit_pca(yield_changes(three_factor_world[0]))
    assert np.linalg.norm(p.one_sd_move(0)) == pytest.approx(np.sqrt(p.variances[0]))


def test_matches_statsmodels(three_factor_world: World) -> None:
    ch = yield_changes(three_factor_world[0])
    p = fit_pca(ch)
    ref = PCA(ch, standardize=False, demean=True)
    np.testing.assert_allclose(np.asarray(ref.eigenvals)[:3] / (len(ch) - 1), p.variances[:3])


@pytest.mark.skipif(not REAL.exists(), reason="run scripts/get_history.py first")
def test_real_treasury_history() -> None:
    p = fit_pca(yield_changes(load_history(REAL)))
    assert 0.80 < p.shares[0] < 0.90
    assert p.shares[:3].sum() > 0.97
    assert np.all(p.loadings[:, 0] > 0)  # level
    assert np.sum(np.diff(np.sign(p.loadings[:, 1])) != 0) == 1  # slope
    assert np.sum(np.diff(np.sign(p.loadings[:, 2])) != 0) == 2  # curvature
