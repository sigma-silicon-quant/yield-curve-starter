"""M8: hedge a 7y swap with 2y, 5y and 10y."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ycurve.hedging import (
    BP,
    discount_from_par,
    key_rate_dv01,
    key_rate_hats,
    par_on_grid,
    pca_exposure,
    solve_hedge,
    swap_pv,
    walk_forward,
)
from ycurve.history import HISTORY_FILE, load_history, yield_changes
from ycurve.pca import fit_pca

pytestmark = pytest.mark.m8
REAL = Path(__file__).parents[1] / HISTORY_FILE
H = (2.0, 5.0, 10.0)
World = tuple[pd.DataFrame, np.ndarray]


@pytest.fixture(scope="module")
def par(three_factor_world: World) -> np.ndarray:
    return par_on_grid(three_factor_world[0], 10.0)


def test_flat_par_curve_gives_flat_discounting() -> None:
    p = discount_from_par(np.full((1, 20), 0.04))
    np.testing.assert_allclose(p[0], 1.02 ** -np.arange(1.0, 21.0), rtol=1e-13)


def test_par_swaps_are_worth_zero(par: np.ndarray) -> None:
    for m in (2.0, 7.0, 10.0):
        np.testing.assert_allclose(swap_pv(par[:, round(2 * m) - 1], m, par), 0.0, atol=1e-14)


def test_receiver_gains_when_rates_fall(par: np.ndarray) -> None:
    assert np.all(swap_pv(par[:, 13], 7.0, par - BP) > 0)


def test_hats_sum_to_a_parallel_shift() -> None:
    hats = key_rate_hats(H, np.arange(1, 61) / 2)
    np.testing.assert_allclose(hats.sum(axis=0), 1.0)
    assert hats[1, 13] == pytest.approx(0.6)  # 7y belongs 60% to the 5y key, 40% to the 10y


def test_key_rates_sum_to_dv01(par: np.ndarray) -> None:
    keyed = key_rate_dv01(7.0, par, H)
    assert keyed.shape == (len(par), 3)
    parallel = key_rate_dv01(7.0, par, (7.0,))
    np.testing.assert_allclose(keyed.sum(axis=1), parallel[:, 0], rtol=1e-6)
    assert np.all(parallel < 0)


def test_par_swap_has_risk_only_at_its_own_maturity(par: np.ndarray) -> None:
    k = key_rate_dv01(7.0, par[:5], (2.0, 5.0, 7.0, 10.0))
    np.testing.assert_allclose(k[:, [0, 1, 3]], 0.0, atol=1e-10)


def test_solve_hedge_zeroes_every_exposure() -> None:
    target = np.array([1.0, -2.0, 0.5])
    hedges = np.array([[1.0, 0.2, 0.0], [0.1, 2.0, 0.3], [0.0, 0.4, 3.0]])
    n = solve_hedge(target, hedges)
    np.testing.assert_allclose(target + n @ hedges, 0.0, atol=1e-14)


def test_dv01_hedge_fails_on_a_twist_and_key_rates_do_not(par: np.ndarray) -> None:
    today = par[-1:]
    grid = np.arange(1, 21) / 2
    twist = 10 * BP * np.interp(grid, [2, 10], [-0.5, 0.5])

    def move(m: float) -> float:
        return float(swap_pv(today[:, round(2 * m) - 1], m, today + twist)[0])

    k = np.stack([key_rate_dv01(m, today, H)[0] for m in (7.0, *H)])
    by_dv01 = move(7.0) - k[0].sum() / k[3].sum() * move(10.0)
    n = solve_hedge(k[0], k[1:])
    by_keys = move(7.0) + sum(x * move(h) for x, h in zip(n, H, strict=True))
    assert abs(by_keys) < 0.02 * abs(by_dv01)


def test_three_factor_hedge_is_near_perfect_in_a_three_factor_world(
    three_factor_world: World,
) -> None:
    r = walk_forward(three_factor_world[0], window=250)
    sd = r.pnl.std()
    assert sd["pca3"] < 0.01 * sd["none"]
    assert sd["pca3"] < 0.2 * sd["key_rate"] < sd["dv01"]


def test_no_look_ahead(three_factor_world: World) -> None:
    lv = three_factor_world[0]
    cut = 600
    changed = lv.copy()
    changed.iloc[cut + 1 :] = changed.iloc[cut + 1 :].to_numpy()[::-1]
    a, b = walk_forward(lv, window=250), walk_forward(changed, window=250)
    # the P&L dated row cut+1 was hedged on row cut, before anything changed
    for m in a.weights:
        np.testing.assert_array_equal(
            a.weights[m].loc[: lv.index[cut + 1]], b.weights[m].loc[: lv.index[cut + 1]]
        )


def test_exposures_are_linear_in_the_loadings(three_factor_world: World, par: np.ndarray) -> None:
    lv = three_factor_world[0]
    p = fit_pca(yield_changes(lv))
    k = key_rate_dv01(7.0, par[-1:], list(p.tenors))
    e = pca_exposure(k, p, 3)
    assert e.shape == (1, 3)
    bumped = lv.iloc[-1:] + p.loadings[:, 0] / 100.0  # one unit of the first factor
    pv = swap_pv(par[-1:, 13], 7.0, par_on_grid(bumped, 10.0))
    assert pv[0] == pytest.approx(e[0, 0], rel=1e-3)


@pytest.mark.skipif(not REAL.exists(), reason="run scripts/get_history.py first")
def test_real_history_two_factors_beat_key_rates_out_of_sample() -> None:
    sd = walk_forward(load_history(REAL)).pnl.std()
    assert sd["pca2"] < sd["key_rate"] < sd["dv01"] < sd["none"]
    assert sd["pca3"] > sd["key_rate"]  # one ill-conditioned refit in 2019 costs it the lead
