from typing import Any

import numpy as np
import pytest

from ycurve.bootstrap import bootstrap, bootstrap_global, bootstrap_sequential, residuals
from ycurve.interpolation import SCHEMES, LinearZero, LogLinearDiscount, MonotoneConvex
from ycurve.market import sofr_instruments

pytestmark = pytest.mark.m3
T = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
Y = T * np.array([0.030, 0.032, 0.036, 0.040, 0.045, 0.047])
GRID = np.linspace(0.001, 9.999, 4001)


@pytest.mark.parametrize("name", SCHEMES)
def test_passes_through_nodes(name: str) -> None:
    f = SCHEMES[name](T, Y)
    np.testing.assert_allclose(f(T), Y, atol=1e-15)
    assert f(np.array([0.0]))[0] == 0.0


@pytest.mark.parametrize("name", SCHEMES)
def test_forward_is_the_derivative(name: str) -> None:
    f, h = SCHEMES[name](T, Y), 1e-6
    # stay away from the nodes, where some schemes have a kink
    t = GRID[np.min(np.abs(GRID[:, None] - np.concatenate([[0.0], T])), axis=1) > 1e-3]
    np.testing.assert_allclose(f.forward(t), (f(t + h) - f(t - h)) / (2 * h), atol=1e-8)


@pytest.mark.parametrize("name", SCHEMES)
def test_linear_y_gives_flat_forward(name: str) -> None:
    f = SCHEMES[name](T, 0.04 * T)
    np.testing.assert_allclose(f.forward(GRID), 0.04, atol=1e-13)


@pytest.mark.parametrize("name", SCHEMES)
def test_flat_forward_extrapolation(name: str) -> None:
    f = SCHEMES[name](T, Y)
    fw = f.forward(np.array([10.0, 12.0, 40.0]))
    np.testing.assert_allclose(fw, fw[0], atol=1e-15)
    assert f(np.array([15.0]))[0] == pytest.approx(Y[-1] + 5 * fw[0], rel=1e-14)


def test_log_linear_forwards_are_piecewise_flat() -> None:
    f = LogLinearDiscount(T, Y)
    np.testing.assert_allclose(f.forward(np.array([2.1, 2.9])), Y[3] - Y[2], atol=1e-15)


def test_linear_zero_forward_jumps() -> None:
    f = LinearZero(T, Y)
    before, after = f.forward(np.array([5.0 - 1e-9, 5.0]))
    assert abs(after - before) > 50e-4


def test_monotone_convex_forward_is_continuous() -> None:
    f = MonotoneConvex(T, Y)
    left, right = f.forward(T[:-1] - 1e-9), f.forward(T[:-1])
    np.testing.assert_allclose(left, right, atol=1e-7)


@pytest.mark.parametrize(
    "fwd",
    [
        [0.05, 0.001, 0.05, 0.001, 0.05, 0.001],
        [0.001, 0.06, 0.001, 0.06, 0.03, 0.0005],
        [0.03, 0.03, 0.0, 0.03, 0.05, 0.01],
    ],
)
def test_monotone_convex_keeps_forwards_positive(fwd: list[float]) -> None:
    y = np.cumsum(np.array(fwd) * np.diff(np.concatenate([[0.0], T])))
    assert MonotoneConvex(T, y).forward(GRID).min() >= -1e-12
    # the natural cubic spline does not: that is the point of the exercise
    assert SCHEMES["cubic"](T, y).forward(GRID).min() < 0


def test_monotone_convex_accepts_negative_rates() -> None:
    y = T * np.array([-0.005, -0.006, -0.004, -0.002, 0.001, 0.004])
    f = MonotoneConvex(T, y)
    np.testing.assert_allclose(f(T), y, atol=1e-15)


@pytest.mark.parametrize("name", [n for n in SCHEMES if SCHEMES[n].is_local])
def test_local_schemes_do_not_move_the_left(name: str) -> None:
    bumped = Y.copy()
    bumped[4] += 1e-3
    left = np.linspace(0.01, 3.0, 50)
    np.testing.assert_array_equal(SCHEMES[name](T, Y)(left), SCHEMES[name](T, bumped)(left))


@pytest.mark.parametrize("name", SCHEMES)
def test_every_scheme_reprices_the_market(name: str, raw: dict[str, Any]) -> None:
    ins = sofr_instruments(raw)
    curve = bootstrap(raw["as_of"], ins, SCHEMES[name])
    assert np.max(np.abs(residuals(curve, ins))) < 1e-12


def test_sequential_refuses_non_local_schemes(raw: dict[str, Any]) -> None:
    ins = sofr_instruments(raw)
    with pytest.raises(ValueError, match="not local"):
        bootstrap_sequential(raw["as_of"], ins, MonotoneConvex)
    bootstrap_global(raw["as_of"], ins, MonotoneConvex)
