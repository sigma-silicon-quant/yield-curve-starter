from datetime import date
from typing import Any

import numpy as np
import pytest

from ycurve.bootstrap import residuals
from ycurve.curve import DiscountCurve, ShiftedCurve
from ycurve.government import Bond, NSSCurve, TreasuryPar, fit_nss
from ycurve.market import Market, treasury_instruments

pytestmark = pytest.mark.m5
REF = date(2026, 12, 18)
TRUE = NSSCurve((0.055, -0.012, -0.010, 0.012), (1.5, 9.0))


def test_treasury_par_yields_reprice(raw: dict[str, Any], mkt: Market) -> None:
    assert np.max(np.abs(residuals(mkt.treasury, treasury_instruments(raw)))) < 1e-12


def test_flat_par_curve_is_flat_zero_curve() -> None:
    c = DiscountCurve.flat(REF, 2 * np.log1p(0.05 / 2))
    for m in (1.0, 5.0, 30.0):
        assert TreasuryPar(m, 0.0).model_quote(c) == pytest.approx(0.05, abs=1e-14)


def test_zero_is_above_par_when_the_curve_slopes_up(mkt: Market) -> None:
    z10 = float(mkt.treasury.zero(10.0, comp=2))
    assert z10 > 0.0498  # the 10y par yield in the snapshot


def test_bond_price_yield_round_trip() -> None:
    b = Bond(7.3, 0.0425)
    p = b.price_from_yield(0.051)
    assert b.yield_from_price(p) == pytest.approx(0.051, abs=1e-12)
    assert Bond(10.0, 0.05).price_from_yield(0.05) == pytest.approx(100.0, abs=1e-10)


def test_accrued_interest() -> None:
    assert Bond(10.0, 0.05).accrued == pytest.approx(0.0, abs=1e-12)
    assert Bond(9.75, 0.05).accrued == pytest.approx(1.25, abs=1e-12)  # a quarter of a year


def test_z_spread_recovers_a_known_spread(mkt: Market) -> None:
    b = Bond(12.5, 0.06)
    wide = ShiftedCurve(mkt.sofr, lambda t: np.full_like(t, 0.0123))
    assert b.z_spread(b.dirty_price(wide), mkt.sofr) == pytest.approx(0.0123, abs=1e-12)


def test_nss_limits() -> None:
    assert TRUE.zero(1e-7)[0] == pytest.approx(0.055 - 0.012, abs=1e-8)
    assert TRUE.zero(1e7)[0] == pytest.approx(0.055, abs=1e-6)


def test_nss_fit_recovers_a_nss_curve() -> None:
    bonds = [Bond(m, 0.03 + 0.001 * k) for k, m in enumerate(np.linspace(0.8, 30, 25))]
    fit = fit_nss(bonds, [float(b.cashflows()[1] @ TRUE.df_t(b.cashflows()[0])) for b in bonds])
    t = np.linspace(1, 30, 60)
    # parameters are not unique, the curve is
    np.testing.assert_allclose(fit.zero(t), TRUE.zero(t), atol=0.05e-4)


def test_nss_flags_a_cheap_bond() -> None:
    rng = np.random.default_rng(3)
    bonds = [Bond(m, 0.045) for m in np.linspace(1.2, 29.7, 30)]
    noise = rng.normal(0, 1e-4, 30)
    noise[12] += 12e-4  # 12bp cheap
    prices = [
        b.price_from_yield(
            b.yield_from_price(float(b.cashflows()[1] @ TRUE.df_t(b.cashflows()[0]))) + e
        )
        for b, e in zip(bonds, noise, strict=True)
    ]
    fit = fit_nss(bonds, prices)
    resid = [
        b.yield_from_price(p)
        - b.yield_from_price(float(b.cashflows()[1] @ fit.df_t(b.cashflows()[0])))
        for b, p in zip(bonds, prices, strict=True)
    ]
    assert int(np.argmax(resid)) == 12
    assert 8e-4 < resid[12] < 14e-4
