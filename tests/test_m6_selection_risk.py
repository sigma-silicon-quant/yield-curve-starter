from typing import Any

import numpy as np
import pytest

from ycurve.bootstrap import bootstrap
from ycurve.conventions import USD_SOFR_OIS
from ycurve.curve import Curve
from ycurve.instruments import OISwap
from ycurve.interpolation import LogLinearDiscount, MonotoneConvex
from ycurve.market import Market, sofr_instruments
from ycurve.risk import (
    irrbb_shift,
    par_dv01,
    par_dv01_jacobian,
    parallel_dv01,
    zero_dv01,
)
from ycurve.selection import CURVES, Collateral, Purpose, Request, choose

pytestmark = pytest.mark.m6
D, P, C = Purpose.DERIVATIVE_PV, Purpose, Collateral


@pytest.mark.parametrize(
    ("req", "discount", "projection"),
    [
        (Request(D, "USD", "SOFR"), "USD-SOFR", "USD-SOFR"),
        (Request(D, "EUR", "EURIBOR6M"), "EUR-ESTR", "EUR-EURIBOR6M"),
        (Request(D, "EUR", "EURIBOR3M", C.CASH_CSA), "EUR-ESTR", "EUR-EURIBOR3M"),
        (
            Request(D, "EUR", "EURIBOR6M", C.CASH_CSA, "USD"),
            "EUR-VIA-USD-COLLATERAL",
            "EUR-EURIBOR6M",
        ),
        (Request(D, "USD", "TERM-SOFR", C.NONE), "USD-SOFR", "USD-TERM-SOFR"),
        (Request(D, "INR", "MIBOR"), "INR-MIBOR-OIS", "INR-MIBOR-OIS"),
        (Request(P.BOND_RELATIVE_VALUE), "USD-TREASURY", None),
        (Request(P.CREDIT_BOND, "GBP"), "GBP-SONIA", None),
        (Request(P.BOND_FORWARD), "REPO", None),
        (Request(P.LOAN_PRICING, "USD", "TERM-SOFR"), "BANK-FUNDING", "USD-TERM-SOFR"),
        (Request(P.IRRBB_EVE, "EUR"), "EUR-ESTR", None),
        (Request(P.FRTB_GIRR), "USD-SOFR", None),
        (Request(P.PENSION, "GBP"), "AA-CORPORATE", None),
        (Request(P.PENSION, "EUR", deep_corporate_market=False), "EUR-BUND", None),
        (Request(P.PENSION, "INR"), "INR-GSEC", None),
        (Request(P.INSURANCE_IFRS17, "EUR"), "EUR-ESTR", None),
        (Request(P.INSURANCE_SOLVENCY2, "EUR"), "EIOPA-RFR", None),
    ],
)
def test_choose(req: Request, discount: str, projection: str | None) -> None:
    ch = choose(req)
    assert (ch.discount, ch.projection) == (discount, projection)
    assert len(ch.why) > 40
    assert ch.discount in CURVES or "-VIA-" in ch.discount


def test_uncollateralised_trades_carry_xva() -> None:
    assert choose(Request(D, collateral=C.NONE)).adjustments == ("CVA", "DVA", "FVA")
    assert choose(Request(D)).adjustments == ()


@pytest.mark.parametrize(
    "req",
    [
        Request(D, "USD", "USD-LIBOR-3M"),
        Request(D, "USD", "EURIBOR6M"),
        Request(D, "CHF"),
        Request(P.INSURANCE_SOLVENCY2, "INR"),
    ],
)
def test_choose_rejects_nonsense(req: Request) -> None:
    with pytest.raises(ValueError):
        choose(req)


def _swap(m: Market) -> OISwap:
    return OISwap(m.as_of, "10Y", USD_SOFR_OIS, 0.046)


def test_par_swap_risk_sits_on_its_own_quote(raw: dict[str, Any], mkt: Market) -> None:
    ins, s = sofr_instruments(raw), _swap(mkt)

    def pv(c: Curve) -> float:
        return s.pv(c, notional=1e6)

    risk = par_dv01(mkt.as_of, ins, pv)
    k = next(j for j, i in enumerate(ins) if getattr(i, "tenor", "") == "10Y")
    assert risk[k] == pytest.approx(-s.annuity(mkt.sofr) * 100, rel=1e-6)
    assert np.max(np.abs(np.delete(risk, k))) < 1e-6 * abs(risk[k])


@pytest.mark.parametrize("scheme", [None, MonotoneConvex])
def test_jacobian_risk_equals_bump_and_rebuild(raw: dict[str, Any], scheme: Any) -> None:
    ins = sofr_instruments(raw)
    kw = {"scheme": scheme} if scheme else {}
    curve = bootstrap(raw["as_of"], ins, **kw)
    s = OISwap(raw["as_of"], "8Y", USD_SOFR_OIS, 0.03)

    def pv(c: Curve) -> float:
        return s.pv(c, notional=1e6)

    # a tiny bump, because monotone convex has kinks: see the next test
    bump = par_dv01(raw["as_of"], ins, pv, bump=1e-6, **kw)
    jac = par_dv01_jacobian(curve, ins, pv)
    np.testing.assert_allclose(jac, bump, atol=1e-4 * np.max(np.abs(jac)))


def test_monotone_convex_risk_depends_on_bump_size(raw: dict[str, Any]) -> None:
    """Not a bug: Hagan-West switches region as node forwards move by a basis point."""
    ins = sofr_instruments(raw)
    k = next(j for j, i in enumerate(ins) if getattr(i, "tenor", "") == "10Y")
    s = OISwap(raw["as_of"], "8Y", USD_SOFR_OIS, 0.03)
    asymmetry = {}
    for scheme in (LogLinearDiscount, MonotoneConvex):
        pv = []
        for b in (-1.0, 0.0, 1.0):
            q = [*ins]
            q[k] = ins[k].with_quote(ins[k].quote + b * 1e-4)
            pv.append(s.pv(bootstrap(raw["as_of"], q, scheme), notional=1e6))
        up, down = pv[2] - pv[1], pv[1] - pv[0]
        asymmetry[scheme] = abs(up - down) / abs(down)
    assert asymmetry[LogLinearDiscount] < 0.01
    assert asymmetry[MonotoneConvex] > 0.10


def test_zero_buckets_sum_to_parallel(mkt: Market) -> None:
    s = _swap(mkt)

    def pv(c: Curve) -> float:
        return s.pv(c, notional=1e6)

    buckets = zero_dv01(mkt.sofr, pv)
    assert buckets.sum() == pytest.approx(parallel_dv01(mkt.sofr, pv), rel=1e-6)
    assert abs(buckets[6]) > 0.9 * abs(buckets).sum() * 0.8  # the 10y tenor dominates


def test_irrbb_shapes() -> None:
    t = np.array([0.0, 4.0, 1e6])
    e = np.exp(-1.0)
    np.testing.assert_allclose(irrbb_shift("parallel_up")(t) * 1e4, [200, 200, 200])
    np.testing.assert_allclose(irrbb_shift("short_up")(t) * 1e4, [300, 300 * e, 0], atol=1e-9)
    st = irrbb_shift("steepener")(t) * 1e4
    np.testing.assert_allclose(st, [-195, -195 * e + 202.5 * (1 - e), 202.5], atol=1e-9)
    fl = irrbb_shift("flattener", "EUR")(t) * 1e4
    np.testing.assert_allclose(fl[[0, 2]], [280, -120], atol=1e-9)
