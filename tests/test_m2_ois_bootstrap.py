import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ycurve.bootstrap import (
    BootstrapError,
    bootstrap,
    bootstrap_global,
    bootstrap_sequential,
    residuals,
)
from ycurve.conventions import EUR_ESTR_OIS, INR_MIBOR_OIS, USD_SOFR_OIS
from ycurve.curve import DiscountCurve
from ycurve.instruments import OISwap, SofrFuture, sofr_convexity
from ycurve.market import Market, ois_instruments, sofr_instruments

pytestmark = pytest.mark.m2
QL = json.loads((Path(__file__).parent / "data" / "quantlib_reference.json").read_text())


def _max_bp(curve: DiscountCurve, name: str) -> float:
    t = np.array([float(k) for k in QL[name]])
    return float(np.max(np.abs(curve.zero(t) - np.array(list(QL[name].values())))) * 1e4)


def test_swap_dates_and_payment_lag(raw: dict[str, Any]) -> None:
    s = OISwap(raw["as_of"], "2Y", USD_SOFR_OIS, 0.046)
    assert s.dates == (date(2026, 12, 22), date(2027, 12, 22), date(2028, 12, 22))
    # two business days after Friday 22 Dec 2028, over the weekend and Christmas Monday
    assert s.pays == (date(2027, 12, 27), date(2028, 12, 27))


def test_payment_frequency_rule(raw: dict[str, Any]) -> None:
    # MIBOR: a single payment up to one year, semi-annual beyond
    assert len(OISwap(raw["as_of"], "1Y", INR_MIBOR_OIS, 0.06).pays) == 1
    assert len(OISwap(raw["as_of"], "2Y", INR_MIBOR_OIS, 0.06).pays) == 4


def test_float_leg_telescopes_without_lag(raw: dict[str, Any]) -> None:
    s = OISwap(raw["as_of"], "5Y", INR_MIBOR_OIS, 0.06)
    c = DiscountCurve(raw["as_of"], [1.0, 5.0], [0.05, 0.31])
    p = c.df([s.dates[0], s.dates[-1]])
    assert s.float_pv(c) == pytest.approx(p[0] - p[1], rel=1e-13)


def test_sofr_curve_reprices_every_quote(raw: dict[str, Any]) -> None:
    ins = sofr_instruments(raw)
    curve = bootstrap_sequential(raw["as_of"], ins)
    assert np.max(np.abs(residuals(curve, ins))) < 1e-12


def test_sequential_equals_global(raw: dict[str, Any]) -> None:
    ins = sofr_instruments(raw)
    a = bootstrap_sequential(raw["as_of"], ins)
    b = bootstrap_global(raw["as_of"], ins)
    np.testing.assert_allclose(a.interp.y, b.interp.y, atol=1e-12)


def test_sofr_matches_quantlib(raw: dict[str, Any]) -> None:
    curve = bootstrap(raw["as_of"], sofr_instruments(raw, use_futures=False))
    assert _max_bp(curve, "USD SOFR OIS") < 1e-4


def test_estr_and_mibor_match_quantlib(raw: dict[str, Any]) -> None:
    estr = bootstrap(raw["as_of"], ois_instruments(raw, "eur_estr", EUR_ESTR_OIS))
    mibor = bootstrap(raw["as_of"], ois_instruments(raw, "inr_mibor", INR_MIBOR_OIS))
    assert _max_bp(estr, "EUR ESTR OIS") < 1e-4
    assert _max_bp(mibor, "INR MIBOR OIS") < 1e-4


def test_par_swap_has_zero_pv(mkt: Market) -> None:
    s = OISwap(mkt.as_of, "8Y", USD_SOFR_OIS, 0.0)
    par = s.with_quote(s.model_quote(mkt.sofr))
    assert par.pv(mkt.sofr, notional=1e8) == pytest.approx(0.0, abs=1e-5)


def test_receiver_gains_when_rates_fall(mkt: Market) -> None:
    s = OISwap(mkt.as_of, "5Y", USD_SOFR_OIS, 0.045)
    low, high = (DiscountCurve.flat(mkt.as_of, r) for r in (0.03, 0.06))
    assert s.pv(low) > 0 > s.pv(high)


def test_future_dates_follow_the_start_month() -> None:
    f = SofrFuture.from_price(date(2026, 12, 18), 2027, 12, 95.4, 0.009)
    assert f.start == date(2027, 12, 15)
    assert f.end == date(2028, 3, 15)
    assert f.quote == pytest.approx(0.046)


def test_convexity_matches_ho_lee_simulation() -> None:
    sigma, t0, t1 = 0.05, 2.0, 2.25  # exaggerated vol so the effect dwarfs the noise
    d, n = t1 - t0, 200_000
    z = np.random.default_rng(7).standard_normal((2, n))
    integral = d * np.sqrt(t0) * z[0] + np.sqrt(d**3 / 3) * z[1]
    drift = sigma**2 * (t1**3 - t0**3) / 6
    # antithetic pairs; forward P(T0)/P(T1) = 1 under a zero initial curve
    x = 0.5 * (np.exp(drift + sigma * integral) + np.exp(drift - sigma * integral))
    se = x.std(ddof=1) / np.sqrt(n)
    assert abs(x.mean() - np.exp(sofr_convexity(t0, t1, sigma))) < 3 * se


def test_convexity_sign_and_growth() -> None:
    c = [sofr_convexity(t, t + 0.25, 0.009) / 0.25 * 1e4 for t in (0.25, 1.0, 5.0)]
    assert 0 < c[0] < c[1] < c[2]
    assert sofr_convexity(1.0, 1.25, 0.0) == 0.0


def test_futures_rate_is_above_the_forward(mkt: Market) -> None:
    f = SofrFuture(mkt.as_of, 2027, 12, 0.0, sigma=0.009)
    flat_vol = SofrFuture(mkt.as_of, 2027, 12, 0.0, sigma=0.0)
    assert f.model_quote(mkt.sofr) > flat_vol.model_quote(mkt.sofr)


def test_bootstrap_errors(raw: dict[str, Any]) -> None:
    asof = raw["as_of"]
    s = OISwap(asof, "5Y", USD_SOFR_OIS, 0.04)
    with pytest.raises(ValueError, match="share the pillar"):
        bootstrap(asof, [s, s])
    with pytest.raises(ValueError, match="no instruments"):
        bootstrap(asof, [])
    with pytest.raises(BootstrapError):
        bootstrap(asof, [s.with_quote(4.0)])  # 400%: a percent/decimal slip
