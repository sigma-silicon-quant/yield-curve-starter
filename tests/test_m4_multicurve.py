import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ycurve.bootstrap import bootstrap, residuals
from ycurve.conventions import EUR_ESTR_OIS, EUR_EURIBOR6M_SWAP
from ycurve.instruments import IborSwap, XccyBasisSwap
from ycurve.market import Market, euribor_instruments, xccy_instruments

pytestmark = pytest.mark.m4
QL = json.loads((Path(__file__).parent / "data" / "quantlib_reference.json").read_text())


def test_euribor_swaps_reprice_with_estr_discounting(raw: dict[str, Any], mkt: Market) -> None:
    err = residuals(mkt.euribor6m, euribor_instruments(raw), mkt.estr)
    assert np.max(np.abs(err)) < 1e-12


def test_projection_curve_matches_quantlib(mkt: Market) -> None:
    ref = QL["EUR EURIBOR 6M (ESTR-discounted)"]
    z = mkt.euribor6m.zero(np.array([float(k) for k in ref]))
    np.testing.assert_allclose(z, list(ref.values()), atol=1e-8)


def test_fixed_leg_is_annual_and_float_leg_semiannual(mkt: Market) -> None:
    s = IborSwap(mkt.as_of, "5Y", EUR_EURIBOR6M_SWAP, 0.03)
    assert (len(s.fixed_dates), len(s.float_dates)) == (6, 11)


def test_projection_forwards_sit_above_ois(mkt: Market) -> None:
    s = IborSwap(mkt.as_of, "30Y", EUR_EURIBOR6M_SWAP, 0.03)
    for a, b in zip(s.float_dates[:-1], s.float_dates[1:], strict=True):
        dc = EUR_EURIBOR6M_SWAP.float_day_count
        assert mkt.euribor6m.forward_rate(a, b, dc) > mkt.estr.forward_rate(a, b, dc)


def test_par_swap_is_zero_under_its_own_discounting_only(raw: dict[str, Any], mkt: Market) -> None:
    """Both set-ups reprice the par swap; they disagree on the off-market one."""
    ins = euribor_instruments(raw)
    single = bootstrap(mkt.as_of, ins)  # pre-2008 style: one curve does both jobs
    par = next(i for i in ins if getattr(i, "tenor", "") == "10Y")
    assert isinstance(par, IborSwap)
    assert par.pv(mkt.euribor6m, mkt.estr) == pytest.approx(0, abs=1e-12)
    assert par.pv(single) == pytest.approx(0, abs=1e-12)
    old = par.with_quote(par.quote + 0.02)
    gap = old.pv(mkt.euribor6m, mkt.estr) - old.pv(single)
    # receiving above-market fixed: lower discount rates make it worth more
    assert gap == pytest.approx(0.02 * (par.annuity(mkt.estr) - par.annuity(single)), abs=1e-12)
    assert gap > 0


def test_xccy_quotes_reprice(raw: dict[str, Any], mkt: Market) -> None:
    ins = xccy_instruments(raw, mkt.estr)
    assert np.max(np.abs(residuals(mkt.eur_usd_collateral, ins))) < 1e-12


def test_zero_basis_means_discounting_at_estr(mkt: Market) -> None:
    """If EUR flows are discounted at ESTR itself, the fair basis is exactly zero."""
    for k in ("1Y", "5Y", "10Y"):
        s = XccyBasisSwap(mkt.as_of, k, EUR_ESTR_OIS, 0.0, mkt.estr)
        assert s.model_quote(mkt.estr) == pytest.approx(0.0, abs=1e-15)


def test_negative_basis_lowers_the_eur_discount_rate(mkt: Market) -> None:
    t = np.array([2.0, 5.0, 10.0, 20.0])
    diff = (mkt.eur_usd_collateral.zero(t) - mkt.estr.zero(t)) * 1e4
    assert np.all(diff < 0)
    # the zero-rate gap is close to the quoted basis (rate day count differs slightly)
    np.testing.assert_allclose(diff, [-9, -14, -20, -25], atol=1.5)
