"""Load the committed market snapshot and turn it into instruments and curves."""

from __future__ import annotations

import os
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from ycurve.bootstrap import bootstrap
from ycurve.conventions import (
    EUR_ESTR_OIS,
    EUR_EURIBOR6M_SWAP,
    INR_MIBOR_OIS,
    USD_SOFR_OIS,
    OISConvention,
)
from ycurve.curve import Curve, DiscountCurve, ShiftedCurve
from ycurve.government import TreasuryPar
from ycurve.instruments import (
    IborDeposit,
    IborSwap,
    Instrument,
    OISwap,
    OvernightDeposit,
    SofrFuture,
    XccyBasisSwap,
)
from ycurve.interpolation import Interpolator, LogLinearDiscount, MonotoneConvex

SNAPSHOT = "market_2026-12-18.yaml"


def _find_data() -> Path:
    """``$YCURVE_DATA``, else ./data, else the repository's data folder."""
    env = os.environ.get("YCURVE_DATA")
    candidates = [Path(env)] if env else []
    candidates += [Path.cwd() / "data", Path(__file__).resolve().parents[2] / "data"]
    for c in candidates:
        if (c / SNAPSHOT).is_file():
            return c / SNAPSHOT
    raise FileNotFoundError(f"{SNAPSHOT} not found in {[str(c) for c in candidates]}")


def load_snapshot(path: Path | None = None) -> dict[str, Any]:
    """The raw YAML snapshot."""
    data: dict[str, Any] = yaml.safe_load((path or _find_data()).read_text())
    return data


def sofr_instruments(raw: dict[str, Any], use_futures: bool = True) -> list[Instrument]:
    """Overnight fixing, short OIS, 3M futures, then long OIS, in pillar order."""
    asof, q, conv = raw["as_of"], raw["usd_sofr"], USD_SOFR_OIS
    out: list[Instrument] = [OvernightDeposit(asof, conv, q["overnight"] / 100)]
    out += [OISwap(asof, k, conv, v / 100) for k, v in q["ois_short"].items()]
    if use_futures:
        vol = q["futures_vol_bp"] * 1e-4
        out += [SofrFuture.from_price(asof, y, m, p, vol) for y, m, p in q["futures"]]
    out += [OISwap(asof, k, conv, v / 100) for k, v in q["ois_long"].items()]
    return out


def ois_instruments(raw: dict[str, Any], key: str, conv: OISConvention) -> list[Instrument]:
    """Overnight fixing plus a strip of OIS."""
    asof, q = raw["as_of"], raw[key]
    out: list[Instrument] = [OvernightDeposit(asof, conv, q["overnight"] / 100)]
    return out + [OISwap(asof, k, conv, v / 100) for k, v in q["ois"].items()]


def euribor_instruments(raw: dict[str, Any]) -> list[Instrument]:
    """6M EURIBOR fixing and swaps."""
    asof, q, conv = raw["as_of"], raw["eur_euribor6m"], EUR_EURIBOR6M_SWAP
    out: list[Instrument] = [IborDeposit(asof, conv, q["fixing"] / 100)]
    return out + [IborSwap(asof, k, conv, v / 100) for k, v in q["swaps"].items()]


def xccy_instruments(raw: dict[str, Any], estr: Curve) -> list[Instrument]:
    """EUR/USD basis swaps."""
    return [
        XccyBasisSwap(raw["as_of"], k, EUR_ESTR_OIS, v * 1e-4, estr)
        for k, v in raw["eurusd_basis_bp"].items()
    ]


def treasury_instruments(raw: dict[str, Any]) -> list[Instrument]:
    """Treasury par yields."""
    return [TreasuryPar(float(t), y / 100) for t, y in raw["treasury_par"]]


class Market:
    """Every curve in the project, from one snapshot. Each is built on first use and cached."""

    def __init__(self, raw: dict[str, Any], scheme: type[Interpolator] = LogLinearDiscount) -> None:
        self.raw = raw
        self.as_of: date = raw["as_of"]
        self.scheme = scheme

    @cached_property
    def sofr(self) -> DiscountCurve:
        """USD SOFR OIS curve, with futures."""
        return bootstrap(self.as_of, sofr_instruments(self.raw), self.scheme)

    @cached_property
    def estr(self) -> DiscountCurve:
        """EUR ESTR OIS curve."""
        ins = ois_instruments(self.raw, "eur_estr", EUR_ESTR_OIS)
        return bootstrap(self.as_of, ins, self.scheme)

    @cached_property
    def mibor(self) -> DiscountCurve:
        """INR MIBOR OIS curve."""
        ins = ois_instruments(self.raw, "inr_mibor", INR_MIBOR_OIS)
        return bootstrap(self.as_of, ins, self.scheme)

    @cached_property
    def euribor6m(self) -> DiscountCurve:
        """6M EURIBOR projection curve, discounting at ESTR."""
        ins = euribor_instruments(self.raw)
        return bootstrap(self.as_of, ins, self.scheme, discount=self.estr)

    @cached_property
    def eur_usd_collateral(self) -> DiscountCurve:
        """Discount curve for EUR cash flows collateralised in USD cash."""
        return bootstrap(self.as_of, xccy_instruments(self.raw, self.estr), self.scheme)

    @cached_property
    def treasury(self) -> DiscountCurve:
        """Treasury zero curve; always monotone convex, as the Treasury does it."""
        return bootstrap(self.as_of, treasury_instruments(self.raw), MonotoneConvex)

    @cached_property
    def funding(self) -> ShiftedCurve:
        """The bank's own term funding curve: SOFR plus a spread."""
        return self._spread("bank_funding_spread_bp")

    @cached_property
    def aa_corporate(self) -> ShiftedCurve:
        """AA corporate curve: SOFR plus a spread."""
        return self._spread("aa_corporate_spread_bp")

    def _spread(self, key: str) -> ShiftedCurve:
        s = self.raw[key]
        return ShiftedCurve.from_spreads(self.sofr, list(s), [v * 1e-4 for v in s.values()])


def build_market(
    raw: dict[str, Any] | None = None, scheme: type[Interpolator] = LogLinearDiscount
) -> Market:
    """The market on the committed snapshot, or on ``raw``."""
    return Market(raw or load_snapshot(), scheme)
