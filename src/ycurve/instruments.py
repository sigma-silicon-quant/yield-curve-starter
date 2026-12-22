r"""Curve instruments: each knows its market quote and how to recompute it from a curve.

The bootstrap needs only three things from an instrument: ``quote`` (decimal rate),
``pillar_t`` (the last time its price depends on) and ``model_quote(curve, discount)``.
``curve`` is the curve being built; ``discount`` is a separate discount curve if there is one,
otherwise the instrument discounts on ``curve`` itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Protocol, Self

import numpy as np

from ycurve.calendars import add_tenor, imm_date, schedule, tenor_months
from ycurve.conventions import IborSwapConvention, OISConvention
from ycurve.curve import Curve, times
from ycurve.daycount import DayCount, year_fraction
from ycurve.interpolation import Array


class Instrument(Protocol):
    """What the bootstrap needs."""

    @property
    def quote(self) -> float: ...

    @property
    def pillar_t(self) -> float: ...

    def model_quote(self, curve: Curve, discount: Curve | None = None) -> float: ...

    def with_quote(self, quote: float) -> Self: ...


def _taus(dates: Sequence[date], dc: DayCount) -> Array:
    raise NotImplementedError("Milestone M2: _taus")


@dataclass(frozen=True)
class OvernightDeposit:
    """The overnight fixing: a one-business-day deposit starting on the trade date."""

    trade: date
    conv: OISConvention
    quote: float

    @property
    def end(self) -> date:
        cal = self.conv.calendar
        return cal.add_business_days(cal.add_business_days(self.trade, 0), 1)

    @property
    def pillar_t(self) -> float:
        return float(times(self.trade, self.end)[0])

    def model_quote(self, curve: Curve, discount: Curve | None = None) -> float:
        raise NotImplementedError("Milestone M2: OvernightDeposit.model_quote")

    def with_quote(self, quote: float) -> Self:
        return replace(self, quote=quote)


@dataclass(frozen=True)
class OISwap:
    r"""Spot-starting overnight indexed swap.

    With periods :math:`[s_i, e_i]`, payment dates :math:`p_i` (period end plus the payment
    lag) and accruals :math:`\tau_i`,

    .. math::
        A = \sum_i \tau_i P^d(p_i), \qquad
        V_{float} = \sum_i \Big(\frac{P(s_i)}{P(e_i)} - 1\Big) P^d(p_i), \qquad
        K_{par} = V_{float}/A .

    The compounded overnight rate over a period is replicated by :math:`P(s)/P(e)`. With no
    payment lag the float leg telescopes to :math:`P(s_1) - P(e_n)`; with a lag it does not.
    """

    trade: date
    tenor: str
    conv: OISConvention
    quote: float
    dates: tuple[date, ...] = field(init=False, repr=False)
    pays: tuple[date, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        c = self.conv
        start = c.calendar.add_business_days(self.trade, c.spot_lag)
        freq = c.freq_months if tenor_months(self.tenor) > 12 else 12
        ds = schedule(start, self.tenor, freq, c.calendar)
        object.__setattr__(self, "dates", tuple(ds))
        object.__setattr__(
            self, "pays", tuple(c.calendar.add_business_days(d, c.pay_lag) for d in ds[1:])
        )

    @property
    def pillar_t(self) -> float:
        return float(times(self.trade, self.pays[-1])[0])

    def annuity(self, discount: Curve) -> float:
        """Fixed-leg PV per unit of rate and notional."""
        raise NotImplementedError("Milestone M2: OISwap.annuity")

    def float_pv(self, projection: Curve, discount: Curve | None = None) -> float:
        """Floating-leg PV per unit notional."""
        raise NotImplementedError("Milestone M2: OISwap.float_pv")

    def model_quote(self, curve: Curve, discount: Curve | None = None) -> float:
        raise NotImplementedError("Milestone M2: OISwap.model_quote")

    def pv(self, projection: Curve, discount: Curve | None = None, notional: float = 1.0) -> float:
        """PV of *receiving* the fixed rate ``quote`` and paying floating."""
        raise NotImplementedError("Milestone M2: OISwap.pv")

    def with_quote(self, quote: float) -> Self:
        return replace(self, quote=quote)


def sofr_convexity(t0: float, t1: float, sigma: float) -> float:
    r"""Log convexity of a 3M SOFR future in the Ho-Lee model.

    A futures price is a risk-neutral expectation of the compounded accrual over
    :math:`[T_0, T_1]`; the curve needs the forward :math:`P(T_0)/P(T_1)`. With
    :math:`r_t = f(0,t) + \sigma^2t^2/2 + \sigma W_t`,

    .. math::
        \mathbb{E}^Q\big[e^{\int_{T_0}^{T_1} r}\big] = \frac{P(T_0)}{P(T_1)}\,e^{C}, \qquad
        C = \sigma^2\Big[\frac{T_1^3 - T_0^3}{6}
            + \frac{T_0\delta^2 + \delta^3/3}{2}\Big],\quad \delta = T_1 - T_0 .

    So the futures rate is *above* the forward and must be lowered before it enters the curve.
    The textbook :math:`\tfrac12\sigma^2T_0T_1` was derived for LIBOR futures, which settle on
    a rate known at :math:`T_0`; for a rate compounded over the quarter C/delta equals
    :math:`\sigma^2(T_0^2/2 + T_0\delta + \delta^2/3)`.
    """
    raise NotImplementedError("Milestone M2: sofr_convexity")


@dataclass(frozen=True)
class SofrFuture:
    """CME three-month SOFR future (SR3), named by the month its reference quarter *starts*.

    ``quote`` is the futures rate, ``(100 - price)/100``. The March 2027 contract compounds
    SOFR from the third Wednesday of March 2027 to the third Wednesday of June 2027.
    """

    trade: date
    year: int
    month: int
    quote: float
    sigma: float

    @classmethod
    def from_price(
        cls, trade: date, year: int, month: int, price: float, sigma: float
    ) -> SofrFuture:
        """Build from the quoted IMM price."""
        return cls(trade, year, month, (100.0 - price) / 100.0, sigma)

    @property
    def start(self) -> date:
        return imm_date(self.year, self.month)

    @property
    def end(self) -> date:
        nxt = add_tenor(date(self.year, self.month, 1), "3M")
        return imm_date(nxt.year, nxt.month)

    @property
    def pillar_t(self) -> float:
        return float(times(self.trade, self.end)[0])

    def model_quote(self, curve: Curve, discount: Curve | None = None) -> float:
        raise NotImplementedError("Milestone M2: SofrFuture.model_quote")

    def with_quote(self, quote: float) -> Self:
        return replace(self, quote=quote)


@dataclass(frozen=True)
class IborDeposit:
    """The term fixing itself (6M EURIBOR): first point of the projection curve."""

    trade: date
    conv: IborSwapConvention
    quote: float

    @property
    def dates(self) -> tuple[date, date]:
        c = self.conv
        start = c.calendar.add_business_days(self.trade, c.spot_lag)
        end = c.calendar.modified_following(add_tenor(start, f"{c.float_freq_months}M"))
        return start, end

    @property
    def pillar_t(self) -> float:
        return float(times(self.trade, self.dates[1])[0])

    def model_quote(self, curve: Curve, discount: Curve | None = None) -> float:
        raise NotImplementedError("Milestone M4: IborDeposit.model_quote")

    def with_quote(self, quote: float) -> Self:
        return replace(self, quote=quote)


@dataclass(frozen=True)
class IborSwap:
    r"""Fixed against a term rate, projected on one curve and discounted on another.

    .. math::
        K_{par} = \frac{\sum_j \tau_j F_j P^d(e_j)}{\sum_i \tau_i^{fix} P^d(p_i)}, \qquad
        F_j = \frac{1}{\tau_j}\Big(\frac{P^{6M}(s_j)}{P^{6M}(e_j)} - 1\Big).

    :math:`P^{6M}` is a *pseudo*-discount curve: a device for storing forwards. Nobody can
    discount at it. Forwards are taken over the accrual period (fixing and accrual dates can
    differ by a day around holidays; that effect is ignored).
    """

    trade: date
    tenor: str
    conv: IborSwapConvention
    quote: float
    fixed_dates: tuple[date, ...] = field(init=False, repr=False)
    float_dates: tuple[date, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        c = self.conv
        start = c.calendar.add_business_days(self.trade, c.spot_lag)
        for name, freq in (
            ("fixed_dates", c.fixed_freq_months),
            ("float_dates", c.float_freq_months),
        ):
            object.__setattr__(self, name, tuple(schedule(start, self.tenor, freq, c.calendar)))

    @property
    def pillar_t(self) -> float:
        return float(times(self.trade, self.float_dates[-1])[0])

    def annuity(self, discount: Curve) -> float:
        """Fixed-leg PV per unit of rate and notional."""
        raise NotImplementedError("Milestone M4: IborSwap.annuity")

    def float_pv(self, projection: Curve, discount: Curve | None = None) -> float:
        """Floating-leg PV per unit notional."""
        raise NotImplementedError("Milestone M4: IborSwap.float_pv")

    def model_quote(self, curve: Curve, discount: Curve | None = None) -> float:
        raise NotImplementedError("Milestone M4: IborSwap.model_quote")

    def pv(self, projection: Curve, discount: Curve | None = None, notional: float = 1.0) -> float:
        """PV of *receiving* the fixed rate ``quote`` and paying floating."""
        raise NotImplementedError("Milestone M4: IborSwap.pv")

    def with_quote(self, quote: float) -> Self:
        return replace(self, quote=quote)


@dataclass(frozen=True)
class XccyBasisSwap:
    r"""EUR/USD basis swap, ESTR + s against SOFR flat, mark-to-market USD notional.

    Builds :math:`P^*`, the discount curve for EUR cash flows collateralised in *USD* cash.
    Because the USD notional is reset to the FX rate every quarter, the USD leg (SOFR flat,
    discounted at SOFR) is worth par each period and drops out. At the market quote the EUR
    leg must then be worth par too:

    .. math::
        P^*(T_0) = \sum_i \Big[\Big(\frac{P^{ESTR}(s_i)}{P^{ESTR}(e_i)} - 1\Big)
            + s\,\tau_i\Big]P^*(e_i) + P^*(T_n).

    Payment lags are ignored. ``projection`` is the ESTR curve; ``quote`` is s, in decimal,
    quoted on the EUR leg.
    """

    trade: date
    tenor: str
    conv: OISConvention
    quote: float
    projection: Curve
    dates: tuple[date, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        start = self.conv.calendar.add_business_days(self.trade, self.conv.spot_lag)
        object.__setattr__(self, "dates", tuple(schedule(start, self.tenor, 3, self.conv.calendar)))

    @property
    def pillar_t(self) -> float:
        return float(times(self.trade, self.dates[-1])[0])

    def model_quote(self, curve: Curve, discount: Curve | None = None) -> float:
        raise NotImplementedError("Milestone M4: XccyBasisSwap.model_quote")

    def with_quote(self, quote: float) -> Self:
        return replace(self, quote=quote)
