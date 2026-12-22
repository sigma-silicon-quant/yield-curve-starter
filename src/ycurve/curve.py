r"""The discount curve object.

Everything is derived from discount factors :math:`P(0,t)`; zero, forward and par rates are
only different ways of quoting them. Curve time is ACT/365F from the reference date. It is an
internal axis: accruals in cash flows always use the instrument's own day count.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from typing import Protocol

import numpy as np
import numpy.typing as npt

from ycurve.daycount import DayCount, year_fraction
from ycurve.interpolation import Array, Interpolator, LogLinearDiscount


class Curve(Protocol):
    """Anything that can discount."""

    @property
    def ref(self) -> date: ...

    def df_t(self, t: npt.ArrayLike) -> Array: ...

    def df(self, d: date | Sequence[date]) -> Array: ...


def times(ref: date, d: date | Sequence[date]) -> Array:
    """Curve times (ACT/365F) of one date or many."""
    raise NotImplementedError("Milestone M1: times")


class _CurveBase:
    """Rate conversions shared by every curve."""

    ref: date

    def df_t(self, t: npt.ArrayLike) -> Array:
        raise NotImplementedError

    def df(self, d: date | Sequence[date]) -> Array:
        """Discount factors P(0, d), always as an array."""
        t = times(self.ref, d)
        if np.any(t < 0):
            raise ValueError("date before the curve's reference date")
        return self.df_t(t)

    def zero(self, t: npt.ArrayLike, comp: int = 0) -> Array:
        r"""Zero rate for time t > 0.

        ``comp = 0`` is continuous, :math:`z = -\ln P/t`; ``comp = m`` compounds m times a
        year, :math:`z_m = m(P^{-1/(mt)} - 1)`.
        """
        raise NotImplementedError("Milestone M1: _CurveBase.zero")

    def forward_rate(self, start: date, end: date, dc: DayCount) -> float:
        r"""Simple forward :math:`F = (P(s)/P(e) - 1)/\tau(s,e)`."""
        raise NotImplementedError("Milestone M1: _CurveBase.forward_rate")


class DiscountCurve(_CurveBase):
    """Discount curve through nodes, with a chosen interpolation scheme."""

    def __init__(
        self,
        ref: date,
        t: npt.ArrayLike,
        y: npt.ArrayLike,
        scheme: type[Interpolator] = LogLinearDiscount,
    ) -> None:
        self.ref = ref
        self.interp = scheme(np.asarray(t, dtype=float), np.asarray(y, dtype=float))

    @classmethod
    def flat(cls, ref: date, rate: float) -> DiscountCurve:
        """Flat continuously compounded curve."""
        return cls(ref, [1.0], [rate])

    def df_t(self, t: npt.ArrayLike) -> Array:
        """P(0, t) for curve times t >= 0."""
        raise NotImplementedError("Milestone M1: DiscountCurve.df_t")

    def inst_forward(self, t: npt.ArrayLike) -> Array:
        """Instantaneous forward rate f(0, t)."""
        return self.interp.forward(np.asarray(t, dtype=float))


class ShiftedCurve(_CurveBase):
    r"""A base curve with a continuously compounded zero-rate shift :math:`s(t)`.

    :math:`P^s(t) = P(t)\,e^{-s(t)t}`. Used for spread curves (funding, corporate) and for risk
    bumps and rate shocks.
    """

    def __init__(self, base: Curve, shift: Callable[[Array], Array]) -> None:
        self.ref = base.ref
        self.base = base
        self.shift = shift

    @classmethod
    def from_spreads(cls, base: Curve, t: npt.ArrayLike, s: npt.ArrayLike) -> ShiftedCurve:
        """Spread interpolated linearly in t, flat outside the pillars."""
        raise NotImplementedError("Milestone M1: ShiftedCurve.from_spreads")

    def df_t(self, t: npt.ArrayLike) -> Array:
        raise NotImplementedError("Milestone M1: ShiftedCurve.df_t")
