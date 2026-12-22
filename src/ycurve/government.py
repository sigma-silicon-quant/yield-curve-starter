r"""Government curves: par-yield bootstrap, bonds, spreads and Nelson-Siegel-Svensson.

Times here are year fractions on a regular semi-annual grid measured from settlement, as in the
Treasury's own par-curve definition; the swap code uses exact dates.

References:
    Nelson, C. and Siegel, A. (1987), Parsimonious Modeling of Yield Curves, J. Business 60(4).
    Svensson, L. (1994), Estimating and Interpreting Forward Interest Rates, NBER WP 4871.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, least_squares

from ycurve.curve import Curve
from ycurve.interpolation import Array


@dataclass(frozen=True)
class TreasuryPar:
    r"""A constant-maturity Treasury par yield (bond-equivalent, semi-annual).

    Up to six months it is a bill: :math:`P(T) = 1/(1 + yT)`. Beyond that it is the coupon of
    a bond priced at par: :math:`1 = \tfrac{y}{2}\sum_k P(t_k) + P(T)`, so
    :math:`y = 2(1 - P(T))/\sum_k P(t_k)`. It is **not** a zero rate.
    """

    maturity: float
    quote: float

    @property
    def pillar_t(self) -> float:
        return self.maturity

    def model_quote(self, curve: Curve, discount: Curve | None = None) -> float:
        raise NotImplementedError("Milestone M5: TreasuryPar.model_quote")

    def with_quote(self, quote: float) -> Self:
        return replace(self, quote=quote)


@dataclass(frozen=True)
class Bond:
    """Fixed-coupon semi-annual bond with ``maturity`` years to run; price per 100 face."""

    maturity: float
    coupon: float

    def cashflows(self) -> tuple[Array, Array]:
        """Times and amounts per 100 face, counting back from maturity in half-years."""
        raise NotImplementedError("Milestone M5: Bond.cashflows")

    @property
    def accrued(self) -> float:
        """Accrued interest per 100 face."""
        raise NotImplementedError("Milestone M5: Bond.accrued")

    def dirty_price(self, curve: Curve, z_spread: float = 0.0) -> float:
        """PV of the cash flows on ``curve`` plus a continuously compounded spread."""
        raise NotImplementedError("Milestone M5: Bond.dirty_price")

    def price_from_yield(self, y: float) -> float:
        """Dirty price at a semi-annually compounded yield."""
        raise NotImplementedError("Milestone M5: Bond.price_from_yield")

    def yield_from_price(self, dirty: float) -> float:
        """Semi-annual yield to maturity."""
        raise NotImplementedError("Milestone M5: Bond.yield_from_price")

    def z_spread(self, dirty: float, curve: Curve) -> float:
        """Parallel zero-rate spread over ``curve`` that reprices the bond."""
        raise NotImplementedError("Milestone M5: Bond.z_spread")

    def dv01(self, y: float) -> float:
        """Price change per 100 face for a 1bp fall in yield."""
        raise NotImplementedError("Milestone M5: Bond.dv01")


def _loadings(t: Array, l1: float, l2: float) -> Array:
    raise NotImplementedError("Milestone M5: _loadings")


@dataclass(frozen=True)
class NSSCurve:
    r"""Nelson-Siegel-Svensson zero curve (continuously compounded).

    .. math::
        z(t) = \beta_0 + \beta_1 \frac{1-e^{-t/\lambda_1}}{t/\lambda_1}
        + \beta_2\Big(\frac{1-e^{-t/\lambda_1}}{t/\lambda_1} - e^{-t/\lambda_1}\Big)
        + \beta_3\Big(\frac{1-e^{-t/\lambda_2}}{t/\lambda_2} - e^{-t/\lambda_2}\Big)

    :math:`\beta_0` is the long rate, :math:`\beta_0 + \beta_1` the instantaneous short rate.
    """

    beta: tuple[float, float, float, float]
    lam: tuple[float, float]

    def zero(self, t: npt.ArrayLike) -> Array:
        """Zero rate at t > 0."""
        raise NotImplementedError("Milestone M5: NSSCurve.zero")

    def df_t(self, t: npt.ArrayLike) -> Array:
        """Discount factors (so bonds can be priced on this curve)."""
        raise NotImplementedError("Milestone M5: NSSCurve.df_t")


def fit_nss(bonds: Sequence[Bond], dirty: npt.ArrayLike) -> NSSCurve:
    r"""Fit NSS to bond prices, minimising *yield-equivalent* errors.

    Price errors are divided by each bond's DV01, which turns them into approximate yield
    errors in bp; otherwise the long bonds, with ten times the DV01, dictate the whole fit.
    The problem is badly conditioned in :math:`(\lambda_1, \lambda_2)`, so the solver is
    started from a grid of decay pairs and the best optimum is kept. The bounds matter: with
    decays beyond about 12y the loadings are nearly collinear over a 30y sample, and the fit
    returns huge offsetting betas and a meaningless long rate.
    """
    raise NotImplementedError("Milestone M5: fit_nss")
