r"""Curve risk: which quotes, or which zero buckets, a position is exposed to.

Two views of the same risk:

- **Par-quote DV01**: bump each input quote by 1bp, rebuild the curve, reprice. This is the
  hedger's view: the answer is a list of swaps to trade.
- **Zero-bucket DV01**: bump the zero curve around fixed tenors, no rebuild. This is the risk
  manager's view, and what FRTB asks for (tenors in ``FRTB_GIRR_TENORS``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date

import numpy as np
import numpy.typing as npt

from ycurve.bootstrap import bootstrap, bootstrap_global, node_jacobian
from ycurve.curve import Curve, DiscountCurve, ShiftedCurve
from ycurve.instruments import Instrument
from ycurve.interpolation import Array, Interpolator, LogLinearDiscount

BP = 1e-4
#: Basel MAR21.8 delta GIRR tenors, in years.
FRTB_GIRR_TENORS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0)
#: BCBS d578 shock sizes (parallel, short, long) in bp, applicable from 1 January 2026.
IRRBB_SHOCKS = {"USD": (200.0, 300.0, 225.0), "EUR": (225.0, 350.0, 200.0)}

PV = Callable[[Curve], float]


def par_dv01(
    ref: date,
    instruments: Sequence[Instrument],
    pv: PV,
    scheme: type[Interpolator] = LogLinearDiscount,
    bump: float = BP,
) -> Array:
    """PV change per +1bp in each input quote, by bump and rebuild (central).

    ``bump`` is the size actually applied; the result is rescaled to 1bp. With monotone convex
    the answer can depend on it, because the scheme switches formula as node forwards move.

    ``instruments`` must be in pillar order.
    """
    raise NotImplementedError("Milestone M6: par_dv01")


def par_dv01_jacobian(curve: DiscountCurve, instruments: Sequence[Instrument], pv: PV) -> Array:
    r"""Same numbers without rebuilding, by the implicit function theorem.

    The bootstrap solves :math:`q(y) = q^{mkt}`, so :math:`dy/dq = J^{-1}` and
    :math:`dV/dq = J^{-\top}\,dV/dy`. One curve build instead of 2n. ``instruments`` must be in
    pillar order.
    """
    raise NotImplementedError("Milestone M6: par_dv01_jacobian")


def zero_dv01(
    curve: Curve, pv: PV, tenors: npt.ArrayLike = FRTB_GIRR_TENORS, bump: float = BP
) -> Array:
    """PV change for +1bp in each zero bucket, with triangular bumps that sum to parallel."""
    raise NotImplementedError("Milestone M6: zero_dv01")


def parallel_dv01(curve: Curve, pv: PV) -> float:
    """PV change for +1bp on every zero rate."""
    raise NotImplementedError("Milestone M6: parallel_dv01")


def irrbb_shift(scenario: str, currency: str = "USD") -> Callable[[Array], Array]:
    r"""Zero-rate shift for the six Basel IRRBB scenarios.

    With sizes P, S, L: short shock :math:`S e^{-t/4}`, long shock :math:`L(1-e^{-t/4})`,
    steepener :math:`-0.65\,S e^{-t/4} + 0.9\,L(1-e^{-t/4})`, flattener
    :math:`0.8\,S e^{-t/4} - 0.6\,L(1-e^{-t/4})`.
    """
    raise NotImplementedError("Milestone M6: irrbb_shift")
