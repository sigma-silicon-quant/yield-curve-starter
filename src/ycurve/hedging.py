r"""Hedge one swap with others, and test the hedge on days it has not seen.

Everything works on a history of par curves, one row per day. A swap here is a semi-annual,
single-curve swap whose par rates are the par yields: that is the usual stand-in when a long
history of swap rates is not free. Signs are for the side that **receives fixed**, per 1 of
notional.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm

from ycurve.history import yield_changes
from ycurve.interpolation import Array
from ycurve.pca import CurvePCA, fit_pca

BP = 1e-4
#: Methods understood by :func:`walk_forward`.
METHODS = ("none", "dv01", "key_rate", "pca2", "pca3", "regression")


def par_on_grid(levels: pd.DataFrame, maturity: float) -> Array:
    """Par rates (decimal) at 0.5, 1.0, ... ``maturity``, linear between tenors. Days in rows."""
    grid = np.arange(1, round(2 * maturity) + 1) / 2.0
    ten = np.asarray(levels.columns, dtype=float)
    return np.array([np.interp(grid, ten, row) for row in levels.to_numpy()]) / 100.0


def discount_from_par(par: Array) -> Array:
    r"""Bootstrap semi-annual par rates into discount factors, all days at once.

    .. math:: P_n = \frac{1 - \tfrac{y_n}{2}\sum_{i<n} P_i}{1 + \tfrac{y_n}{2}}
    """
    raise NotImplementedError("Milestone M8: discount_from_par")


def swap_pv(fixed: npt.ArrayLike, maturity: float, par: Array) -> Array:
    r"""Receive-fixed PV per 1 notional: :math:`\tfrac{K}{2}\sum P_i - (1 - P_n)`."""
    raise NotImplementedError("Milestone M8: swap_pv")


def key_rate_hats(keys: Sequence[float], grid: Array) -> Array:
    """Triangles centred on each key tenor, flat beyond the ends. Shape (keys, grid); sums to 1."""
    raise NotImplementedError("Milestone M8: key_rate_hats")


def key_rate_dv01(maturity: float, par: Array, keys: Sequence[float]) -> Array:
    """PV change of today's par swap for +1bp in each key par rate. Shape (days, keys).

    Bump the par curve by a triangle, bootstrap again, reprice (central difference). The sum over
    keys is the parallel DV01.
    """
    raise NotImplementedError("Milestone M8: key_rate_dv01")


def solve_hedge(target: Array, hedges: Array) -> Array:
    """Notionals ``n`` with ``target + n @ hedges = 0``.

    ``target`` has one exposure per risk factor; ``hedges`` has instruments in rows and factors
    in columns. As many instruments as factors, so the answer is exact and unique.
    """
    raise NotImplementedError("Milestone M8: solve_hedge")


def pca_exposure(key_rates: Array, pca: CurvePCA, k: int) -> Array:
    """PV change for +1 unit (bp) of each of the first ``k`` factors, from key-rate DV01s."""
    raise NotImplementedError("Milestone M8: pca_exposure")


@dataclass(frozen=True)
class HedgeResult:
    """Daily P&L (hedged, per 1 notional) and hedge notionals for each method, by date."""

    pnl: pd.DataFrame
    weights: dict[str, pd.DataFrame]

    def summary(self, dv01: float) -> pd.DataFrame:
        """Residual volatility per day, variance removed, worst loss. ``dv01`` converts to bp."""
        sd = self.pnl.std()
        return pd.DataFrame(
            {
                "sd": sd,
                "sd_bp": sd / abs(dv01),
                "variance_removed": 1.0 - (sd / sd["none"]) ** 2,
                "worst": self.pnl.min(),
            }
        )


def walk_forward(
    levels: pd.DataFrame,
    target: float = 7.0,
    hedges: Sequence[float] = (2.0, 5.0, 10.0),
    window: int = 504,
    refit: int = 21,
    in_sample: bool = False,
) -> HedgeResult:
    """Hedge a fresh par swap every day and record what is left the next day.

    On day ``t`` the target and the hedges are struck at par and sized with day-``t`` DV01s. PCA
    loadings and regression betas come from the ``window`` changes that ended on or before ``t``
    and are refitted every ``refit`` days. The P&L is a full revaluation on the day ``t+1`` curve,
    without carry. ``in_sample=True`` fits once on the whole history instead, to show how much of
    a hedge's quality is hindsight.

    Methods: ``none``; ``dv01`` (one swap, the longest hedge, parallel DV01 matched);
    ``key_rate`` (all hedges, key rates at the hedge tenors); ``pca2`` (the two longest hedges,
    neutral to two factors); ``pca3`` (three hedges, three factors); ``regression`` (all hedges,
    OLS on past P&L).
    """
    raise NotImplementedError("Milestone M8: walk_forward")
