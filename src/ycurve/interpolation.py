r"""Interpolation schemes, all acting on :math:`y(t) = -\ln P(0,t)`.

With :math:`y(t) = \int_0^t f(u)\,du`, the zero rate is :math:`z(t) = y(t)/t` and the
instantaneous forward is :math:`f(t) = y'(t)`. Every scheme reprices the same nodes; they
differ only in what they say *between* them, which is exactly what forward-starting trades,
FRAs and hedges look at.

Beyond the last node every scheme continues with a flat instantaneous forward.

References:
    Hagan, P. and West, G. (2006), Interpolation Methods for Curve Construction, Applied
    Mathematical Finance 13(2), 89-129.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline

Array = npt.NDArray[np.float64]


class Interpolator(ABC):
    """Interpolates :math:`y(t)` through nodes ``(t_i, y_i)``, with ``(0, 0)`` prepended."""

    #: True if moving node i leaves y(t) unchanged for t <= t_{i-1}.
    is_local: bool = True

    def __init__(self, t: Array, y: Array) -> None:
        t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
        if t.ndim != 1 or t.shape != y.shape or t.size == 0:
            raise ValueError("t and y must be non-empty 1-d arrays of equal length")
        if t[0] <= 0.0 or np.any(np.diff(t) <= 0.0):
            raise ValueError("node times must be positive and strictly increasing")
        self.t: Array = np.concatenate([[0.0], t])
        self.y: Array = np.concatenate([[0.0], y])
        self._fit()
        self._f_end = float(self._f(self.t[-1:])[0])  # flat forward beyond the last node

    def __call__(self, t: Array) -> Array:
        """y(t) for ``t >= 0``."""
        t = np.asarray(t, dtype=float)
        tn = self.t[-1]
        inside = self._y(np.minimum(t, tn))
        return np.asarray(inside + self._f_end * np.maximum(t - tn, 0.0))

    def forward(self, t: Array) -> Array:
        """Instantaneous forward f(t) = y'(t); right-continuous where the scheme jumps."""
        t = np.asarray(t, dtype=float)
        return np.asarray(
            np.where(t >= self.t[-1], self._f_end, self._f(np.minimum(t, self.t[-1])))
        )

    def _segment(self, t: Array) -> npt.NDArray[np.intp]:
        """Index i of the segment [t_i, t_{i+1}) holding each t."""
        return np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, self.t.size - 2)

    def _fit(self) -> None:  # noqa: B027 - optional hook
        """Precompute coefficients."""

    @abstractmethod
    def _y(self, t: Array) -> Array: ...

    @abstractmethod
    def _f(self, t: Array) -> Array: ...


class LogLinearDiscount(Interpolator):
    r"""Linear in :math:`\ln P`: piecewise-flat forwards :math:`f = \Delta y/\Delta t`."""

    def _y(self, t: Array) -> Array:
        raise NotImplementedError("Milestone M1: LogLinearDiscount._y")

    def _f(self, t: Array) -> Array:
        raise NotImplementedError("Milestone M1: LogLinearDiscount._f")


class LinearZero(Interpolator):
    r"""Linear in the zero rate: :math:`y = t\,z(t)`, so :math:`f = z + t\,z'`.

    Continuous zeros, but the forward jumps at every node (a saw-tooth), by an amount that
    grows with t. The zero rate is flat before the first node.
    """

    def _fit(self) -> None:
        raise NotImplementedError("Milestone M3: LinearZero._fit")

    def _y(self, t: Array) -> Array:
        raise NotImplementedError("Milestone M3: LinearZero._y")

    def _f(self, t: Array) -> Array:
        raise NotImplementedError("Milestone M3: LinearZero._f")


class CubicLogDiscount(Interpolator):
    """Natural cubic spline on y(t): smooth forwards, but not local, and it can oscillate."""

    is_local = False

    def _fit(self) -> None:
        raise NotImplementedError("Milestone M3: CubicLogDiscount._fit")

    def _y(self, t: Array) -> Array:
        raise NotImplementedError("Milestone M3: CubicLogDiscount._y")

    def _f(self, t: Array) -> Array:
        raise NotImplementedError("Milestone M3: CubicLogDiscount._f")


class MonotoneConvex(Interpolator):
    r"""Hagan-West monotone convex interpolation.

    Start from the discrete forwards :math:`f^d_i = \Delta y_i/\Delta t_i`, estimate
    instantaneous forwards at the nodes by weighting neighbours, then on each segment write
    :math:`f(t) = f^d_i + g(x)`, :math:`x = (t - t_{i-1})/\Delta t_i`, where g matches the node
    values and satisfies :math:`\int_0^1 g = 0` so the node discount factors are repriced. The
    form of g depends on the signs and sizes of :math:`g_0, g_1` (four regions), chosen so f is
    monotone where the inputs are. Node forwards are capped so f stays non-negative whenever
    all the discrete forwards are; with negative discrete forwards the cap is switched off.
    """

    is_local = False

    def _fit(self) -> None:
        raise NotImplementedError("Milestone M3: MonotoneConvex._fit")

    def _g(self, t: Array) -> tuple[Array, Array, npt.NDArray[np.intp], Array]:
        """g(x), its integral G(x) from 0 to x, the segment index and x."""
        raise NotImplementedError("Milestone M3: MonotoneConvex._g")

    def _y(self, t: Array) -> Array:
        raise NotImplementedError("Milestone M3: MonotoneConvex._y")

    def _f(self, t: Array) -> Array:
        raise NotImplementedError("Milestone M3: MonotoneConvex._f")


SCHEMES: dict[str, type[Interpolator]] = {
    "log_linear": LogLinearDiscount,
    "linear_zero": LinearZero,
    "cubic": CubicLogDiscount,
    "monotone_convex": MonotoneConvex,
}
