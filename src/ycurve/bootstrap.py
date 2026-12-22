r"""Curve bootstrapping: find the node values that reprice every input quote.

Unknowns are :math:`y_i = -\ln P(t_i)`, one per instrument, at the instrument's pillar (the
last date it depends on). Two solvers:

- **Sequential**: solve one node at a time, shortest first. Valid when the interpolation is
  local, because adding node i does not disturb what was already repriced.
- **Global**: Newton on all nodes at once. Needed for splines and monotone convex, where a new
  node changes the curve to its left. For local schemes it gives the same answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
from scipy.optimize import brentq

from ycurve.curve import Curve, DiscountCurve
from ycurve.instruments import Instrument
from ycurve.interpolation import Array, Interpolator, LogLinearDiscount


class BootstrapError(RuntimeError):
    """The quotes could not be repriced."""


def _sorted(instruments: Sequence[Instrument]) -> list[Instrument]:
    ins = sorted(instruments, key=lambda i: i.pillar_t)
    if not ins:
        raise ValueError("no instruments")
    for a, b in zip(ins[:-1], ins[1:], strict=True):
        if b.pillar_t - a.pillar_t < 0.5 / 365.0:
            raise ValueError(f"two instruments share the pillar t = {a.pillar_t:.4f}: {a}, {b}")
    return ins


def residuals(
    curve: Curve, instruments: Sequence[Instrument], discount: Curve | None = None
) -> Array:
    """Model quote minus market quote for each instrument, in decimal."""
    raise NotImplementedError("Milestone M2: residuals")


def bootstrap_sequential(
    ref: date,
    instruments: Sequence[Instrument],
    scheme: type[Interpolator] = LogLinearDiscount,
    discount: Curve | None = None,
) -> DiscountCurve:
    """Solve node by node with a bracketing root finder (local schemes only)."""
    raise NotImplementedError("Milestone M2: bootstrap_sequential")


def node_jacobian(
    curve: DiscountCurve, instruments: Sequence[Instrument], discount: Curve | None = None
) -> Array:
    r""":math:`J_{ij} = \partial q_i/\partial y_j` by central differences on the nodes."""
    raise NotImplementedError("Milestone M2: node_jacobian")


def bootstrap_global(
    ref: date,
    instruments: Sequence[Instrument],
    scheme: type[Interpolator] = LogLinearDiscount,
    discount: Curve | None = None,
    tol: float = 1e-13,
    max_iter: int = 30,
    start: tuple[Array, Array] | None = None,
) -> DiscountCurve:
    """Newton on all nodes, starting from the quotes themselves as zero rates.

    The Jacobian is the expensive part, so it is reused while the residual keeps falling fast.
    ``start`` is an optional warm start ``(y, jacobian)`` from a nearby curve: rebuilding after a
    1bp bump then costs a few cheap iterations.
    """
    raise NotImplementedError("Milestone M2: bootstrap_global")


def bootstrap(
    ref: date,
    instruments: Sequence[Instrument],
    scheme: type[Interpolator] = LogLinearDiscount,
    discount: Curve | None = None,
) -> DiscountCurve:
    """Build a curve with whichever solver the interpolation scheme allows."""
    solver = bootstrap_sequential if scheme.is_local else bootstrap_global
    return solver(ref, instruments, scheme, discount)
