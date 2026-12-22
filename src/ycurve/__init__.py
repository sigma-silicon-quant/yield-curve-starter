"""ycurve: yield curve construction, and which curve to use for what."""

from ycurve.bootstrap import bootstrap, bootstrap_global, bootstrap_sequential
from ycurve.curve import Curve, DiscountCurve, ShiftedCurve
from ycurve.daycount import DayCount, year_fraction
from ycurve.interpolation import SCHEMES
from ycurve.market import Market, build_market, load_snapshot
from ycurve.selection import Collateral, CurveChoice, Purpose, Request, choose

__version__ = "0.1.0"

__all__ = [
    "SCHEMES",
    "Collateral",
    "Curve",
    "CurveChoice",
    "DayCount",
    "DiscountCurve",
    "Market",
    "Purpose",
    "Request",
    "ShiftedCurve",
    "bootstrap",
    "bootstrap_global",
    "bootstrap_sequential",
    "build_market",
    "choose",
    "load_snapshot",
    "year_fraction",
]
