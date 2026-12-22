r"""Day-count conventions.

A rate means nothing without its day count: the interest on notional :math:`N` at simple rate
:math:`R` is :math:`N R \tau`, and :math:`\tau` depends on the convention. The same 10-year
swap quoted 3.00% on ACT/360 is worth about 3.04% on 30/360, because ACT/360 pays 365/360 of
the quoted rate in a normal year.

References:
    ISDA 2006 Definitions, section 4.16.
"""

from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(Enum):
    """Supported day counts."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"


def year_fraction(start: date, end: date, dc: DayCount) -> float:
    r"""Accrual fraction :math:`\tau(start, end)`.

    - ACT/360, ACT/365F: actual days over a fixed denominator.
    - 30/360 (bond basis): :math:`[360\Delta y + 30\Delta m + (d_2 - d_1)]/360` with
      :math:`d_1 = 31 \to 30`, and :math:`d_2 = 31 \to 30` only if :math:`d_1 \ge 30`.
    - 30E/360: both 31sts become 30, unconditionally.
    - ACT/ACT ISDA: days in leap years over 366 plus days in other years over 365.

    Raises:
        ValueError: if ``end`` is before ``start``.
    """
    raise NotImplementedError("Milestone M1: year_fraction")
