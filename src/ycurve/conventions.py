"""Market conventions for the swaps used in this project.

Each constant records what the standard quoted instrument looks like. Sources, checked in
December 2026, are listed in ``docs/sources.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

from ycurve.calendars import EUR, USD, WEEKENDS, Calendar
from ycurve.daycount import DayCount


@dataclass(frozen=True)
class OISConvention:
    """Overnight indexed swap: fixed against the daily-compounded overnight rate.

    Attributes:
        index: overnight benchmark on the floating leg.
        day_count: accrual basis of both legs.
        spot_lag: business days from trade date to start date.
        pay_lag: business days from period end to payment. It exists because the last
            overnight fixing is only published after the period has ended.
        freq_months: payment frequency of both legs for swaps longer than one year; swaps up
            to one year make a single payment at maturity.
    """

    index: str
    calendar: Calendar
    day_count: DayCount
    spot_lag: int
    pay_lag: int
    freq_months: int = 12


@dataclass(frozen=True)
class IborSwapConvention:
    """Fixed against a term rate (here 6M EURIBOR)."""

    index: str
    calendar: Calendar
    spot_lag: int
    fixed_day_count: DayCount
    fixed_freq_months: int
    float_day_count: DayCount
    float_freq_months: int


USD_SOFR_OIS = OISConvention("SOFR", USD, DayCount.ACT_360, spot_lag=2, pay_lag=2)
EUR_ESTR_OIS = OISConvention("ESTR", EUR, DayCount.ACT_360, spot_lag=2, pay_lag=1)
INR_MIBOR_OIS = OISConvention(
    "MIBOR", WEEKENDS, DayCount.ACT_365F, spot_lag=1, pay_lag=0, freq_months=6
)
EUR_EURIBOR6M_SWAP = IborSwapConvention(
    "EURIBOR6M",
    EUR,
    spot_lag=2,
    fixed_day_count=DayCount.THIRTY_360,
    fixed_freq_months=12,
    float_day_count=DayCount.ACT_360,
    float_freq_months=6,
)
