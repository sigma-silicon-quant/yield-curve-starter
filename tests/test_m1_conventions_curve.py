from datetime import date

import numpy as np
import pytest

from ycurve.calendars import EUR, USD, WEEKENDS, add_tenor, easter_sunday, imm_date, schedule
from ycurve.curve import DiscountCurve, ShiftedCurve, times
from ycurve.daycount import DayCount, year_fraction

pytestmark = pytest.mark.m1
REF = date(2026, 12, 18)


@pytest.mark.parametrize(
    ("start", "end", "dc", "expected"),
    [
        (date(2027, 1, 1), date(2028, 1, 1), DayCount.ACT_360, 365 / 360),
        (date(2028, 1, 1), date(2029, 1, 1), DayCount.ACT_365F, 366 / 365),
        (date(2027, 1, 31), date(2027, 7, 31), DayCount.THIRTY_360, 0.5),
        (date(2027, 1, 15), date(2027, 3, 31), DayCount.THIRTY_360, 76 / 360),
        (date(2027, 1, 15), date(2027, 3, 31), DayCount.THIRTY_E_360, 75 / 360),
        (date(2027, 7, 1), date(2028, 7, 1), DayCount.ACT_ACT_ISDA, 184 / 365 + 182 / 366),
        (REF, REF, DayCount.ACT_360, 0.0),
    ],
)
def test_year_fraction(start: date, end: date, dc: DayCount, expected: float) -> None:
    assert year_fraction(start, end, dc) == pytest.approx(expected, abs=1e-15)


def test_year_fraction_rejects_reversed_dates() -> None:
    with pytest.raises(ValueError, match="before"):
        year_fraction(date(2027, 1, 2), date(2027, 1, 1), DayCount.ACT_360)


def test_easter() -> None:
    assert easter_sunday(2027) == date(2027, 3, 28)
    assert easter_sunday(2030) == date(2030, 4, 21)


@pytest.mark.parametrize(
    ("d", "usd", "eur"),
    [
        (date(2027, 1, 1), False, False),
        (date(2027, 3, 26), False, False),  # Good Friday
        (date(2027, 3, 29), True, False),  # Easter Monday: TARGET only
        (date(2027, 6, 18), False, True),  # Juneteenth on a Saturday, observed Friday
        (date(2027, 7, 5), False, True),  # 4 July on a Sunday
        (date(2027, 11, 25), False, True),  # Thanksgiving
        (date(2028, 5, 1), True, False),
        (date(2027, 12, 24), False, True),  # Christmas on a Saturday, observed Friday
        (date(2027, 12, 25), False, False),
    ],
)
def test_holidays(d: date, usd: bool, eur: bool) -> None:
    assert USD.is_business_day(d) is usd
    assert EUR.is_business_day(d) is eur


def test_modified_following_stays_in_month() -> None:
    assert WEEKENDS.modified_following(date(2027, 1, 31)) == date(2027, 1, 29)  # Sunday
    assert WEEKENDS.modified_following(date(2027, 1, 16)) == date(2027, 1, 18)


def test_spot_date_skips_holidays() -> None:
    # Wed 24 Dec 2025 + 2 business days: Christmas and the weekend are skipped
    assert USD.add_business_days(date(2025, 12, 24), 2) == date(2025, 12, 29)


def test_add_tenor_caps_at_month_end() -> None:
    assert add_tenor(date(2027, 1, 31), "1M") == date(2027, 2, 28)
    assert add_tenor(date(2027, 1, 31), "13M") == date(2028, 2, 29)
    with pytest.raises(ValueError, match="parse"):
        add_tenor(REF, "ten years")


def test_schedule_rolls_from_unadjusted_anchor() -> None:
    ds = schedule(date(2026, 12, 22), "10Y", 12, USD)
    assert len(ds) == 11
    # 22 Dec 2029 is a Saturday so that date moves to the 24th, but the next is back on the 22nd...
    assert ds[3] == date(2029, 12, 24)
    # ...unless it is a weekend again: 22 Dec 2030 is a Sunday
    assert ds[4] == date(2030, 12, 23)
    assert ds[5] == date(2031, 12, 22)


def test_schedule_rejects_broken_tenor() -> None:
    with pytest.raises(ValueError, match="whole number"):
        schedule(REF, "18M", 12, USD)


def test_imm_date() -> None:
    assert imm_date(2027, 3) == date(2027, 3, 17)
    assert imm_date(2027, 9) == date(2027, 9, 15)


def test_flat_curve_rates() -> None:
    c = DiscountCurve.flat(REF, 0.04)
    t = np.array([0.25, 1.0, 7.3, 40.0])
    np.testing.assert_allclose(c.df_t(t), np.exp(-0.04 * t), rtol=1e-14)
    np.testing.assert_allclose(c.zero(t), 0.04, atol=1e-14)
    np.testing.assert_allclose(c.zero(t, comp=2), 2 * np.expm1(0.02), atol=1e-14)
    np.testing.assert_allclose(c.inst_forward(t), 0.04, atol=1e-14)


def test_forward_rate_is_no_arbitrage() -> None:
    c = DiscountCurve(REF, [1.0, 2.0, 5.0], [0.04, 0.085, 0.21])
    s, e = date(2028, 1, 3), date(2028, 7, 3)
    tau = year_fraction(s, e, DayCount.ACT_360)
    lhs = c.df(s)[0] / (1 + c.forward_rate(s, e, DayCount.ACT_360) * tau)
    assert lhs == pytest.approx(c.df(e)[0], rel=1e-14)


def test_curve_rejects_bad_input() -> None:
    c = DiscountCurve.flat(REF, 0.04)
    with pytest.raises(ValueError, match="before"):
        c.df(date(2026, 1, 1))
    with pytest.raises(ValueError, match="t > 0"):
        c.zero(0.0)
    with pytest.raises(ValueError, match="increasing"):
        DiscountCurve(REF, [1.0, 1.0], [0.1, 0.1])


def test_shifted_curve_adds_spread_to_zeros() -> None:
    base = DiscountCurve(REF, [1.0, 10.0], [0.04, 0.5])
    s = ShiftedCurve.from_spreads(base, [1, 10], [0.001, 0.010])
    t = np.array([0.5, 1.0, 5.5, 10.0, 20.0])
    expected = np.array([0.001, 0.001, 0.0055, 0.010, 0.010])
    np.testing.assert_allclose(s.zero(t) - base.zero(t), expected, atol=1e-14)
    assert times(REF, REF)[0] == 0.0
