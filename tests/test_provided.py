"""Tests of the code you were given. They pass from day one."""

from datetime import date
from typing import Any

from ycurve.calendars import EUR, USD, add_tenor, imm_date
from ycurve.selection import CURVES


def test_snapshot_loads(raw: dict[str, Any]) -> None:
    assert raw["as_of"] == date(2026, 12, 18)
    assert dict(raw["treasury_par"])[10] == 4.98


def test_calendars_know_their_holidays() -> None:
    assert not USD.is_business_day(date(2027, 11, 25))
    assert EUR.is_business_day(date(2027, 11, 25))


def test_date_helpers() -> None:
    assert add_tenor(date(2027, 1, 31), "1M") == date(2027, 2, 28)
    assert imm_date(2027, 3) == date(2027, 3, 17)


def test_curve_names_are_described() -> None:
    assert all(CURVES.values())
