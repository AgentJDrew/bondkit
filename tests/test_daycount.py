"""Tests for each day-count convention against hand-computed date pairs.

Each expected value below is derived directly from the convention's
definition (see docstrings in ``bondkit/daycount.py``) rather than quoted
from a third-party calculator, so the arithmetic is fully shown in-line.
"""

from __future__ import annotations

from datetime import date

import pytest

from bondkit.daycount import DayCount, year_fraction
from bondkit.exceptions import ValidationError


class TestThirty360:
    def test_half_year_simple(self) -> None:
        # Jan 1 -> Jul 1: 360*(0) + 30*(6) + (1-1) = 180 days -> 180/360 = 0.5
        assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCount.THIRTY_360) == pytest.approx(0.5)

    def test_full_year(self) -> None:
        # Jan 1 2024 -> Jan 1 2025: 360*1 + 30*0 + 0 = 360 -> 1.0
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.THIRTY_360) == pytest.approx(1.0)

    def test_day31_end_of_month_adjustment(self) -> None:
        # Jan 31 -> Feb 28: D1=31 -> clamp to 30. D2=28 stays (not 31).
        # days = 360*0 + 30*(2-1) + (28-30) = 30 - 2 = 28 -> 28/360
        result = year_fraction(date(2024, 1, 31), date(2024, 2, 28), DayCount.THIRTY_360)
        assert result == pytest.approx(28 / 360)

    def test_both_month_ends_31(self) -> None:
        # Jan 31 -> Mar 31: D1=31->30. D2=31, and D1(after adjust)==30 -> D2->30.
        # days = 360*0 + 30*(3-1) + (30-30) = 60 -> 60/360 = 1/6
        result = year_fraction(date(2024, 1, 31), date(2024, 3, 31), DayCount.THIRTY_360)
        assert result == pytest.approx(60 / 360)

    def test_single_month(self) -> None:
        # Mar 1 -> Apr 1: 30 days -> 30/360
        assert year_fraction(date(2024, 3, 1), date(2024, 4, 1), DayCount.THIRTY_360) == pytest.approx(30 / 360)

    def test_string_convention_alias(self) -> None:
        assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), "30/360") == pytest.approx(0.5)


class TestAct365Fixed:
    def test_non_leap_year_full_year(self) -> None:
        # 2023 is not a leap year: Jan 1 2023 -> Jan 1 2024 = 365 actual days -> 365/365 = 1.0
        assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), DayCount.ACT_365F) == pytest.approx(1.0)

    def test_leap_year_full_year_not_exactly_one(self) -> None:
        # 2024 IS a leap year: Jan 1 2024 -> Jan 1 2025 = 366 actual days,
        # but ACT/365F always divides by 365 (fixed denominator) -> 366/365,
        # NOT 1.0. This is precisely what distinguishes Fixed from ACT/ACT.
        result = year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT_365F)
        assert result == pytest.approx(366 / 365)
        assert result != pytest.approx(1.0)

    def test_known_day_count(self) -> None:
        # Jan 1 -> Jan 31 = 30 actual days -> 30/365
        assert year_fraction(date(2024, 1, 1), date(2024, 1, 31), DayCount.ACT_365F) == pytest.approx(30 / 365)

    def test_alias_actual_365(self) -> None:
        assert year_fraction(date(2024, 1, 1), date(2024, 1, 31), "ACTUAL/365") == pytest.approx(30 / 365)


class TestAct360:
    def test_known_day_count(self) -> None:
        # Jan 1 -> Apr 1 2024 (leap year, but ACT/360 counts actual days
        # regardless): Jan(31)+Feb(29)+Mar(31) = 91 actual days -> 91/360
        assert year_fraction(date(2024, 1, 1), date(2024, 4, 1), DayCount.ACT_360) == pytest.approx(91 / 360)

    def test_full_non_leap_year(self) -> None:
        # 2023 non-leap: 365 actual days -> 365/360
        assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), DayCount.ACT_360) == pytest.approx(365 / 360)

    def test_money_market_90_days(self) -> None:
        # A common money-market check: 90 actual days -> 90/360 = 0.25 exactly
        result = year_fraction(date(2024, 3, 1), date(2024, 5, 30), DayCount.ACT_360)
        assert (date(2024, 5, 30) - date(2024, 3, 1)).days == 90
        assert result == pytest.approx(0.25)


class TestActAct:
    def test_full_non_leap_year(self) -> None:
        # 2023 is not a leap year: entire period sits inside a 365-day year.
        # ISDA: 365 actual days / 365 days-in-year(2023) = 1.0 exactly.
        assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), DayCount.ACT_ACT) == pytest.approx(1.0)

    def test_full_leap_year(self) -> None:
        # 2024 IS a leap year: 366 actual days / 366 days-in-year(2024) = 1.0
        # exactly -- unlike ACT/365F, ACT/ACT self-corrects for leap years.
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT_ACT) == pytest.approx(1.0)

    def test_period_spanning_leap_and_non_leap_year(self) -> None:
        # Jul 1 2024 -> Jul 1 2025, spanning part of leap year 2024 (366
        # days) and part of non-leap year 2025 (365 days). ISDA splits at
        # the calendar-year boundary using a half-open [start, next-Jan-1)
        # convention for each piece, so every day is counted exactly once:
        # Segment 1: Jul 1 2024 -> Jan 1 2025 (exclusive) = 184 days, /366
        # Segment 2: Jan 1 2025 -> Jul 1 2025 = 181 days, /365
        seg1 = (date(2025, 1, 1) - date(2024, 7, 1)).days
        seg2 = (date(2025, 7, 1) - date(2025, 1, 1)).days
        assert seg1 == 184
        assert seg2 == 181
        assert seg1 + seg2 == (date(2025, 7, 1) - date(2024, 7, 1)).days
        expected = seg1 / 366 + seg2 / 365
        result = year_fraction(date(2024, 7, 1), date(2025, 7, 1), DayCount.ACT_ACT)
        assert result == pytest.approx(expected)

    def test_zero_length_period(self) -> None:
        assert year_fraction(date(2024, 5, 1), date(2024, 5, 1), DayCount.ACT_ACT) == pytest.approx(0.0)

    def test_reversed_period_is_antisymmetric(self) -> None:
        fwd = year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCount.ACT_ACT)
        rev = year_fraction(date(2024, 7, 1), date(2024, 1, 1), DayCount.ACT_ACT)
        assert rev == pytest.approx(-fwd)

    def test_multi_year_span(self) -> None:
        # Jan 1 2023 -> Jan 1 2026: three full years (2023 non-leap, 2024
        # leap, 2025 non-leap), each contributing exactly 1.0 -> total 3.0
        result = year_fraction(date(2023, 1, 1), date(2026, 1, 1), DayCount.ACT_ACT)
        assert result == pytest.approx(3.0)


class TestConventionErrors:
    def test_unknown_string_raises(self) -> None:
        with pytest.raises(ValidationError):
            year_fraction(date(2024, 1, 1), date(2024, 7, 1), "NOT_A_CONVENTION")

    def test_wrong_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            year_fraction(date(2024, 1, 1), date(2024, 7, 1), 12345)  # type: ignore[arg-type]

    def test_all_conventions_agree_on_direction(self) -> None:
        # Sanity check: for a forward period, every convention should
        # return a positive year fraction.
        start, end = date(2024, 1, 1), date(2024, 7, 1)
        for conv in DayCount:
            assert year_fraction(start, end, conv) > 0
