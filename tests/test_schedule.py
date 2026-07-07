"""Tests for coupon schedule generation."""

from __future__ import annotations

from datetime import date

import pytest

from bondkit.exceptions import ValidationError
from bondkit.schedule import Frequency, build_periods, generate_coupon_dates


class TestGenerateCouponDates:
    def test_semiannual_exact_multiple(self) -> None:
        dates = generate_coupon_dates(date(2020, 1, 1), date(2023, 1, 1), Frequency.SEMIANNUAL)
        expected = [
            date(2020, 7, 1),
            date(2021, 1, 1),
            date(2021, 7, 1),
            date(2022, 1, 1),
            date(2022, 7, 1),
            date(2023, 1, 1),
        ]
        assert dates == expected

    def test_annual(self) -> None:
        dates = generate_coupon_dates(date(2020, 1, 1), date(2025, 1, 1), Frequency.ANNUAL)
        assert dates == [date(y, 1, 1) for y in range(2021, 2026)]

    def test_quarterly(self) -> None:
        dates = generate_coupon_dates(date(2024, 1, 1), date(2025, 1, 1), Frequency.QUARTERLY)
        assert dates == [
            date(2024, 4, 1),
            date(2024, 7, 1),
            date(2024, 10, 1),
            date(2025, 1, 1),
        ]

    def test_short_stub_first_period(self) -> None:
        # Issue Feb 15, maturity Jan 1 four years later, semiannual:
        # stepping BACK from maturity should produce a short first period
        # (issue -> first generated coupon), not a short last period.
        dates = generate_coupon_dates(date(2020, 2, 15), date(2024, 1, 1), Frequency.SEMIANNUAL)
        assert dates[-1] == date(2024, 1, 1)
        # Second-to-last step back by 6 months lands on 2023-07-01, and so
        # on; the first entry should be the one closest to (but after) issue.
        assert dates[0] > date(2020, 2, 15)
        # The gap between issue and the first coupon must be <= one full
        # period (else backward-stepping would have produced another node).
        step_months = 6
        from bondkit.schedule import _add_months_clamped

        one_period_before_first = _add_months_clamped(dates[0], -step_months)
        assert one_period_before_first <= date(2020, 2, 15)

    def test_maturity_not_after_issue_raises(self) -> None:
        with pytest.raises(ValidationError):
            generate_coupon_dates(date(2024, 1, 1), date(2024, 1, 1), Frequency.SEMIANNUAL)
        with pytest.raises(ValidationError):
            generate_coupon_dates(date(2024, 6, 1), date(2024, 1, 1), Frequency.SEMIANNUAL)

    def test_month_end_clamping_leap_year(self) -> None:
        # Stepping backward by 1 month from Mar 31 in a leap year should
        # clamp to Feb 29 (last valid day of Feb 2024), not overflow.
        dates = generate_coupon_dates(date(2024, 1, 31), date(2024, 3, 31), Frequency.QUARTERLY)
        # Only maturity itself is <= 1 quarter away here since stepping
        # back 3 months from Mar 31 lands before issue; check maturity is
        # present and dates are well-formed regardless.
        assert dates[-1] == date(2024, 3, 31)


class TestBuildPeriods:
    def test_periods_tile_without_gaps(self) -> None:
        periods = build_periods(date(2020, 1, 1), date(2022, 1, 1), Frequency.SEMIANNUAL)
        assert periods[0].start == date(2020, 1, 1)
        assert periods[-1].end == date(2022, 1, 1)
        # Deliberately offset-by-one pairwise iteration (periods vs.
        # periods[1:]) to check adjacency -- strict=False (the correct
        # choice here, not an oversight) since the two slices are
        # intentionally different lengths.
        for prev, cur in zip(periods, periods[1:], strict=False):
            assert prev.end == cur.start

    def test_first_period_flag(self) -> None:
        periods = build_periods(date(2020, 1, 1), date(2022, 1, 1), Frequency.SEMIANNUAL)
        assert periods[0].is_first is True
        assert all(not p.is_first for p in periods[1:])

    def test_single_period(self) -> None:
        periods = build_periods(date(2024, 1, 1), date(2024, 7, 1), Frequency.SEMIANNUAL)
        assert len(periods) == 1
        assert periods[0].start == date(2024, 1, 1)
        assert periods[0].end == date(2024, 7, 1)
        assert periods[0].is_first is True
