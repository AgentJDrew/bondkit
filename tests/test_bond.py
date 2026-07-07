"""Tests for the Bond class: cash flows, accrued interest, clean/dirty
price, current yield, and input validation.
"""

from __future__ import annotations

from datetime import date

import pytest

from bondkit import Bond, Frequency
from bondkit.exceptions import ValidationError


class TestBondValidation:
    def test_negative_face_value_raises(self) -> None:
        with pytest.raises(ValidationError, match="face_value"):
            Bond(-100.0, 0.05, Frequency.SEMIANNUAL, date(2024, 1, 1), date(2025, 1, 1))

    def test_zero_face_value_raises(self) -> None:
        with pytest.raises(ValidationError, match="face_value"):
            Bond(0.0, 0.05, Frequency.SEMIANNUAL, date(2024, 1, 1), date(2025, 1, 1))

    def test_negative_coupon_rate_raises(self) -> None:
        with pytest.raises(ValidationError, match="coupon_rate"):
            Bond(100.0, -0.01, Frequency.SEMIANNUAL, date(2024, 1, 1), date(2025, 1, 1))

    def test_maturity_equal_issue_raises(self) -> None:
        with pytest.raises(ValidationError, match="maturity_date"):
            Bond(100.0, 0.05, Frequency.SEMIANNUAL, date(2024, 1, 1), date(2024, 1, 1))

    def test_maturity_before_issue_raises(self) -> None:
        with pytest.raises(ValidationError, match="maturity_date"):
            Bond(100.0, 0.05, Frequency.SEMIANNUAL, date(2025, 1, 1), date(2024, 1, 1))

    def test_bad_frequency_raises(self) -> None:
        with pytest.raises(ValidationError, match="frequency"):
            Bond(100.0, 0.05, 3, date(2024, 1, 1), date(2025, 1, 1))  # type: ignore[arg-type]

    def test_bad_day_count_string_raises(self) -> None:
        with pytest.raises(ValidationError):
            Bond(100.0, 0.05, Frequency.SEMIANNUAL, date(2024, 1, 1), date(2025, 1, 1), day_count="NOT_REAL")

    def test_bad_day_count_type_raises(self) -> None:
        with pytest.raises(ValidationError, match="day_count"):
            Bond(100.0, 0.05, Frequency.SEMIANNUAL, date(2024, 1, 1), date(2025, 1, 1), day_count=12345)  # type: ignore[arg-type]

    def test_zero_coupon_rate_allowed(self) -> None:
        b = Bond(100.0, 0.0, Frequency.SEMIANNUAL, date(2024, 1, 1), date(2025, 1, 1))
        assert b.coupon_payment == 0.0


class TestCouponPayment:
    def test_semiannual_coupon_amount(self, par_bond: Bond) -> None:
        # 6% annual on 100 face, semiannual -> 3.00 per period
        assert par_bond.coupon_payment == pytest.approx(3.0)

    def test_annual_coupon_amount(self) -> None:
        b = Bond(100.0, 0.05, Frequency.ANNUAL, date(2024, 1, 1), date(2029, 1, 1))
        assert b.coupon_payment == pytest.approx(5.0)

    def test_quarterly_coupon_amount(self) -> None:
        b = Bond(100.0, 0.08, Frequency.QUARTERLY, date(2024, 1, 1), date(2025, 1, 1))
        assert b.coupon_payment == pytest.approx(2.0)


class TestAccruedInterest:
    def test_zero_at_period_start(self, par_bond: Bond) -> None:
        assert par_bond.accrued_interest(date(2020, 1, 1)) == pytest.approx(0.0)

    def test_full_coupon_at_period_end(self, par_bond: Bond) -> None:
        # At the coupon date itself, a full period has elapsed.
        assert par_bond.accrued_interest(date(2020, 7, 1)) == pytest.approx(par_bond.coupon_payment)

    def test_halfway_through_period(self, par_bond: Bond) -> None:
        # 30/360: Jan 1 -> Apr 1 is exactly half of the Jan1->Jul1 period
        # (90/180 days under 30/360) -> half the coupon accrued.
        half = par_bond.accrued_interest(date(2020, 4, 1))
        assert half == pytest.approx(par_bond.coupon_payment / 2)

    def test_zero_coupon_bond_has_no_accrual(self, zero_coupon_bond: Bond) -> None:
        assert zero_coupon_bond.accrued_interest(date(2025, 6, 1)) == pytest.approx(0.0)

    def test_before_issue_raises(self, par_bond: Bond) -> None:
        with pytest.raises(ValidationError):
            par_bond.accrued_interest(date(2019, 1, 1))

    def test_on_maturity_date_is_fully_accrued(self, par_bond: Bond) -> None:
        # Settlement exactly on the maturity date: the final coupon
        # period has fully elapsed, so accrued interest equals the full
        # final coupon (matches `accrued_interest(period.end)` behavior
        # for every other coupon date, not a special "past maturity" case
        # since the bond's own last cash flow -- coupon + redemption --
        # is paid on this very date).
        settle = par_bond.maturity_date
        assert par_bond.accrued_interest(settle) == pytest.approx(par_bond.coupon_payment)

    def test_after_maturity_raises(self, par_bond: Bond) -> None:
        # A full year past maturity has no accrual period to belong to.
        with pytest.raises(ValidationError):
            par_bond.accrued_interest(date(2026, 1, 1))


class TestCashFlows:
    def test_correct_count_and_final_includes_face(self, par_bond: Bond) -> None:
        flows = par_bond.cash_flows(date(2020, 1, 1))
        assert len(flows) == 10  # 5 years * 2 per year
        assert flows[-1].amount == pytest.approx(par_bond.coupon_payment + par_bond.face_value)
        for cf in flows[:-1]:
            assert cf.amount == pytest.approx(par_bond.coupon_payment)

    def test_excludes_past_flows(self, par_bond: Bond) -> None:
        flows = par_bond.cash_flows(date(2022, 1, 1))
        assert len(flows) == 6  # 3 remaining years * 2
        assert flows[0].date == date(2022, 7, 1)

    def test_t_years_increasing(self, par_bond: Bond) -> None:
        flows = par_bond.cash_flows(date(2020, 1, 1))
        t_values = [cf.t_years for cf in flows]
        assert t_values == sorted(t_values)
        assert all(t > 0 for t in t_values)

    def test_zero_coupon_single_flow(self, zero_coupon_bond: Bond) -> None:
        flows = zero_coupon_bond.cash_flows(date(2020, 1, 1))
        assert len(flows) == 1
        assert flows[0].amount == pytest.approx(100.0)
        assert flows[0].date == date(2030, 1, 1)

    def test_settlement_at_or_after_maturity_raises(self, par_bond: Bond) -> None:
        with pytest.raises(ValidationError):
            par_bond.cash_flows(date(2025, 1, 1))
        with pytest.raises(ValidationError):
            par_bond.cash_flows(date(2026, 1, 1))


class TestCleanDirtyPrice:
    def test_dirty_minus_accrued_equals_clean(self, par_bond: Bond) -> None:
        settle = date(2021, 3, 1)
        dirty = par_bond.dirty_price(0.06, settle)
        clean = par_bond.clean_price(0.06, settle)
        accrued = par_bond.accrued_interest(settle)
        assert clean == pytest.approx(dirty - accrued)

    def test_full_accrual_settling_exactly_on_coupon_date(self, par_bond: Bond) -> None:
        # Settling exactly ON a coupon date means the just-ended period
        # has fully accrued (owed to whoever held the bond through it),
        # so clean = dirty - one full coupon, not clean == dirty.
        settle = date(2021, 1, 1)  # exactly one coupon period after issue
        dirty = par_bond.dirty_price(0.06, settle)
        clean = par_bond.clean_price(0.06, settle)
        assert clean == pytest.approx(dirty - par_bond.coupon_payment)

    def test_accrual_resets_the_day_after_a_coupon_date(self, par_bond: Bond) -> None:
        # The day immediately AFTER a coupon payment starts a fresh
        # accrual period: only one day's worth of interest (1/180 of the
        # semiannual coupon under 30/360) has accrued -- tiny, and far
        # less than a half-period's accrual -- rather than a full period.
        from datetime import timedelta

        settle = date(2021, 1, 1) + timedelta(days=1)
        one_day_accrual = par_bond.accrued_interest(settle)
        assert one_day_accrual == pytest.approx(par_bond.coupon_payment / 180, abs=1e-9)
        assert one_day_accrual < par_bond.coupon_payment / 2

    def test_clean_equals_dirty_exactly_at_settlement_equal_to_next_period_start(self, par_bond: Bond) -> None:
        # Immediately at the START of a period (settlement == period.start,
        # e.g. the issue date itself, or equivalently querying right at a
        # coupon date boundary from the NEXT period's perspective) accrued
        # interest is exactly zero, so clean == dirty exactly.
        settle = par_bond.issue_date
        assert par_bond.accrued_interest(settle) == pytest.approx(0.0, abs=1e-12)
        assert par_bond.clean_price(0.06, settle) == pytest.approx(par_bond.dirty_price(0.06, settle))


class TestCurrentYield:
    def test_current_yield_at_par(self, par_bond: Bond) -> None:
        # At par (clean price 100), current yield == coupon rate exactly.
        assert par_bond.current_yield(100.0) == pytest.approx(0.06)

    def test_current_yield_below_par_exceeds_coupon(self, par_bond: Bond) -> None:
        assert par_bond.current_yield(90.0) > par_bond.coupon_rate

    def test_zero_or_negative_price_raises(self, par_bond: Bond) -> None:
        with pytest.raises(ValidationError):
            par_bond.current_yield(0.0)
        with pytest.raises(ValidationError):
            par_bond.current_yield(-5.0)

    def test_zero_coupon_current_yield_is_zero(self, zero_coupon_bond: Bond) -> None:
        assert zero_coupon_bond.current_yield(50.0) == pytest.approx(0.0)


class TestPeriodsProperty:
    def test_periods_span_issue_to_maturity(self, par_bond: Bond) -> None:
        periods = par_bond.periods
        assert periods[0].start == par_bond.issue_date
        assert periods[-1].end == par_bond.maturity_date
        assert len(periods) == 10  # 5 years * 2 semiannual periods/year

    def test_periods_returns_a_copy(self, par_bond: Bond) -> None:
        # Mutating the returned list must not affect the bond's internal
        # schedule -- `periods` should hand back a defensive copy.
        periods = par_bond.periods
        periods.clear()
        assert len(par_bond.periods) == 10
