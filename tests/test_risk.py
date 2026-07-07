"""Tests for duration, DV01, and convexity: analytical formulas
cross-checked against finite-difference (bump-the-yield) approximations,
the DV01 <-> modified-duration relationship, and the zero-coupon
Macaulay-duration-equals-maturity identity.
"""

from __future__ import annotations

from datetime import date

import pytest

from bondkit import Bond
from bondkit.pricing import price_from_yield
from bondkit.risk import (
    convexity,
    dollar_duration,
    dv01,
    macaulay_duration,
    modified_duration,
    price_change_for_yield_shift,
    pv01,
)


def _finite_diff_modified_duration(bond: Bond, y: float, settle: date, bump: float = 1e-4) -> float:
    """Central-difference modified duration: -(1/P) * dP/dy, approximated
    by symmetric bumps of size ``bump`` around ``y``.
    """
    p_up = price_from_yield(bond, y + bump, settle)
    p_down = price_from_yield(bond, y - bump, settle)
    p0 = price_from_yield(bond, y, settle)
    dp_dy = (p_up - p_down) / (2 * bump)
    return -dp_dy / p0


def _finite_diff_convexity(bond: Bond, y: float, settle: date, bump: float = 1e-4) -> float:
    """Central-difference convexity: (1/P) * d^2P/dy^2, via the standard
    three-point second-derivative approximation.
    """
    p_up = price_from_yield(bond, y + bump, settle)
    p_down = price_from_yield(bond, y - bump, settle)
    p0 = price_from_yield(bond, y, settle)
    d2p_dy2 = (p_up - 2 * p0 + p_down) / (bump**2)
    return d2p_dy2 / p0


class TestDurationVsFiniteDifference:
    @pytest.mark.parametrize("y", [0.03, 0.06, 0.10])
    def test_modified_duration_matches_finite_difference(self, par_bond: Bond, y: float) -> None:
        settle = date(2020, 1, 1)
        analytical = modified_duration(par_bond, y, settle)
        numerical = _finite_diff_modified_duration(par_bond, y, settle)
        assert analytical == pytest.approx(numerical, rel=1e-6)

    @pytest.mark.parametrize("y", [0.03, 0.06, 0.10])
    def test_convexity_matches_finite_difference(self, par_bond: Bond, y: float) -> None:
        settle = date(2020, 1, 1)
        analytical = convexity(par_bond, y, settle)
        numerical = _finite_diff_convexity(par_bond, y, settle)
        # Convexity is a second-derivative estimate; central-difference
        # truncation error is larger than for the first derivative, so a
        # slightly looser (still tight) relative tolerance is used.
        assert analytical == pytest.approx(numerical, rel=1e-4)

    def test_textbook_bond_duration_matches_finite_difference(self, textbook_bond: Bond) -> None:
        settle = date(2000, 1, 1)
        analytical = modified_duration(textbook_bond, 0.10, settle)
        numerical = _finite_diff_modified_duration(textbook_bond, 0.10, settle)
        assert analytical == pytest.approx(numerical, rel=1e-6)

    def test_zero_coupon_duration_matches_finite_difference(self, zero_coupon_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        analytical = modified_duration(zero_coupon_bond, 0.05, settle)
        numerical = _finite_diff_modified_duration(zero_coupon_bond, 0.05, settle)
        assert analytical == pytest.approx(numerical, rel=1e-6)


class TestZeroCouponMacaulayDuration:
    def test_macaulay_duration_equals_maturity_at_issue(self, zero_coupon_bond: Bond) -> None:
        # A zero-coupon bond has a single cash flow at maturity, so its
        # PV-weighted average time to receipt is trivially exactly the
        # time to maturity -- the textbook zero-coupon duration identity.
        settle = date(2020, 1, 1)  # bond issue_date; maturity 2030-01-01 -> 10 years
        d_mac = macaulay_duration(zero_coupon_bond, 0.05, settle)
        assert d_mac == pytest.approx(10.0, abs=1e-9)

    def test_macaulay_duration_equals_maturity_midlife(self, zero_coupon_bond: Bond) -> None:
        settle = date(2023, 1, 1)  # 7 years remaining to 2030-01-01
        d_mac = macaulay_duration(zero_coupon_bond, 0.07, settle)
        assert d_mac == pytest.approx(7.0, abs=1e-9)

    def test_holds_across_multiple_yields(self, zero_coupon_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        for y in [0.01, 0.05, 0.10, 0.20]:
            assert macaulay_duration(zero_coupon_bond, y, settle) == pytest.approx(10.0, abs=1e-9)


class TestDv01Relation:
    def test_dv01_equals_modified_duration_times_price_times_bp(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        y = 0.06
        price = price_from_yield(par_bond, y, settle)
        d_mod = modified_duration(par_bond, y, settle)
        expected_dv01 = d_mod * price * 0.0001
        assert dv01(par_bond, y, settle) == pytest.approx(expected_dv01)

    def test_pv01_is_alias_for_dv01(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        assert pv01(par_bond, 0.06, settle) == pytest.approx(dv01(par_bond, 0.06, settle))

    def test_dv01_matches_finite_difference_price_change(self, par_bond: Bond) -> None:
        # DV01 should approximate the actual dollar price change for a 1bp
        # yield bump (to within the small convexity correction).
        settle = date(2020, 1, 1)
        y = 0.06
        bump = 0.0001
        p0 = price_from_yield(par_bond, y, settle)
        p_up = price_from_yield(par_bond, y + bump, settle)
        actual_change = p0 - p_up  # price falls as yield rises
        assert dv01(par_bond, y, settle) == pytest.approx(actual_change, rel=1e-3)

    def test_dollar_duration_scales_to_dv01(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        dd = dollar_duration(par_bond, 0.06, settle)
        assert dv01(par_bond, 0.06, settle) == pytest.approx(dd * 0.0001)

    def test_dv01_positive_for_positive_price(self, par_bond: Bond, zero_coupon_bond: Bond) -> None:
        assert dv01(par_bond, 0.06, date(2020, 1, 1)) > 0
        assert dv01(zero_coupon_bond, 0.05, date(2020, 1, 1)) > 0


class TestPriceChangeApproximation:
    def test_second_order_beats_first_order_for_large_shift(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        y = 0.06
        shift = 0.02  # 200bp, large enough for convexity to matter
        p0 = price_from_yield(par_bond, y, settle)
        p_actual = price_from_yield(par_bond, y + shift, settle)
        actual_pct_change = (p_actual - p0) / p0

        first_order = price_change_for_yield_shift(par_bond, y, settle, shift, order=1)
        second_order = price_change_for_yield_shift(par_bond, y, settle, shift, order=2)

        err_first = abs(first_order - actual_pct_change)
        err_second = abs(second_order - actual_pct_change)
        assert err_second < err_first

    def test_small_shift_approximation_is_tight(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        y = 0.06
        shift = 0.0005  # 5bp
        p0 = price_from_yield(par_bond, y, settle)
        p_actual = price_from_yield(par_bond, y + shift, settle)
        actual_pct_change = (p_actual - p0) / p0
        approx = price_change_for_yield_shift(par_bond, y, settle, shift, order=2)
        assert approx == pytest.approx(actual_pct_change, abs=1e-6)

    def test_invalid_order_raises(self, par_bond: Bond) -> None:
        from bondkit.exceptions import ValidationError

        with pytest.raises(ValidationError, match="order"):
            price_change_for_yield_shift(par_bond, 0.06, date(2020, 1, 1), 0.001, order=3)  # type: ignore[arg-type]


class TestMacaulayModifiedRelation:
    def test_modified_equals_macaulay_over_one_plus_y_over_m(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        y = 0.06
        d_mac = macaulay_duration(par_bond, y, settle)
        d_mod = modified_duration(par_bond, y, settle)
        freq = int(par_bond.frequency)
        assert d_mod == pytest.approx(d_mac / (1 + y / freq))

    def test_modified_duration_less_than_macaulay_for_positive_yield(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        assert modified_duration(par_bond, 0.06, settle) < macaulay_duration(par_bond, 0.06, settle)
