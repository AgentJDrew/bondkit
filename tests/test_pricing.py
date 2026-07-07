"""Tests for pricing: present value from yield, and the YTM solver.

Includes the required textbook example, the price<->yield round-trip
check to ~1e-8, and the par-bond-at-par-yield check.
"""

from __future__ import annotations

from datetime import date

import pytest

from bondkit import Bond, Frequency
from bondkit.exceptions import ValidationError
from bondkit.pricing import discount_factor, price_from_yield, yield_to_maturity


class TestTextbookExample:
    def test_textbook_price_example(self, textbook_bond: Bond) -> None:
        """20-year, 8% semiannual coupon bond (face 100) priced to yield
        10%, settled exactly at issue (40 whole semiannual periods
        remain). This is the classic worked example from Fabozzi, *Bond
        Markets, Analysis, and Strategies*, 9th ed., Ch. 3 ("Pricing a
        Bond"), independently reproduced here from first principles:

            n = 40 periods, coupon = 4.00/period, periodic yield = 5%
            price = 4 * [ (1 - 1.05^-40) / 0.05 ] + 100 * 1.05^-40
                  = 4 * 17.159086353994446 + 14.204568230027764
                  = 68.63634541597779 + 14.204568230027764
                  = 82.84091364600555

        (annuity factor and PV of face value shown to full precision so
        the arithmetic is independently checkable without re-deriving it).
        """
        settle = date(2000, 1, 1)  # bond issued 2000-01-01, matures 2020-01-01
        expected_price = 82.84091364600555
        price = textbook_bond.dirty_price(0.10, settle)
        assert price == pytest.approx(expected_price, abs=1e-9)

    def test_textbook_example_has_40_periods(self, textbook_bond: Bond) -> None:
        flows = textbook_bond.cash_flows(date(2000, 1, 1))
        assert len(flows) == 40


class TestParBondAtParYield:
    def test_par_bond_prices_at_par(self, par_bond: Bond) -> None:
        # A coupon bond priced at a yield equal to its coupon rate, valued
        # exactly at issue (or any coupon date), must price to exactly
        # par (100) -- the defining property of a "par bond".
        settle = date(2020, 1, 1)  # a coupon date (issue date here)
        price = par_bond.dirty_price(par_bond.coupon_rate, settle)
        assert price == pytest.approx(100.0, abs=1e-8)

    def test_par_bond_at_any_coupon_date(self, par_bond: Bond) -> None:
        # Same check part-way through the bond's life, still landing
        # exactly on a coupon date.
        settle = date(2022, 7, 1)
        price = par_bond.dirty_price(par_bond.coupon_rate, settle)
        assert price == pytest.approx(100.0, abs=1e-8)

    def test_annual_par_bond(self) -> None:
        b = Bond(100.0, 0.045, Frequency.ANNUAL, date(2024, 1, 1), date(2034, 1, 1))
        price = b.dirty_price(0.045, date(2024, 1, 1))
        assert price == pytest.approx(100.0, abs=1e-8)

    def test_zero_coupon_prices_below_par_for_positive_yield(self, zero_coupon_bond: Bond) -> None:
        price = zero_coupon_bond.dirty_price(0.05, date(2020, 1, 1))
        assert price < 100.0


class TestPriceYieldRoundTrip:
    """Round-trip a yield -> price -> recovered yield and require the
    recovered yield to match the original to within 1e-8, per spec.
    """

    @pytest.mark.parametrize(
        "coupon_rate,true_yield,settle_offset_days",
        [
            (0.06, 0.06, 0),      # at par
            (0.06, 0.03, 0),      # premium (yield well below coupon)
            (0.06, 0.12, 0),      # discount (yield well above coupon)
            (0.02, 0.08, 0),      # low coupon, high yield
            (0.00, 0.05, 0),      # zero-coupon-like case handled via par_bond fixture below separately
            (0.06, 0.06, 90),     # mid-period settlement
            (0.06, 0.06, 365),    # settlement well into the bond's life
        ],
    )
    def test_round_trip(self, par_bond: Bond, coupon_rate: float, true_yield: float, settle_offset_days: int) -> None:
        from datetime import timedelta

        bond = Bond(
            100.0, coupon_rate, Frequency.SEMIANNUAL, date(2020, 1, 1), date(2025, 1, 1)
        )
        settle = date(2020, 1, 1) + timedelta(days=settle_offset_days)
        price = bond.dirty_price(true_yield, settle)
        recovered_yield = yield_to_maturity(bond, price, settle, use_dirty_price=True)
        assert recovered_yield == pytest.approx(true_yield, abs=1e-8)

    def test_round_trip_zero_coupon(self, zero_coupon_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        true_yield = 0.045
        price = zero_coupon_bond.dirty_price(true_yield, settle)
        recovered = yield_to_maturity(zero_coupon_bond, price, settle)
        assert recovered == pytest.approx(true_yield, abs=1e-8)

    def test_round_trip_extreme_high_yield(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        true_yield = 0.35
        price = par_bond.dirty_price(true_yield, settle)
        recovered = yield_to_maturity(par_bond, price, settle)
        assert recovered == pytest.approx(true_yield, abs=1e-8)

    def test_round_trip_using_clean_price(self, par_bond: Bond) -> None:
        # use_dirty_price=False path: solve from a clean (quoted) price at
        # a mid-period settlement date, where accrued interest is nonzero.
        settle = date(2021, 4, 1)
        true_yield = 0.07
        clean = par_bond.clean_price(true_yield, settle)
        recovered = yield_to_maturity(par_bond, clean, settle, use_dirty_price=False)
        assert recovered == pytest.approx(true_yield, abs=1e-8)

    def test_round_trip_textbook_bond(self, textbook_bond: Bond) -> None:
        settle = date(2000, 1, 1)
        price = textbook_bond.dirty_price(0.10, settle)
        recovered = yield_to_maturity(textbook_bond, price, settle)
        assert recovered == pytest.approx(0.10, abs=1e-8)


class TestDiscountFactor:
    def test_zero_time_is_one(self) -> None:
        assert discount_factor(0.05, 2, 0.0) == pytest.approx(1.0)

    def test_matches_manual_compounding(self) -> None:
        # (1 + 0.05/2)^(-2*3) for a 3-year discount at 5% semiannual.
        expected = (1 + 0.025) ** (-6)
        assert discount_factor(0.05, 2, 3.0) == pytest.approx(expected)

    def test_invalid_yield_domain_raises(self) -> None:
        with pytest.raises(ValidationError):
            discount_factor(-3.0, 2, 1.0)  # 1 + (-3)/2 = -0.5 <= 0


class TestYtmValidation:
    def test_nonpositive_price_raises(self, par_bond: Bond) -> None:
        with pytest.raises(ValidationError):
            yield_to_maturity(par_bond, 0.0, date(2020, 1, 1))
        with pytest.raises(ValidationError):
            yield_to_maturity(par_bond, -10.0, date(2020, 1, 1))


class TestYtmBrentFallback:
    """Exercises the Brent-fallback phase of the YTM solver directly,
    rather than relying on it being reached incidentally: an
    ``initial_guess`` placed exactly on the periodic-compounding domain
    boundary (``1 + y/frequency == 0``) makes the very first Newton
    evaluation raise internally, so Newton contributes zero progress and
    the entire solve is carried by Brent's bracketed search -- proving
    the fallback is correct on its own, not merely present.
    """

    def test_brent_fallback_recovers_correct_yield(self, par_bond: Bond) -> None:
        settle = date(2020, 1, 1)
        true_yield = 0.06
        price = price_from_yield(par_bond, true_yield, settle)

        freq = int(par_bond.frequency)
        boundary_guess = -float(freq)  # 1 + (-freq)/freq == 0 exactly

        recovered = yield_to_maturity(par_bond, price, settle, initial_guess=boundary_guess)
        assert recovered == pytest.approx(true_yield, abs=1e-8)

    def test_brent_fallback_on_discount_bond(self) -> None:
        # A different bond/yield combination through the same forced-
        # fallback path, to confirm it's not a one-off coincidence.
        bond = Bond(100.0, 0.03, Frequency.QUARTERLY, date(2022, 1, 1), date(2032, 1, 1))
        settle = date(2022, 1, 1)
        true_yield = 0.09
        price = price_from_yield(bond, true_yield, settle)

        freq = int(bond.frequency)
        recovered = yield_to_maturity(bond, price, settle, initial_guess=-float(freq))
        assert recovered == pytest.approx(true_yield, abs=1e-8)

    def test_brent_iteration_budget_exhaustion_raises_convergence_error(self, par_bond: Bond) -> None:
        # Force straight to the Brent phase (via the domain-boundary
        # initial_guess trick used above) and starve it of iterations
        # (maxiter=1, passed through from max_iter) so Brent's own
        # RuntimeError on non-convergence is caught and re-wrapped as
        # bondkit's ConvergenceError -- the other reachable failure path
        # in the fallback phase, alongside "no bracket found".
        from bondkit.exceptions import ConvergenceError

        settle = date(2020, 1, 1)
        price = price_from_yield(par_bond, 0.06, settle)
        freq = int(par_bond.frequency)

        with pytest.raises(ConvergenceError):
            yield_to_maturity(
                par_bond,
                price,
                settle,
                initial_guess=-float(freq),  # force straight to Brent
                max_iter=1,  # too tight for Brent to converge
            )
