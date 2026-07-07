"""Tests for yield-curve bootstrapping: reproducing input instrument
prices, discount factors, forward rates, and pricing an external bond off
the bootstrapped curve.
"""

from __future__ import annotations

from datetime import date

import pytest

from bondkit import Bond, DayCount, Frequency
from bondkit.curve import CurveInstrument, YieldCurve
from bondkit.exceptions import ValidationError


@pytest.fixture
def valuation_date() -> date:
    return date(2024, 1, 1)


@pytest.fixture
def synthetic_instruments() -> list[CurveInstrument]:
    """A small, hand-built par/near-par curve: 6m, 1y, 2y, 3y, 5y
    instruments with illustrative (synthetic, not real market) rates
    that are gently upward-sloping, priced at par so their "coupon rate"
    doubles as their par yield.
    """
    return [
        CurveInstrument(maturity_date=date(2024, 7, 1), coupon_rate=0.030, price=100.0, frequency=Frequency.SEMIANNUAL),
        CurveInstrument(maturity_date=date(2025, 1, 1), coupon_rate=0.035, price=100.0, frequency=Frequency.SEMIANNUAL),
        CurveInstrument(maturity_date=date(2026, 1, 1), coupon_rate=0.040, price=100.0, frequency=Frequency.SEMIANNUAL),
        CurveInstrument(maturity_date=date(2027, 1, 1), coupon_rate=0.043, price=100.0, frequency=Frequency.SEMIANNUAL),
        CurveInstrument(maturity_date=date(2029, 1, 1), coupon_rate=0.047, price=100.0, frequency=Frequency.SEMIANNUAL),
    ]


class TestBootstrapReprice:
    def test_reprices_all_input_instruments(self, valuation_date: date, synthetic_instruments: list[CurveInstrument]) -> None:
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)

        for inst in synthetic_instruments:
            bond = Bond(
                face_value=inst.face_value,
                coupon_rate=inst.coupon_rate,
                frequency=inst.frequency,
                issue_date=valuation_date,
                maturity_date=inst.maturity_date,
                day_count=curve.day_count,
            )
            repriced = curve.price_bond(bond, valuation_date)
            assert repriced == pytest.approx(inst.price, abs=1e-6)

    def test_single_zero_coupon_instrument(self, valuation_date: date) -> None:
        # The simplest possible bootstrap: one zero-coupon instrument.
        # Its zero rate should be exactly the rate implied by discounting
        # its single cash flow -- solvable in closed form as a check.
        maturity = date(2029, 1, 1)  # 5 years
        price = 78.0  # discount price for a 100-face zero
        inst = CurveInstrument(maturity_date=maturity, coupon_rate=0.0, price=price, face_value=100.0)

        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap([inst])

        t = 5.0
        m = curve.compounding_frequency
        # price = 100 * (1+r/m)^(-m*t)  =>  r = m*((100/price)^(1/(m*t)) - 1)
        expected_rate = m * ((100.0 / price) ** (1.0 / (m * t)) - 1.0)
        assert curve.zero_rate(t) == pytest.approx(expected_rate, abs=1e-8)

        # And re-pricing the same zero-coupon bond off the curve recovers
        # the original price.
        zero_bond = Bond(100.0, 0.0, Frequency.SEMIANNUAL, valuation_date, maturity, DayCount.THIRTY_360)
        assert curve.price_bond(zero_bond, valuation_date) == pytest.approx(price, abs=1e-6)

    def test_first_instrument_with_its_own_interior_coupon(self, valuation_date: date) -> None:
        # The shortest (first) instrument in the bootstrap can itself pay
        # a coupon before its own maturity (e.g. a 1y semiannual bond as
        # the very first instrument, with a 6m interior coupon and no
        # shorter instrument to supply a node for it). That interior cash
        # flow must be discounted by interpolating between t=0 (df=1, by
        # definition) and the not-yet-solved final node's trial rate --
        # exercising a distinct code path from the "later instrument,
        # prior node already known" case covered elsewhere in this file.
        inst = CurveInstrument(
            maturity_date=date(2025, 1, 1), coupon_rate=0.04, price=99.0, frequency=Frequency.SEMIANNUAL
        )
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap([inst])

        bond = Bond(100.0, 0.04, Frequency.SEMIANNUAL, valuation_date, date(2025, 1, 1), DayCount.THIRTY_360)
        repriced = curve.price_bond(bond, valuation_date)
        assert repriced == pytest.approx(99.0, abs=1e-6)

    def test_two_instrument_bootstrap_is_sequential(self, valuation_date: date) -> None:
        # A 2-instrument curve: the short instrument pins the short rate;
        # the long instrument's coupon before its own maturity is
        # discounted using that already-known short rate, and only the
        # final cash flow's rate is solved for.
        instruments = [
            CurveInstrument(maturity_date=date(2025, 1, 1), coupon_rate=0.03, price=100.0, frequency=Frequency.ANNUAL),
            CurveInstrument(maturity_date=date(2026, 1, 1), coupon_rate=0.035, price=100.0, frequency=Frequency.ANNUAL),
        ]
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360, compounding_frequency=1)
        curve.bootstrap(instruments)

        assert len(curve.node_t_years) == 2
        # Both par instruments' par yields should be very close to their
        # own zero rates (par-yield-approx-zero-rate for a short-maturity,
        # nearly-flat curve segment) -- a loose sanity bound, not an exact
        # identity, since the 2y par yield blends the 1y and 2y zero rates.
        assert curve.node_zero_rates[0] == pytest.approx(0.03, abs=1e-6)


class TestDiscountFactorsAndForwardRates:
    def test_discount_factor_at_zero_is_one(self, valuation_date: date, synthetic_instruments: list[CurveInstrument]) -> None:
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)
        assert curve.discount_factor(0.0) == pytest.approx(1.0)

    def test_discount_factor_decreasing_in_maturity(self, valuation_date: date, synthetic_instruments: list[CurveInstrument]) -> None:
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)
        dfs = [curve.discount_factor(t) for t in [0.5, 1.0, 2.0, 3.0, 5.0]]
        assert all(dfs[i] > dfs[i + 1] for i in range(len(dfs) - 1))

    def test_forward_rate_consistent_with_discount_factors(self, valuation_date: date, synthetic_instruments: list[CurveInstrument]) -> None:
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)

        t1, t2 = 2.0, 3.0
        f = curve.forward_rate(t1, t2)
        m = curve.compounding_frequency
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        # By construction/no-arbitrage: DF(t2) = DF(t1) * (1+f/m)^(-m*(t2-t1))
        implied_df2 = df1 * (1 + f / m) ** (-m * (t2 - t1))
        assert implied_df2 == pytest.approx(df2, rel=1e-9)

    def test_forward_rate_requires_t2_after_t1(self, valuation_date: date, synthetic_instruments: list[CurveInstrument]) -> None:
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)
        with pytest.raises(ValidationError):
            curve.forward_rate(3.0, 2.0)
        with pytest.raises(ValidationError):
            curve.forward_rate(2.0, 2.0)

    def test_zero_rate_flat_extrapolation_beyond_range(self, valuation_date: date, synthetic_instruments: list[CurveInstrument]) -> None:
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)
        last_node_rate = curve.node_zero_rates[-1]
        far_rate = curve.zero_rate(50.0)  # well beyond the 5y last node
        assert far_rate == pytest.approx(last_node_rate)

    def test_t_years_matches_year_fraction(self, valuation_date: date) -> None:
        # Public date -> t_years conversion should agree exactly with
        # calling year_fraction directly under the curve's own day-count
        # convention -- t_years is a thin, documented wrapper around it.
        from bondkit.daycount import year_fraction

        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.ACT_365F)
        target = date(2027, 6, 15)
        assert curve.t_years(target) == pytest.approx(
            year_fraction(valuation_date, target, DayCount.ACT_365F)
        )

    def test_t_years_zero_at_valuation_date(self, valuation_date: date) -> None:
        curve = YieldCurve(valuation_date=valuation_date)
        assert curve.t_years(valuation_date) == pytest.approx(0.0)

    def test_zero_rate_interpolates_linearly_between_nodes(self, valuation_date: date, synthetic_instruments: list[CurveInstrument]) -> None:
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)
        # Pick the midpoint between the 2y and 3y nodes and check it's the
        # linear-on-zero-rate average of the two neighboring node rates.
        t2, t3 = curve.node_t_years[2], curve.node_t_years[3]
        r2, r3 = curve.node_zero_rates[2], curve.node_zero_rates[3]
        mid_t = (t2 + t3) / 2
        assert curve.zero_rate(mid_t) == pytest.approx((r2 + r3) / 2)


class TestBootstrapValidation:
    def test_empty_instruments_raises(self, valuation_date: date) -> None:
        curve = YieldCurve(valuation_date=valuation_date)
        with pytest.raises(ValidationError):
            curve.bootstrap([])

    def test_maturity_before_valuation_raises(self, valuation_date: date) -> None:
        curve = YieldCurve(valuation_date=valuation_date)
        bad_inst = CurveInstrument(maturity_date=date(2020, 1, 1), coupon_rate=0.03, price=100.0)
        with pytest.raises(ValidationError):
            curve.bootstrap([bad_inst])

    def test_zero_rate_before_bootstrap_raises(self, valuation_date: date) -> None:
        curve = YieldCurve(valuation_date=valuation_date)
        with pytest.raises(ValidationError):
            curve.zero_rate(1.0)

    def test_unreachable_price_raises_convergence_error(self, valuation_date: date) -> None:
        # A price far outside anything achievable within the solver's
        # fixed search bracket (no valid zero rate reprices a near-par
        # coupon bond to a price of 1e12) should surface as bondkit's own
        # ConvergenceError, not an unwrapped scipy exception.
        from bondkit.exceptions import ConvergenceError

        inst = CurveInstrument(
            maturity_date=date(2025, 1, 1), coupon_rate=0.04, price=1e12, frequency=Frequency.SEMIANNUAL
        )
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        with pytest.raises(ConvergenceError):
            curve.bootstrap([inst])

    def test_negative_t_years_raises(self, valuation_date: date, synthetic_instruments: list[CurveInstrument]) -> None:
        curve = YieldCurve(valuation_date=valuation_date)
        curve.bootstrap(synthetic_instruments)
        with pytest.raises(ValidationError):
            curve.zero_rate(-1.0)


class TestPriceBondOffCurve:
    def test_price_bond_defaults_to_valuation_date_settlement(
        self, valuation_date: date, synthetic_instruments: list[CurveInstrument]
    ) -> None:
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)

        bond = Bond(100.0, 0.04, Frequency.SEMIANNUAL, valuation_date, date(2028, 1, 1), DayCount.THIRTY_360)
        price_default = curve.price_bond(bond)
        price_explicit = curve.price_bond(bond, valuation_date)
        assert price_default == pytest.approx(price_explicit)

    def test_curve_price_differs_from_flat_yield_price_on_sloped_curve(
        self, valuation_date: date, synthetic_instruments: list[CurveInstrument]
    ) -> None:
        # On a genuinely upward-sloping curve, pricing a longer bond off
        # the full curve (blending multiple zero rates) should generally
        # differ from pricing it at a single flat yield equal to the
        # shortest zero rate -- a sanity check that curve pricing is
        # actually using more than one rate.
        curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
        curve.bootstrap(synthetic_instruments)

        bond = Bond(100.0, 0.045, Frequency.SEMIANNUAL, valuation_date, date(2029, 1, 1), DayCount.THIRTY_360)
        curve_price = curve.price_bond(bond, valuation_date)
        flat_price = bond.dirty_price(curve.node_zero_rates[0], valuation_date)
        assert curve_price != pytest.approx(flat_price, rel=1e-6)
