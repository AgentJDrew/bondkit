"""Example: bootstrap a zero-coupon (spot rate) curve from a small set of
par-priced coupon instruments, inspect the resulting discount factors and
implied forward rates, and price an off-the-run bond directly off the
curve (rather than at a single flat yield).

**Synthetic rates only.** Every rate below is illustrative and made up
for this demonstration -- it is NOT sourced from any real market data
feed and should not be treated as a market view.

Run with:  python examples/build_a_yield_curve.py
"""

from __future__ import annotations

from datetime import date

from bondkit import Bond, DayCount, Frequency
from bondkit.curve import CurveInstrument, YieldCurve


def main() -> None:
    valuation_date = date(2026, 1, 1)

    # A small, hand-built, illustrative par curve: each instrument is a
    # semiannual coupon bond priced exactly at par (100), so its coupon
    # rate doubles as its par yield. Rates are gently upward-sloping, a
    # typical (though entirely synthetic) curve shape.
    instruments = [
        CurveInstrument(maturity_date=date(2026, 7, 1), coupon_rate=0.030, price=100.0),
        CurveInstrument(maturity_date=date(2027, 1, 1), coupon_rate=0.033, price=100.0),
        CurveInstrument(maturity_date=date(2028, 1, 1), coupon_rate=0.037, price=100.0),
        CurveInstrument(maturity_date=date(2031, 1, 1), coupon_rate=0.042, price=100.0),
        CurveInstrument(maturity_date=date(2036, 1, 1), coupon_rate=0.045, price=100.0),
    ]

    print("=" * 72)
    print("bondkit example: bootstrapping a zero-coupon curve")
    print("=" * 72)
    print(f"Valuation date: {valuation_date}")
    print()
    print("Input instruments (par-priced coupon bonds):")
    for inst in instruments:
        years = (inst.maturity_date - valuation_date).days / 365.25
        print(f"  {inst.maturity_date}  (~{years:4.1f}y)   coupon={inst.coupon_rate:.3%}   price={inst.price:.2f}")
    print()

    curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
    curve.bootstrap(instruments)

    print("Bootstrapped zero-coupon (spot) rates:")
    for t, r in zip(curve.node_t_years, curve.node_zero_rates, strict=True):
        print(f"  t={t:5.2f}y   zero rate={r:.4%}   discount factor={curve.discount_factor(t):.6f}")
    print()

    # Verify the bootstrap: re-pricing each input instrument off the
    # finished curve should reproduce its original (par) price.
    print("Reproducing input instrument prices off the bootstrapped curve:")
    max_abs_error = 0.0
    for inst in instruments:
        bond = Bond(
            face_value=inst.face_value,
            coupon_rate=inst.coupon_rate,
            frequency=inst.frequency,
            issue_date=valuation_date,
            maturity_date=inst.maturity_date,
            day_count=curve.day_count,
        )
        repriced = curve.price_bond(bond, valuation_date)
        error = repriced - inst.price
        max_abs_error = max(max_abs_error, abs(error))
        print(f"  {inst.maturity_date}   target={inst.price:.6f}   repriced={repriced:.6f}   error={error:+.2e}")
    print(f"\nMax absolute reprice error: {max_abs_error:.2e}  (should be ~1e-9 or smaller)")
    print()

    # Implied forward rate between two curve points, e.g. the 2y-5y
    # forward -- the market's implied view of the 3-year rate starting 2
    # years from now, derived purely from no-arbitrage on the curve.
    forward_2y5y = curve.forward_rate(2.0, 5.0)
    print(f"Implied 2y-5y forward rate: {forward_2y5y:.4%}")
    print()

    # Price a bond that was NOT one of the bootstrap instruments (an
    # "off-the-run" bond with a different coupon/maturity), off the full
    # curve -- each of its cash flows is discounted at the curve's own
    # rate for that cash flow's date, not a single flat yield.
    off_the_run = Bond(
        face_value=100.0,
        coupon_rate=0.038,
        frequency=Frequency.SEMIANNUAL,
        issue_date=valuation_date,
        maturity_date=date(2033, 1, 1),
        day_count=curve.day_count,
    )
    curve_price = curve.price_bond(off_the_run, valuation_date)
    flat_price_at_shortest_zero = off_the_run.dirty_price(curve.node_zero_rates[0], valuation_date)

    print("Pricing an off-the-run 7y 3.8% bond off the curve:")
    print(f"  Full-curve price:                         {curve_price:.4f}")
    print(f"  (contrast) flat-yield price at 6m zero:    {flat_price_at_shortest_zero:.4f}")
    print("  The difference shows the curve is genuinely blending multiple")
    print("  zero rates across the bond's cash flows, not collapsing to one rate.")


if __name__ == "__main__":
    main()
