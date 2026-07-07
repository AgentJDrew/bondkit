"""Example: price a Treasury-style bond, solve for its yield-to-maturity,
and compute risk measures.

**Illustrative rates only.** The coupon rate, yield, and settlement date
below are chosen to demonstrate the API cleanly -- they are NOT pulled
from any live market data source and should not be used for anything
resembling an investment decision. "Treasury-style" here just means "a
plain-vanilla, semiannual-coupon, bullet-redemption government-note
structure" (10-year, 4% coupon, $1,000 face, 30/360 day count -- the
conventional day count for a *hypothetical* illustration; real U.S.
Treasury notes/bonds actually settle on Actual/Actual, which bondkit also
supports -- see the ``day_count`` swap commented below).

Run with:  python examples/price_a_treasury_bond.py
"""

from __future__ import annotations

from datetime import date

from bondkit import (
    Bond,
    DayCount,
    Frequency,
    convexity,
    dv01,
    macaulay_duration,
    modified_duration,
    price_change_for_yield_shift,
    yield_to_maturity,
)


def main() -> None:
    # A hypothetical 10-year, 4% semiannual note, $1,000 face value.
    bond = Bond(
        face_value=1_000.0,
        coupon_rate=0.04,
        frequency=Frequency.SEMIANNUAL,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        day_count=DayCount.THIRTY_360,
        # Swap in DayCount.ACT_ACT here to match how real U.S. Treasury
        # notes/bonds are actually quoted -- bondkit supports both.
    )

    settlement = date(2026, 7, 15)  # a mid-life settlement date, 2 years in
    market_yield = 0.045  # illustrative: yield has risen 50bp above the coupon

    print("=" * 72)
    print("bondkit example: pricing a hypothetical 10y 4% note")
    print("=" * 72)
    print(f"Face value:        {bond.face_value:,.2f}")
    print(f"Coupon rate:       {bond.coupon_rate:.4%} ({bond.frequency.name.lower()})")
    print(f"Issue / Maturity:  {bond.issue_date} / {bond.maturity_date}")
    print(f"Day count:         {bond.day_count.value}")
    print(f"Settlement date:   {settlement}")
    print(f"Market yield:      {market_yield:.4%}")
    print()

    dirty = bond.dirty_price(market_yield, settlement)
    clean = bond.clean_price(market_yield, settlement)
    accrued = bond.accrued_interest(settlement)
    current_yield = bond.current_yield(clean)

    print(f"Dirty (full) price: {dirty:,.4f}")
    print(f"Accrued interest:   {accrued:,.4f}")
    print(f"Clean (quoted) price: {clean:,.4f}")
    print(f"Current yield:      {current_yield:.4%}")
    print()

    # Round-trip: recover the yield from the clean price we just computed.
    recovered_yield = yield_to_maturity(bond, clean, settlement, use_dirty_price=False)
    print(f"YTM solved from clean price: {recovered_yield:.6%}  (should match {market_yield:.4%})")
    print()

    # Risk measures.
    d_mac = macaulay_duration(bond, market_yield, settlement)
    d_mod = modified_duration(bond, market_yield, settlement)
    bond_dv01 = dv01(bond, market_yield, settlement)
    conv = convexity(bond, market_yield, settlement)

    print("Risk measures:")
    print(f"  Macaulay duration:  {d_mac:.4f} years")
    print(f"  Modified duration:  {d_mod:.4f}")
    print(f"  DV01 (per bond):    {bond_dv01:,.4f}  (dollar price change per 1bp yield move)")
    print(f"  Convexity:          {conv:.4f}")
    print()

    # Apply a +100bp shock and compare the duration/convexity approximation
    # to a direct reprice, to show what the convexity term is correcting
    # for.
    shock = 0.01
    approx_pct_change = price_change_for_yield_shift(bond, market_yield, settlement, shock, order=2)
    exact_price = bond.dirty_price(market_yield + shock, settlement)
    exact_pct_change = (exact_price - dirty) / dirty

    print(f"+100bp shock scenario (yield -> {market_yield + shock:.4%}):")
    print(f"  Duration+convexity approx. % price change: {approx_pct_change:.4%}")
    print(f"  Exact reprice % change:                     {exact_pct_change:.4%}")
    print(f"  Approximation error:                        {abs(approx_pct_change - exact_pct_change):.6%}")


if __name__ == "__main__":
    main()
