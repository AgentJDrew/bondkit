"""bondkit: a typed, tested fixed-income analytics library.

Public API surface -- the pieces documented in the README are re-exported
here so ``import bondkit`` (or ``from bondkit import Bond, ...``) covers
the common workflow: build a bond, price it from a yield, solve for
yield-to-maturity, and compute risk measures; or bootstrap a zero curve
and price a bond off it.
"""

from bondkit.bond import Bond, CashFlow
from bondkit.curve import CurveInstrument, YieldCurve
from bondkit.daycount import DayCount, year_fraction
from bondkit.exceptions import BondKitError, ConvergenceError, ValidationError
from bondkit.pricing import discount_factor, price_from_yield, yield_to_maturity
from bondkit.risk import (
    convexity,
    dollar_duration,
    dv01,
    macaulay_duration,
    modified_duration,
    price_change_for_yield_shift,
    pv01,
)
from bondkit.schedule import CouponPeriod, Frequency, build_periods, generate_coupon_dates

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # bond.py
    "Bond",
    "CashFlow",
    # curve.py
    "CurveInstrument",
    "YieldCurve",
    # daycount.py
    "DayCount",
    "year_fraction",
    # exceptions.py
    "BondKitError",
    "ValidationError",
    "ConvergenceError",
    # pricing.py
    "discount_factor",
    "price_from_yield",
    "yield_to_maturity",
    # risk.py
    "macaulay_duration",
    "modified_duration",
    "dollar_duration",
    "dv01",
    "pv01",
    "convexity",
    "price_change_for_yield_shift",
    # schedule.py
    "Frequency",
    "CouponPeriod",
    "generate_coupon_dates",
    "build_periods",
]
