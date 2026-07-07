"""Interest-rate risk measures: Macaulay duration, modified duration,
dollar duration / DV01 (PV01), and convexity.

All measures are computed **analytically** from the bond's cash-flow
schedule (closed-form weighted averages / derivatives of the pricing
formula in :mod:`bondkit.pricing`), not by finite-difference bumping.
Finite-difference cross-checks live in the test suite
(``tests/test_risk.py``) rather than in the library itself, so the
production code path is the exact analytical formula and the tests prove
it agrees with bump-and-reprice to high precision.

Definitions (Fabozzi Ch. 4, "Bond Price Volatility"):

* **Macaulay duration** ``D_mac``: the weighted-average time to receipt of
  a bond's cash flows, weights = each cash flow's share of total present
  value. Units: years.

      D_mac = sum(t_i * PV_i) / sum(PV_i) = sum(t_i * PV_i) / price

* **Modified duration** ``D_mod``: the (first-order, analytical)
  percentage price sensitivity to a change in yield, for periodic
  compounding at frequency ``m``:

      D_mod = D_mac / (1 + y/m)

  so that ``dP/dy = -D_mod * P`` and ``%ΔP ≈ -D_mod * Δy``.
* **Dollar duration / DV01 (PV01)**: the *dollar* price change for a
  1 basis point (0.0001) change in yield:

      DV01 = D_mod * P * 0.0001

  ("DV01" and "PV01" are used interchangeably in practice for this
  measure; bondkit exposes both names as aliases.)
* **Convexity**: the second-order term in the Taylor expansion of price
  in yield, capturing the curvature that duration (a linear/first-order
  measure) misses:

      Convexity = (1 / (P * (1+y/m)^2)) * sum(t_i * (t_i + 1/m) * PV_i)

  so that the second-order price-change approximation is

      %ΔP ≈ -D_mod * Δy + 0.5 * Convexity * Δy^2
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from bondkit.exceptions import ValidationError
from bondkit.pricing import discount_factor

if TYPE_CHECKING:
    from bondkit.bond import Bond

__all__ = [
    "macaulay_duration",
    "modified_duration",
    "dollar_duration",
    "dv01",
    "pv01",
    "convexity",
    "price_change_for_yield_shift",
]


def macaulay_duration(bond: Bond, yield_rate: float, settlement_date: date) -> float:
    """Macaulay duration in years: the present-value-weighted average
    time to receipt of ``bond``'s remaining cash flows, discounted at
    ``yield_rate``.

    ``D_mac = sum(t_i * PV_i) / sum(PV_i)``

    For a zero-coupon bond this collapses to exactly the time to
    maturity, since there is only one cash flow to weight.
    """
    freq = int(bond.frequency)
    flows = bond.cash_flows(settlement_date)
    if not flows:
        raise ValidationError("bond has no remaining cash flows to discount")

    weighted_sum = 0.0
    pv_sum = 0.0
    for cf in flows:
        df = discount_factor(yield_rate, freq, cf.t_years)
        pv = cf.amount * df
        weighted_sum += cf.t_years * pv
        pv_sum += pv

    if pv_sum <= 0:
        raise ValidationError("total present value is non-positive; cannot form a duration")
    return weighted_sum / pv_sum


def modified_duration(bond: Bond, yield_rate: float, settlement_date: date) -> float:
    """Modified duration: ``D_mac / (1 + y/frequency)``. The first-order
    percentage price sensitivity to a yield change: ``dP/dy = -D_mod * P``.
    """
    freq = int(bond.frequency)
    d_mac = macaulay_duration(bond, yield_rate, settlement_date)
    return d_mac / (1.0 + yield_rate / freq)


def dollar_duration(bond: Bond, yield_rate: float, settlement_date: date) -> float:
    """Dollar duration: ``D_mod * dirty_price``. The (approximate) dollar
    price change for a *1.00* (i.e. 100%, or "1 unit of yield") change in
    yield -- mostly used as the building block for :func:`dv01`, which
    scales it to a 1 basis point move.
    """
    from bondkit.pricing import price_from_yield

    price = price_from_yield(bond, yield_rate, settlement_date)
    d_mod = modified_duration(bond, yield_rate, settlement_date)
    return d_mod * price


def dv01(bond: Bond, yield_rate: float, settlement_date: date) -> float:
    """DV01 (Dollar Value of 01 / PV01): the dollar price change for a
    1 basis point (0.0001) change in yield.

    ``DV01 = dollar_duration * 0.0001 = modified_duration * price * 0.0001``

    Always returned as a positive number representing the *magnitude* of
    the price change (price falls when yield rises, by convention DV01
    quotes the absolute sensitivity).
    """
    return dollar_duration(bond, yield_rate, settlement_date) * 0.0001


# PV01 is the same quantity as DV01 under a different name in common
# practitioner usage; exposed as an explicit alias rather than leaving
# users to wonder whether the two differ in bondkit.
pv01 = dv01


def convexity(bond: Bond, yield_rate: float, settlement_date: date) -> float:
    """Convexity: the second derivative of price with respect to yield,
    normalized by price, capturing curvature that duration misses.

    ``Convexity = (1 / (P * (1+y/m)^2)) * sum(t_i * (t_i + 1/m) * PV_i)``

    Used with modified duration for a second-order price approximation:
    ``%ΔP ≈ -D_mod * Δy + 0.5 * Convexity * Δy^2`` (see
    :func:`price_change_for_yield_shift`).
    """
    from bondkit.pricing import price_from_yield

    freq = int(bond.frequency)
    price = price_from_yield(bond, yield_rate, settlement_date)
    if price <= 0:
        raise ValidationError("dirty price is non-positive; cannot form convexity")

    m_inv = 1.0 / freq
    base = 1.0 + yield_rate / freq
    total = 0.0
    for cf in bond.cash_flows(settlement_date):
        df = discount_factor(yield_rate, freq, cf.t_years)
        pv = cf.amount * df
        total += cf.t_years * (cf.t_years + m_inv) * pv

    return total / (price * base**2)


def price_change_for_yield_shift(
    bond: Bond,
    yield_rate: float,
    settlement_date: date,
    yield_shift: float,
    *,
    order: int = 2,
) -> float:
    """Approximate percentage price change for a given ``yield_shift``
    (a decimal, e.g. 0.0010 for +10bp), using the duration/convexity
    Taylor approximation:

    ``order=1``: ``%ΔP ≈ -modified_duration * yield_shift``
    ``order=2``: adds the convexity term, ``+ 0.5 * convexity *
    yield_shift**2``

    This is an *approximation* (exact only in the infinitesimal limit);
    for the exact price under a shifted yield, reprice directly with
    :meth:`bondkit.bond.Bond.dirty_price` at ``yield_rate + yield_shift``.
    The gap between this approximation and a direct reprice is precisely
    what the convexity term is correcting for, and is exercised in the
    test suite as the analytical-vs-finite-difference cross-check.

    Raises
    ------
    ValidationError
        If ``order`` is not 1 or 2.
    """
    if order not in (1, 2):
        raise ValidationError(f"order must be 1 or 2, got {order}")

    d_mod = modified_duration(bond, yield_rate, settlement_date)
    pct_change = -d_mod * yield_shift
    if order == 2:
        c = convexity(bond, yield_rate, settlement_date)
        pct_change += 0.5 * c * yield_shift**2
    return pct_change
