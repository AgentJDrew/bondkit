"""Present-value pricing from a yield, and the yield-to-maturity solver.

Discounting convention: cash flows are discounted using periodic
compounding at the bond's coupon frequency, i.e. a cash flow ``t_years``
from settlement is discounted by

    (1 + yield_rate / frequency) ** (-frequency * t_years)

which is the standard "bond-equivalent yield" / street convention
discount factor (Fabozzi Ch. 3, "Traditional Yield Measures"). For a
whole number of periods this reduces to the familiar
``(1 + y/freq) ** (-n)``; using ``t_years`` (via ``year_fraction``)
instead of an integer period count is what lets the same formula price a
bond between coupon dates (i.e. for any settlement date), including a
short first ("stub") period.
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from scipy.optimize import brentq

from bondkit.exceptions import ConvergenceError, ValidationError

if TYPE_CHECKING:
    from bondkit.bond import Bond

__all__ = ["price_from_yield", "yield_to_maturity", "discount_factor"]


def discount_factor(yield_rate: float, frequency: int, t_years: float) -> float:
    """Discount factor for a cash flow ``t_years`` away, at periodic-
    compounding annual yield ``yield_rate`` compounded ``frequency`` times
    per year: ``(1 + yield_rate/frequency) ** (-frequency * t_years)``.

    Raises
    ------
    ValidationError
        If ``1 + yield_rate/frequency <= 0`` (a yield so negative the
        compounding base is non-positive -- not economically meaningful
        and would require complex arithmetic).
    """
    base = 1.0 + yield_rate / frequency
    if base <= 0:
        raise ValidationError(
            f"1 + yield_rate/frequency = {base} <= 0; yield_rate={yield_rate} "
            f"is not valid for periodic compounding at frequency={frequency}"
        )
    return float(base ** (-frequency * t_years))


def price_from_yield(bond: Bond, yield_rate: float, settlement_date: date) -> float:
    """Dirty price: present value of ``bond``'s remaining cash flows as of
    ``settlement_date``, discounted at periodic-compounding yield
    ``yield_rate``.

    ``dirty_price = sum(cf.amount * discount_factor(yield_rate, frequency,
    cf.t_years) for cf in bond.cash_flows(settlement_date))``
    """
    freq = int(bond.frequency)
    total = 0.0
    for cf in bond.cash_flows(settlement_date):
        total += cf.amount * discount_factor(yield_rate, freq, cf.t_years)
    return total


def yield_to_maturity(
    bond: Bond,
    price: float,
    settlement_date: date,
    *,
    use_dirty_price: bool = True,
    initial_guess: float = 0.05,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Solve for the periodic-compounding yield that reprices ``bond`` to
    ``price`` as of ``settlement_date``.

    Uses Newton's method first (fast, quadratic convergence near the
    root, and the analytical derivative -- modified duration times price,
    see :mod:`bondkit.risk` -- is cheap to evaluate). If Newton fails to
    converge, stalls, or steps into an invalid yield domain (see
    :func:`discount_factor`), falls back to Brent's method (bracketed,
    guaranteed convergence for a continuous function with a sign change)
    on a wide bracket. This mirrors standard numerical practice: Newton
    for speed, a bracketing method as a robust fallback (Fabozzi Ch. 3
    describes YTM as solved "by trial and error / iteration"; Newton +
    bracketing is the standard modern realization of that iteration).

    Parameters
    ----------
    price:
        Target price to match. Interpreted as a **dirty** price by
        default (``use_dirty_price=True``); pass ``use_dirty_price=False``
        to treat ``price`` as a **clean** (quoted) price, in which case
        accrued interest as of ``settlement_date`` is added internally
        before solving.
    initial_guess:
        Starting yield for Newton's method (as a decimal, e.g. 0.05).
    tol:
        Convergence tolerance on price error (same units as ``price``,
        e.g. currency per 100 face).
    max_iter:
        Maximum iterations for each of the Newton and Brent phases.

    Returns
    -------
    float
        The periodic-compounding annual yield, as a decimal.

    Raises
    ------
    ValidationError
        If ``price`` is not positive.
    ConvergenceError
        If neither Newton's method nor the Brent fallback converges.
    """
    if price <= 0:
        raise ValidationError(f"price must be > 0, got {price}")

    target_dirty = price if use_dirty_price else price + bond.accrued_interest(
        settlement_date
    )

    def error(y: float) -> float:
        return price_from_yield(bond, y, settlement_date) - target_dirty

    # --- Phase 1: Newton's method using the analytical derivative -----
    # d(price)/d(yield) = -frequency * modified_duration * price  (see
    # bondkit.risk); rather than re-deriving that here, compute d(PV)/dy
    # directly from the cash-flow sum, which is algebraically identical
    # and keeps pricing.py free of a risk.py import.
    freq = int(bond.frequency)

    def price_and_derivative(y: float) -> tuple[float, float]:
        p = 0.0
        dp = 0.0
        for cf in bond.cash_flows(settlement_date):
            df = discount_factor(y, freq, cf.t_years)
            p += cf.amount * df
            dp += cf.amount * (-cf.t_years) * df / (1.0 + y / freq)
        return p, dp

    y = initial_guess
    converged = False
    try:
        for _ in range(max_iter):
            p, dp = price_and_derivative(y)
            err = p - target_dirty
            if abs(err) < tol:
                converged = True
                break
            if dp == 0:
                break
            step = err / dp
            y_next = y - step
            # Guard against stepping into an invalid compounding domain.
            if 1.0 + y_next / freq <= 1e-8:
                break
            y = y_next
        else:
            converged = abs(error(y)) < tol
    except ValidationError:
        converged = False

    if converged:
        return y

    # --- Phase 2: Brent's method on a wide bracket ---------------------
    lo: float = -0.9999 * freq  # yields in (-99.99%, 1000%) per period base
    hi: float = 10.0
    f_lo: float | None
    f_hi: float | None
    try:
        f_lo, f_hi = error(lo), error(hi)
    except ValidationError:
        f_lo = f_hi = None

    if f_lo is None or f_hi is None or f_lo * f_hi > 0:
        # Expand/search for a bracket with a sign change before giving up.
        found = False
        candidates = [-0.5, -0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
        prev_x: float | None = None
        prev_f: float | None = None
        for x in candidates:
            try:
                fx = error(x)
            except ValidationError:
                continue
            if prev_x is not None and prev_f is not None and prev_f * fx < 0:
                lo, hi = prev_x, x
                found = True
                break
            prev_x, prev_f = x, fx
        if not found:
            raise ConvergenceError(
                f"yield_to_maturity failed to converge for bond={bond!r}, "
                f"price={price}, settlement_date={settlement_date}: Newton's "
                f"method did not converge and no sign-changing bracket was "
                f"found for Brent's method."
            )

    try:
        y = float(brentq(error, lo, hi, xtol=tol, maxiter=max_iter))
    except (ValueError, RuntimeError) as exc:
        raise ConvergenceError(
            f"yield_to_maturity failed to converge for bond={bond!r}, "
            f"price={price}, settlement_date={settlement_date}: {exc}"
        ) from exc

    return y
