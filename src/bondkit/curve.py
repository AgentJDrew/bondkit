"""Yield curve bootstrapping: zero (spot) rates, discount factors, and
implied forward rates from a set of coupon-bond (or par-yield) prices.

**Interpolation choice (stated explicitly, per Fabozzi Ch. 5, "The
Structure of Interest Rates"): bondkit interpolates linearly on
*zero-coupon (spot) rates* at intermediate maturities**, not log-linearly
on discount factors. Concretely, when the bootstrap needs the discount
factor at a maturity between two already-bootstrapped curve nodes, it
linearly interpolates the *zero rate* at that maturity from the
neighboring node zero rates, then converts that rate to a discount factor
via the same periodic-compounding formula used everywhere else in
bondkit (:func:`bondkit.pricing.discount_factor`). This keeps a single
discounting convention (periodic compounding at a stated frequency)
consistent across :mod:`bondkit.bond`, :mod:`bondkit.pricing`, and
:mod:`bondkit.curve`, at the cost of the (well-known, and here explicitly
accepted) small-arbitrage / non-smooth-forward-rate artifacts that
linear-on-zero-rates interpolation is understood to produce.

The bootstrap itself is the standard iterative procedure: given
instruments sorted by maturity, solve each successive instrument's own
zero rate given the already-known (bootstrapped, or interpolated from
already-known) rates for its earlier cash flows -- Fabozzi Ch. 5,
"Bootstrapping".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING

from scipy.optimize import brentq

from bondkit.daycount import DayCount, year_fraction
from bondkit.exceptions import ConvergenceError, ValidationError
from bondkit.pricing import discount_factor
from bondkit.schedule import Frequency, build_periods

if TYPE_CHECKING:
    from bondkit.bond import Bond

__all__ = ["CurveInstrument", "YieldCurve"]


@dataclass(frozen=True, slots=True)
class CurveInstrument:
    """One bootstrapping input instrument: a coupon-bearing (or zero-
    coupon, via ``coupon_rate=0.0``) bond quoted at a known clean price,
    used to bootstrap the zero-coupon curve out to its maturity.

    A par-yield instrument is simply one whose ``price`` equals
    ``face_value`` (100.0, conventionally) -- there is no separate "par
    yield" input type because a par bond is just a coupon bond priced at
    par, and the bootstrap treats all instruments identically via their
    (price, cash flows) pair.
    """

    maturity_date: date
    coupon_rate: float
    price: float
    face_value: float = 100.0
    frequency: Frequency = Frequency.SEMIANNUAL


@dataclass
class YieldCurve:
    """A bootstrapped zero-coupon (spot rate) curve.

    Attributes
    ----------
    valuation_date:
        The settlement/as-of date the curve is anchored to (``t=0``).
    day_count:
        Day-count convention used to convert calendar dates to year
        fractions (``t_years``) for every rate/discount-factor query.
    node_t_years, node_zero_rates:
        Parallel arrays of bootstrapped curve nodes: year-fraction from
        ``valuation_date`` and the corresponding periodic-compounding
        zero rate, in ascending maturity order. Populated by
        :meth:`bootstrap`; treat as read-only after construction.
    compounding_frequency:
        The compounding frequency (payments/year) that
        ``node_zero_rates`` and every rate returned by this curve are
        quoted under -- periodic compounding at this frequency is used
        consistently for discount factors, exactly as in
        :mod:`bondkit.pricing`.
    """

    valuation_date: date
    day_count: DayCount = DayCount.ACT_365F
    compounding_frequency: int = 2
    node_t_years: list[float] = field(default_factory=list)
    node_zero_rates: list[float] = field(default_factory=list)

    def t_years(self, d: date) -> float:
        """Convert a calendar date to the curve's own ``t_years`` (year
        fraction from ``valuation_date``, under this curve's day-count
        convention) -- the public counterpart to :meth:`discount_factor_on`
        for callers that need the raw time coordinate itself (e.g. to
        plot :meth:`zero_rate` at a set of calendar dates), rather than a
        discount factor.
        """
        return year_fraction(self.valuation_date, d, self.day_count)

    # Internal alias kept for brevity at call sites within this module.
    _t_years = t_years

    def zero_rate(self, t_years: float) -> float:
        """Zero (spot) rate at ``t_years`` from the valuation date,
        linearly interpolated between bootstrapped nodes (flat-extrapolated
        beyond the first/last node -- i.e. clamped to the nearest node's
        rate for maturities outside the bootstrapped range).

        Raises
        ------
        ValidationError
            If the curve has no bootstrapped nodes yet, or ``t_years`` < 0.
        """
        if not self.node_t_years:
            raise ValidationError("curve has no bootstrapped nodes; call bootstrap() first")
        if t_years < 0:
            raise ValidationError(f"t_years must be >= 0, got {t_years}")

        nodes_t = self.node_t_years
        nodes_r = self.node_zero_rates

        if t_years <= nodes_t[0]:
            return nodes_r[0]
        if t_years >= nodes_t[-1]:
            return nodes_r[-1]

        # Linear interpolation on the zero rate between the bracketing nodes.
        for i in range(1, len(nodes_t)):
            if t_years <= nodes_t[i]:
                t0, t1 = nodes_t[i - 1], nodes_t[i]
                r0, r1 = nodes_r[i - 1], nodes_r[i]
                weight = (t_years - t0) / (t1 - t0)
                return r0 + weight * (r1 - r0)

        raise AssertionError("unreachable: t_years bracket search exhausted nodes")  # pragma: no cover

    def discount_factor(self, t_years: float) -> float:
        """Discount factor at ``t_years``, from the interpolated zero
        rate via periodic compounding at ``compounding_frequency``.
        """
        r = self.zero_rate(t_years)
        return discount_factor(r, self.compounding_frequency, t_years)

    def discount_factor_on(self, d: date) -> float:
        """Discount factor for calendar date ``d`` (converts to
        ``t_years`` via the curve's day-count convention, then calls
        :meth:`discount_factor`).
        """
        return self.discount_factor(self._t_years(d))

    def forward_rate(self, t1_years: float, t2_years: float) -> float:
        """The periodic-compounding forward rate implied by the curve for
        the period ``[t1_years, t2_years]`` (``t2 > t1``): the rate that
        makes investing from ``t1`` to ``t2`` at the forward rate
        equivalent to the ratio of discount factors, i.e.

            DF(t1) / DF(t2) = (1 + f/m) ** (m * (t2 - t1))

        solved for ``f``:

            f = m * ( (DF(t1)/DF(t2)) ** (1/(m*(t2-t1))) - 1 )

        where ``m = compounding_frequency``. This is the standard
        no-arbitrage forward-rate relationship (Fabozzi Ch. 5).

        Raises
        ------
        ValidationError
            If ``t2_years <= t1_years``.
        """
        if t2_years <= t1_years:
            raise ValidationError(
                f"t2_years ({t2_years}) must be > t1_years ({t1_years})"
            )
        m = self.compounding_frequency
        df1 = self.discount_factor(t1_years)
        df2 = self.discount_factor(t2_years)
        ratio = df1 / df2
        return float(m * (ratio ** (1.0 / (m * (t2_years - t1_years))) - 1.0))

    def price_bond(self, bond: Bond, settlement_date: date | None = None) -> float:
        """Price ``bond`` off this curve: discount each of its remaining
        cash flows at the curve's own discount factor for that cash
        flow's date, rather than a single flat yield.

        ``price = sum(cf.amount * curve.discount_factor_on(cf.date) for
        cf in bond.cash_flows(settlement_date))``

        Parameters
        ----------
        settlement_date:
            Defaults to the curve's ``valuation_date`` if not given --
            the natural choice since the curve's discount factors are
            already anchored (``t=0``) there.
        """
        settle = settlement_date if settlement_date is not None else self.valuation_date
        total = 0.0
        for cf in bond.cash_flows(settle):
            total += cf.amount * self.discount_factor_on(cf.date)
        return total

    # -- Bootstrapping ---------------------------------------------------

    def bootstrap(self, instruments: list[CurveInstrument]) -> YieldCurve:
        """Bootstrap zero rates from ``instruments`` (sorted internally
        by maturity) and populate ``node_t_years`` / ``node_zero_rates``
        in place. Returns ``self`` for chaining.

        For each instrument, in ascending maturity order: build its cash
        flows from ``valuation_date`` to maturity, discount every cash
        flow *before* the final one using the curve *as already
        bootstrapped so far* (via :meth:`zero_rate` interpolation across
        already-solved nodes), then solve (via Brent's method) for the
        single zero rate at this instrument's maturity that makes the
        final discounted cash flow (its own final coupon + face value,
        discounted at the unknown rate) reconcile the total to
        ``instrument.price``. That solved rate becomes the next curve
        node, and the process repeats for the next-longest instrument.

        This is exact for the classic case, and reduces to the textbook
        one-line solution for a single zero-coupon instrument or a
        single-cash-flow-remaining coupon bond (see
        ``tests/test_curve.py``).

        **Interior coupons beyond the last known node:** when an
        instrument's own coupon schedule is finer than the instrument
        grid (e.g. a semiannual-paying 2y instrument bootstrapped right
        after a 1y instrument has only fixed the t=1.0 node, leaving the
        instrument's own t=1.5 coupon date without a node yet), that
        interior cash flow is discounted using linear-on-zero-rate
        interpolation between the last known node and the *candidate*
        rate currently being tested by the root-finder for this
        instrument's own (not-yet-final) node. This keeps the root-find
        self-consistent: the discount factor used for every interior cash
        flow during the solve is exactly the one the finished curve will
        report via :meth:`zero_rate` once this instrument's node is
        appended, so the solved rate reprices the instrument exactly (to
        solver tolerance) rather than leaving a residual from having used
        a flat-extrapolated placeholder rate during the solve.

        Raises
        ------
        ValidationError
            If ``instruments`` is empty, or any instrument's maturity is
            not after ``valuation_date``.
        ConvergenceError
            If the per-instrument root-find fails to converge.
        """
        if not instruments:
            raise ValidationError("instruments must be non-empty")

        ordered = sorted(instruments, key=lambda inst: inst.maturity_date)

        self.node_t_years = []
        self.node_zero_rates = []

        for inst in ordered:
            if inst.maturity_date <= self.valuation_date:
                raise ValidationError(
                    f"instrument maturity_date ({inst.maturity_date}) must be "
                    f"after valuation_date ({self.valuation_date})"
                )

            periods = build_periods(self.valuation_date, inst.maturity_date, inst.frequency)
            coupon = inst.face_value * inst.coupon_rate / int(inst.frequency)
            final_t = self._t_years(inst.maturity_date)

            # Interior cash-flow times (all coupon dates strictly before
            # this instrument's own maturity). A zero-coupon instrument
            # (coupon == 0) has none worth discounting.
            interior_t = [self._t_years(p.end) for p in periods[:-1]] if coupon != 0.0 else []

            last_known_t = self.node_t_years[-1] if self.node_t_years else None

            def objective(
                rate: float,
                _interior_t: list[float] = interior_t,
                _last_known_t: float | None = last_known_t,
                _final_t: float = final_t,
                _coupon: float = coupon,
                _face_value: float = inst.face_value,
                _price: float = inst.price,
            ) -> float:
                pv = 0.0
                for t in _interior_t:
                    df = self._trial_discount_factor(t, _last_known_t, _final_t, rate)
                    pv += _coupon * df
                final_df = discount_factor(rate, self.compounding_frequency, _final_t)
                pv += (_coupon + _face_value) * final_df
                return pv - _price

            lo, hi = -0.9999 * self.compounding_frequency, 10.0
            try:
                rate = float(brentq(objective, lo, hi, xtol=1e-12, maxiter=200))
            except (ValueError, RuntimeError) as exc:
                raise ConvergenceError(
                    f"bootstrap failed to solve zero rate for instrument "
                    f"maturing {inst.maturity_date}: {exc}"
                ) from exc

            self.node_t_years.append(final_t)
            self.node_zero_rates.append(rate)

        return self

    def _trial_discount_factor(
        self, t_years: float, last_known_t: float | None, trial_t: float, trial_rate: float
    ) -> float:
        """Discount factor at ``t_years`` for use *inside* the
        bootstrap's root-find objective, where ``trial_rate`` at
        ``trial_t`` is a candidate for the node not yet committed to the
        curve.

        * If ``t_years`` falls within (or before) the already-committed
          nodes, defer to :meth:`zero_rate` / :meth:`discount_factor`
          exactly as the finished curve would report.
        * If ``t_years`` falls beyond the last committed node (between it
          and ``trial_t``), linearly interpolate the zero rate between
          ``last_known_t``/its rate and ``trial_t``/``trial_rate`` --
          i.e. exactly the interpolation :meth:`zero_rate` will perform
          once ``trial_rate`` is committed as the next node.
        * If there is no committed node yet (``last_known_t is None`` --
          this is the first, shortest instrument), every interior point
          must be interpolated between ``t=0`` (discount factor 1 by
          definition) and ``trial_t``/``trial_rate``.
        """
        if last_known_t is not None and t_years <= last_known_t:
            return self.discount_factor(t_years)

        if last_known_t is None:
            t0, r0 = 0.0, trial_rate
        else:
            t0, r0 = last_known_t, self.node_zero_rates[-1]

        if trial_t == t0:
            r = trial_rate
        else:
            weight = (t_years - t0) / (trial_t - t0)
            r = r0 + weight * (trial_rate - r0)
        return discount_factor(r, self.compounding_frequency, t_years)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"YieldCurve(valuation_date={self.valuation_date}, "
            f"nodes={len(self.node_t_years)}, "
            f"day_count={self.day_count.value})"
        )
