"""The fixed-coupon Bond instrument: cash-flow schedule, accrued interest,
and present-value pricing from a periodic discount rate.

Notation and conventions follow Fabozzi, *Bond Markets, Analysis, and
Strategies*, 9th ed., Ch. 2-3:

* ``face_value`` (a.k.a. par / principal) is repaid at maturity.
* ``coupon_rate`` is the *annual* nominal coupon rate; each coupon payment
  is ``face_value * coupon_rate / frequency``.
* Settlement occurs strictly between two coupon dates (or at/after issue
  and before the first coupon, for a bond priced shortly after issuance);
  the price is quoted for a trade that settles on ``settlement_date``.
* **Dirty price** = present value of all remaining cash flows as of
  settlement. **Clean price** = dirty price minus accrued interest. Clean
  price is what is quoted in the market; dirty price (a.k.a. "full" or
  "invoice" price) is what actually changes hands.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from bondkit.daycount import DayCount, year_fraction
from bondkit.exceptions import ValidationError
from bondkit.schedule import CouponPeriod, Frequency, build_periods

__all__ = ["CashFlow", "Bond"]


@dataclass(frozen=True, slots=True)
class CashFlow:
    """A single future cash flow as seen from settlement.

    Attributes
    ----------
    date:
        Calendar date the cash flow is paid.
    amount:
        Cash amount paid on ``date`` (coupon, or coupon + redemption of
        face value for the final cash flow).
    t_years:
        Time from settlement to ``date``, in years, measured under the
        bond's day-count convention. Used directly as the discounting
        exponent in present-value calculations.
    """

    date: date
    amount: float
    t_years: float


class Bond:
    """A plain-vanilla fixed-coupon bond: fixed annual coupon rate paid at
    a fixed frequency, bullet (single) redemption of face value at
    maturity. No calls, puts, sinking funds, or floating-rate features.

    Parameters
    ----------
    face_value:
        Principal / redemption value, must be > 0. Coupons and price are
        expressed as currency amounts on this face (pass ``face_value=100``
        to work in the conventional "price per 100 of par" quoting
        convention used throughout fixed income).
    coupon_rate:
        Annual nominal coupon rate as a decimal (0.05 = 5%). May be 0.0
        for a zero-coupon bond. Must be >= 0.
    frequency:
        Coupon payments per year -- a :class:`~bondkit.schedule.Frequency`
        member (or the equivalent int: 1, 2, or 4).
    issue_date, maturity_date:
        Bond issue and maturity dates. ``maturity_date`` must be strictly
        after ``issue_date``.
    day_count:
        Day-count convention (:class:`~bondkit.daycount.DayCount` or its
        string value) used both for accrued-interest calculations and for
        computing each cash flow's discounting time ``t_years``.

    Notes
    -----
    A zero-coupon bond is represented as ``coupon_rate=0.0`` with any
    ``frequency`` (frequency is irrelevant when there are no coupons --
    conventionally semiannual compounding, i.e. ``frequency=2``, is used
    for its yield so it is comparable to coupon bonds of the same market).
    Its single cash flow is the face value at maturity.
    """

    def __init__(
        self,
        face_value: float,
        coupon_rate: float,
        frequency: Frequency | int,
        issue_date: date,
        maturity_date: date,
        day_count: DayCount | str = DayCount.THIRTY_360,
    ) -> None:
        if face_value <= 0:
            raise ValidationError(f"face_value must be > 0, got {face_value}")
        if coupon_rate < 0:
            raise ValidationError(f"coupon_rate must be >= 0, got {coupon_rate}")
        if maturity_date <= issue_date:
            raise ValidationError(
                f"maturity_date ({maturity_date}) must be strictly after "
                f"issue_date ({issue_date})"
            )

        try:
            frequency = Frequency(int(frequency))
        except ValueError as exc:
            raise ValidationError(
                f"frequency must be one of {[int(f) for f in Frequency]} "
                f"(payments per year), got {frequency!r}"
            ) from exc

        if isinstance(day_count, str):
            try:
                day_count = DayCount(day_count)
            except ValueError as exc:
                raise ValidationError(
                    f"Unknown day-count convention {day_count!r}. Expected "
                    f"one of {[m.value for m in DayCount]}."
                ) from exc
        elif not isinstance(day_count, DayCount):
            raise ValidationError(
                f"day_count must be a DayCount or str, got {type(day_count).__name__}"
            )

        self.face_value = float(face_value)
        self.coupon_rate = float(coupon_rate)
        self.frequency = frequency
        self.issue_date = issue_date
        self.maturity_date = maturity_date
        self.day_count = day_count

        self._periods: list[CouponPeriod] = build_periods(
            issue_date, maturity_date, frequency
        )

    # -- Basic derived quantities -------------------------------------

    @property
    def coupon_payment(self) -> float:
        """Cash coupon paid on each coupon date (0.0 for a zero-coupon
        bond): ``face_value * coupon_rate / frequency``.
        """
        return self.face_value * self.coupon_rate / int(self.frequency)

    @property
    def periods(self) -> list[CouponPeriod]:
        """The full accrual-period schedule from issue to maturity."""
        return list(self._periods)

    def _period_containing(self, settlement_date: date) -> CouponPeriod:
        """Return the accrual period whose ``(start, end]`` interval
        contains ``settlement_date`` -- i.e. the current coupon period as
        of settlement, used for both accrued interest and cash-flow
        filtering.
        """
        for period in self._periods:
            if period.start < settlement_date <= period.end:
                return period
        # settlement on or before issue_date: the first period is current.
        if settlement_date <= self.issue_date:
            return self._periods[0]
        raise ValidationError(
            f"settlement_date ({settlement_date}) is on or after the "
            f"bond's maturity_date ({self.maturity_date}); nothing left "
            f"to settle."
        )

    def accrued_interest(self, settlement_date: date) -> float:
        """Accrued interest owed to the seller as of ``settlement_date``:
        the coupon-period fraction elapsed since the last coupon date (or
        issue date, for the first period), times the full coupon payment.

        ``accrued = coupon_payment * year_fraction(period_start,
        settlement_date, day_count) / year_fraction(period_start,
        period_end, day_count)``

        This ratio form (elapsed / full-period length, both measured
        under the *same* day-count convention) is the standard simple
        accrued-interest calculation (Fabozzi Ch. 2) and is exact for
        30/360; for actual-day conventions it is the conventional
        practitioner formula (actual days elapsed / actual days in
        period) applied through ``year_fraction`` so a single code path
        serves every convention consistently.

        Returns 0.0 for a zero-coupon bond (no coupon to accrue).

        Raises
        ------
        ValidationError
            If ``settlement_date`` is before issue or on/after maturity.
        """
        if settlement_date < self.issue_date:
            raise ValidationError(
                f"settlement_date ({settlement_date}) is before "
                f"issue_date ({self.issue_date})"
            )
        if self.coupon_payment == 0.0:
            return 0.0

        period = self._period_containing(settlement_date)
        full = year_fraction(period.start, period.end, self.day_count)
        elapsed = year_fraction(period.start, settlement_date, self.day_count)
        if full <= 0:
            return 0.0
        return self.coupon_payment * (elapsed / full)

    def cash_flows(self, settlement_date: date) -> list[CashFlow]:
        """All *nonzero* cash flows strictly after ``settlement_date``,
        each with its discounting time ``t_years`` from settlement
        measured under the bond's day-count convention.

        The final cash flow includes the face value redemption in
        addition to that period's coupon. For a zero-coupon bond
        (``coupon_rate == 0.0``), every intermediate period would
        otherwise contribute a no-op ``amount=0.0`` entry; those are
        filtered out so the returned list always represents cash that
        actually changes hands (the single face-value redemption, for a
        zero-coupon bond) rather than the full internal accrual-period
        schedule, which remains available via :attr:`periods` for callers
        that need period boundaries rather than payments.

        Raises
        ------
        ValidationError
            If ``settlement_date`` is on or after ``maturity_date``.
        """
        if settlement_date >= self.maturity_date:
            raise ValidationError(
                f"settlement_date ({settlement_date}) must be strictly "
                f"before maturity_date ({self.maturity_date})"
            )

        coupon = self.coupon_payment
        flows: list[CashFlow] = []
        for period in self._periods:
            if period.end <= settlement_date:
                continue
            amount = coupon
            if period.end == self.maturity_date:
                amount += self.face_value
            if amount == 0.0:
                continue
            t_years = year_fraction(settlement_date, period.end, self.day_count)
            flows.append(CashFlow(date=period.end, amount=amount, t_years=t_years))
        return flows

    # -- Pricing (delegates the yield-based PV math to `pricing.py`) --

    def dirty_price(self, yield_rate: float, settlement_date: date) -> float:
        """Present value of all remaining cash flows as of
        ``settlement_date``, discounted at the periodic-compounding yield
        ``yield_rate`` (annualized, compounded ``frequency`` times per
        year). See :func:`bondkit.pricing.price_from_yield`.
        """
        from bondkit.pricing import price_from_yield  # local import: avoid cycle

        return price_from_yield(self, yield_rate, settlement_date)

    def clean_price(self, yield_rate: float, settlement_date: date) -> float:
        """``dirty_price - accrued_interest``: the quoted market price."""
        return self.dirty_price(yield_rate, settlement_date) - self.accrued_interest(
            settlement_date
        )

    def current_yield(self, clean_price: float) -> float:
        """Current yield: ``annual coupon cash / clean_price``. A crude
        income-only yield measure (ignores time value, redemption gain/
        loss, and reinvestment) -- see Fabozzi Ch. 3 for its limitations
        relative to yield-to-maturity.

        Returns 0.0 for a zero-coupon bond.
        """
        if clean_price <= 0:
            raise ValidationError(f"clean_price must be > 0, got {clean_price}")
        annual_coupon = self.coupon_payment * int(self.frequency)
        return annual_coupon / clean_price

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Bond(face_value={self.face_value}, coupon_rate={self.coupon_rate}, "
            f"frequency={self.frequency.name}, issue_date={self.issue_date}, "
            f"maturity_date={self.maturity_date}, day_count={self.day_count.value})"
        )
