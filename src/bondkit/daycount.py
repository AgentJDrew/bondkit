"""Day-count conventions and year-fraction calculations.

A day-count convention answers two questions for a period ``[start, end]``:
how many days are counted, and what is the denominator ("days in a year")
used to turn that count into a fraction of a year. Both choices are pure
market convention -- there is no "natural" answer -- so getting the exact
rule right matters for reproducing quoted prices and accrued interest.

Conventions implemented here (see ``References`` below for the exact
definitions used):

* **30/360 (Bond Basis / "30U/360")** -- each month treated as having 30
  days, denominator 360. This is the classic US corporate/agency bond
  convention.
* **Actual/365 (Fixed)** -- actual calendar days in the numerator, a fixed
  denominator of 365 regardless of leap years.
* **Actual/360** -- actual calendar days in the numerator, denominator 360.
  Standard in money markets (T-bills, LIBOR/SOFR-linked instruments).
* **Actual/Actual (ISDA)** -- actual calendar days, but the denominator is
  the actual length of the calendar year(s) spanned (365 or 366), with the
  period split at each year boundary and weighted accordingly. This is the
  ISDA 2006 Definitions "Actual/Actual (ISDA)" rule and is used here (in
  preference to the ICMA/bond variant, which additionally requires a
  reference period length / coupon frequency as an input) because it can
  be computed from two dates alone, matching the ``year_fraction(start,
  end, convention)`` signature used throughout bondkit.

References
----------
Fabozzi, F. J., *Bond Markets, Analysis, and Strategies*, 9th ed., Ch. 3
("Yield Measures, Spot Rates, and Forward Rates") and Ch. 2 (accrued
interest / day-count conventions).
ISDA, *2006 ISDA Definitions*, Section 4.16 (day count fraction
definitions), for the Actual/Actual (ISDA), Actual/360, and Actual/365
(Fixed) rules.
"""

from __future__ import annotations

import calendar
import enum
from datetime import date

from bondkit.exceptions import ValidationError

__all__ = ["DayCount", "year_fraction", "days_between"]


class DayCount(enum.Enum):
    """Supported day-count conventions.

    The string ``value`` of each member is accepted anywhere a convention
    name is passed as a string (e.g. ``year_fraction(d1, d2, "ACT/360")``).
    """

    THIRTY_360 = "30/360"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT = "ACT/ACT"

    @classmethod
    def _missing_(cls, value: object) -> DayCount | None:
        # Allow case-insensitive / alias lookups, e.g. "act/365", "actual/360".
        if not isinstance(value, str):
            return None
        normalized = value.strip().upper().replace("ACTUAL", "ACT")
        aliases = {
            "30/360": cls.THIRTY_360,
            "ACT/365": cls.ACT_365F,
            "ACT/365F": cls.ACT_365F,
            "ACT/365(FIXED)": cls.ACT_365F,
            "ACT/360": cls.ACT_360,
            "ACT/ACT": cls.ACT_ACT,
            "ACT/ACT(ISDA)": cls.ACT_ACT,
        }
        return aliases.get(normalized)


def _is_leap(year: int) -> bool:
    return calendar.isleap(year)


def _days_in_year(year: int) -> int:
    return 366 if _is_leap(year) else 365


def days_between(start: date, end: date) -> int:
    """Actual number of calendar days between two dates (``end - start``).

    Negative if ``end`` precedes ``start``; this is intentional so callers
    can detect and raise on malformed periods rather than have the sign
    silently absorbed.
    """
    return (end - start).days


def _thirty_360(start: date, end: date) -> float:
    """30/360 Bond Basis (US, "30U/360"), per ISDA 2006 Definitions 4.16(f)
    without the NASD end-of-month exception (the plain bond-basis form
    used in Fabozzi Ch. 2).

    Rule: let (Y1, M1, D1) = start, (Y2, M2, D2) = end.
    1. If D1 == 31, set D1 = 30.
    2. If D2 == 31 and D1 == 30 (after step 1), set D2 = 30.
    Then days = 360*(Y2-Y1) + 30*(M2-M1) + (D2-D1), denominator = 360.
    """
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day

    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30

    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return days / 360.0


def _act_365f(start: date, end: date) -> float:
    """Actual/365 (Fixed): actual days / 365, always -- leap years do not
    change the denominator (this is what distinguishes it from ACT/ACT).
    """
    return days_between(start, end) / 365.0


def _act_360(start: date, end: date) -> float:
    """Actual/360: actual days / 360. Standard money-market convention."""
    return days_between(start, end) / 360.0


def _act_act_isda(start: date, end: date) -> float:
    """Actual/Actual (ISDA): split the period at each calendar-year
    boundary and weight each piece by the actual length of that calendar
    year (365 or 366).

    year_fraction = sum over spanned years y of
        (actual days of [start, end] falling in year y) / days_in_year(y)

    Each "day in year y" is counted by using the *exclusive* upper
    boundary Jan 1 of the following year (rather than the inclusive
    Dec 31), since a half-open day-count convention (each calendar day
    counted once, spanning [start, start+1)) is what makes a full
    calendar year sum to exactly ``days_in_year(y) / days_in_year(y) ==
    1.0`` -- using the inclusive Dec 31 boundary would undercount the
    final day of the year by one.
    """
    if end < start:
        # Symmetric definition: negate the (positive) fraction of the
        # reversed period rather than duplicating the loop logic.
        return -_act_act_isda(end, start)
    if start == end:
        return 0.0

    total = 0.0
    cursor = start
    while cursor.year < end.year:
        next_year_start = date(cursor.year + 1, 1, 1)
        boundary = min(next_year_start, end)
        segment_days = days_between(cursor, boundary)
        total += segment_days / _days_in_year(cursor.year)
        cursor = next_year_start
    total += days_between(cursor, end) / _days_in_year(cursor.year)
    return total


_DISPATCH = {
    DayCount.THIRTY_360: _thirty_360,
    DayCount.ACT_365F: _act_365f,
    DayCount.ACT_360: _act_360,
    DayCount.ACT_ACT: _act_act_isda,
}


def year_fraction(start: date, end: date, convention: DayCount | str) -> float:
    """Compute the year fraction between ``start`` and ``end`` under a
    given day-count convention.

    Parameters
    ----------
    start, end:
        Period boundary dates. ``end`` is typically on or after ``start``;
        a reversed period is supported and returns the negated fraction
        (useful for signed accrual calculations) except that a *negative*
        30/360 period is computed directly by the same formula (it is
        already antisymmetric) rather than special-cased.
    convention:
        A :class:`DayCount` member, or a string accepted by
        ``DayCount(value)`` (e.g. ``"30/360"``, ``"ACT/360"``,
        ``"ACT/365F"``, ``"ACT/ACT"``, case-insensitive, "ACTUAL" accepted
        as an alias for "ACT").

    Returns
    -------
    float
        The elapsed time as a fraction of a year under the chosen
        convention. Roughly in ``[0, 1]`` for a single coupon period, but
        not bounded in general (e.g. a multi-year span).

    Raises
    ------
    ValidationError
        If ``convention`` is not a recognized :class:`DayCount` value.
    """
    if isinstance(convention, str):
        try:
            convention = DayCount(convention)
        except ValueError as exc:
            raise ValidationError(
                f"Unknown day-count convention {convention!r}. Expected one "
                f"of {[m.value for m in DayCount]}."
            ) from exc
    elif not isinstance(convention, DayCount):
        raise ValidationError(
            f"convention must be a DayCount or str, got {type(convention).__name__}"
        )

    return _DISPATCH[convention](start, end)
