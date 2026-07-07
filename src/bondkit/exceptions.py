"""Exception types raised by bondkit for invalid inputs or numerical failures.

Keeping a small, specific exception hierarchy (rather than raising bare
``ValueError`` everywhere) lets callers catch precisely what they expect
while everything still chains from :class:`BondKitError` for a catch-all.
"""

from __future__ import annotations


class BondKitError(Exception):
    """Base class for all bondkit exceptions."""


class ValidationError(BondKitError):
    """Raised when instrument or input parameters fail validation.

    Examples: negative face value, non-positive coupon frequency, a
    maturity date on or before the settlement/issue date, an unknown
    day-count convention name.
    """


class ConvergenceError(BondKitError):
    """Raised when a root-finding routine (e.g. the yield-to-maturity
    solver or curve bootstrap) fails to converge within its iteration
    budget or tolerance.
    """
