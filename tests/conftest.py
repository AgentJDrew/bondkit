"""Shared pytest fixtures for the bondkit test suite."""

from __future__ import annotations

from datetime import date

import pytest

from bondkit import Bond, DayCount, Frequency


@pytest.fixture
def textbook_bond() -> Bond:
    """The classic Fabozzi textbook example: a 20-year, 8% semiannual
    coupon bond, face value 100, issued exactly 20 years before maturity
    so that settling at issue leaves exactly 40 whole semiannual periods
    -- see ``tests/test_pricing.py::test_textbook_price_example`` for the
    independently hand-computed expected price at a 10% yield.
    """
    return Bond(
        face_value=100.0,
        coupon_rate=0.08,
        frequency=Frequency.SEMIANNUAL,
        issue_date=date(2000, 1, 1),
        maturity_date=date(2020, 1, 1),
        day_count=DayCount.THIRTY_360,
    )


@pytest.fixture
def par_bond() -> Bond:
    """A plain 5-year, 6% semiannual coupon bond, face 100 -- used for
    par-pricing, round-trip, and duration/convexity checks.
    """
    return Bond(
        face_value=100.0,
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        issue_date=date(2020, 1, 1),
        maturity_date=date(2025, 1, 1),
        day_count=DayCount.THIRTY_360,
    )


@pytest.fixture
def zero_coupon_bond() -> Bond:
    """A 10-year zero-coupon bond, face 100."""
    return Bond(
        face_value=100.0,
        coupon_rate=0.0,
        frequency=Frequency.SEMIANNUAL,
        issue_date=date(2020, 1, 1),
        maturity_date=date(2030, 1, 1),
        day_count=DayCount.THIRTY_360,
    )
