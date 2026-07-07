"""Smoke test for the optional Streamlit dashboard (``app/dashboard.py``).

Runs the dashboard script through Streamlit's own ``AppTest`` harness (an
in-process test runner -- no live server needed) and asserts it executes
without raising and renders the expected metric cards. This is a smoke
test, not a UI/visual test: it proves the app *runs end-to-end against
the real bondkit library* (imports resolve, every Plotly figure builds
without exception, widgets render), not that it looks a particular way.

Skipped automatically if ``streamlit``/``plotly`` aren't installed, since
the dashboard is an optional extra (``pip install -e ".[app]"``) and the
core library's own test suite must not require it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "app" / "dashboard.py"


@pytest.fixture
def app() -> AppTest:
    at = AppTest.from_file(str(DASHBOARD_PATH))
    at.run(timeout=30)
    return at


def test_dashboard_runs_without_exception(app: AppTest) -> None:
    assert list(app.exception) == []


def test_dashboard_renders_all_five_metric_cards(app: AppTest) -> None:
    labels = {m.label for m in app.metric}
    assert labels == {
        "Clean price",
        "Yield to maturity",
        "Modified duration",
        "Convexity",
        "DV01 (per bond)",
    }


def test_dashboard_metrics_are_internally_consistent(app: AppTest) -> None:
    # Default sidebar state prices a par-ish bond; every metric should be
    # a finite, sensibly-signed number rather than NaN/inf/empty (which
    # would indicate a figure silently failed to build with real data).
    values = {m.label: m.value for m in app.metric}
    assert float(values["Clean price"].replace(",", "")) > 0
    assert float(values["Modified duration"]) > 0
    assert float(values["Convexity"]) > 0
    assert float(values["DV01 (per bond)"].replace(",", "")) > 0


def test_dashboard_builds_all_four_required_charts_directly() -> None:
    """Import the dashboard's chart-building functions directly (bypassing
    the Streamlit widget layer entirely) and confirm each of the four
    required visualizations -- price-yield curve, cash-flow chart,
    duration/convexity sensitivity, and the bootstrapped yield curve --
    builds a valid Plotly figure with at least one data trace, using the
    real bondkit library underneath (no mocking).
    """
    import sys
    from datetime import date

    app_dir = str(DASHBOARD_PATH.parent)
    src_dir = str(DASHBOARD_PATH.parent.parent / "src")
    for p in (app_dir, src_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import dashboard as dashboard_module

    from bondkit import Bond, DayCount, Frequency
    from bondkit.curve import CurveInstrument, YieldCurve

    bond = Bond(100.0, 0.05, Frequency.SEMIANNUAL, date(2024, 1, 1), date(2034, 1, 1), DayCount.THIRTY_360)
    settle = date(2024, 1, 1)
    y = 0.05

    price_yield_fig = dashboard_module.plot_price_yield_curve(bond, settle, y)
    cash_flow_fig = dashboard_module.plot_cash_flows(bond, settle)
    sensitivity_fig = dashboard_module.plot_duration_convexity_sensitivity(bond, settle, y)

    curve = YieldCurve(valuation_date=settle, day_count=DayCount.THIRTY_360)
    instruments = [
        CurveInstrument(maturity_date=date(2024, 7, 1), coupon_rate=0.03, price=100.0),
        CurveInstrument(maturity_date=date(2026, 1, 1), coupon_rate=0.035, price=100.0),
        CurveInstrument(maturity_date=date(2034, 1, 1), coupon_rate=0.045, price=100.0),
    ]
    curve.bootstrap(instruments)
    curve_fig = dashboard_module.plot_yield_curve(curve, instruments)

    for fig in (price_yield_fig, cash_flow_fig, sensitivity_fig, curve_fig):
        assert len(fig.data) >= 1
