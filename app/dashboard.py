"""bondkit dashboard: an interactive Streamlit + Plotly front end over
the core bondkit library.

This is a thin visualization layer -- every number on screen comes from
a call into ``bondkit`` (pricing, risk, curve bootstrapping); the app
adds no pricing logic of its own. It is an OPTIONAL extra (see the
``app`` group in ``pyproject.toml`` / ``app/requirements.txt``): the
core library has no dependency on streamlit or plotly.

Run locally:

    pip install -e ".[app]"
    streamlit run app/dashboard.py

All rates/prices in this app are either user-entered or the small
illustrative defaults shipped with the sidebar -- never live market
data.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Allow running via `streamlit run app/dashboard.py` from the repo root
# without a prior `pip install -e .` -- imports the in-tree src/ package
# directly if bondkit isn't already installed in the active environment.
# Also add this file's own directory explicitly (rather than relying on
# Python's implicit "script directory on sys.path" behavior), since some
# execution contexts -- notably Streamlit's own AppTest harness, used by
# tests/test_dashboard_smoke.py -- run this script without that implicit
# entry, which would otherwise break the sibling `styling` import below.
_APP_DIR = Path(__file__).resolve().parent
_SRC = _APP_DIR.parent / "src"
for _path in (_APP_DIR, _SRC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from styling import COLORS, finalize  # noqa: E402

from bondkit import (  # noqa: E402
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
from bondkit.curve import CurveInstrument, YieldCurve  # noqa: E402
from bondkit.exceptions import BondKitError  # noqa: E402

st.set_page_config(
    page_title="bondkit — fixed-income analytics",
    page_icon="📈",
    layout="wide",
)

# -- Minor CSS polish beyond what config.toml covers (metric card
# spacing, tighter vertical rhythm) -- no new colors introduced, just
# whitespace/typography refinement on top of the theme. -----------------
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid rgba(139, 148, 158, 0.15);
        border-radius: 10px;
        padding: 14px 16px 10px 16px;
    }
    div[data-testid="stMetricLabel"] { font-size: 0.8rem; opacity: 0.75; }
    .block-container { padding-top: 2.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Sidebar -- bond + curve inputs
# ============================================================
with st.sidebar:
    st.markdown("### Bond parameters")
    face_value = st.number_input("Face value", min_value=1.0, value=100.0, step=1.0)
    coupon_rate_pct = st.slider("Coupon rate (%)", 0.0, 15.0, 5.0, 0.125)
    frequency_label = st.selectbox("Coupon frequency", ["Annual", "Semiannual", "Quarterly"], index=1)
    day_count_label = st.selectbox(
        "Day-count convention", ["30/360", "ACT/365F", "ACT/360", "ACT/ACT"], index=0
    )

    issue_date = st.date_input("Issue date", value=date(2024, 1, 1))
    years_to_maturity = st.slider("Years to maturity", 1, 30, 10)
    maturity_date = date(issue_date.year + years_to_maturity, issue_date.month, issue_date.day)

    st.markdown("### Market")
    market_yield_pct = st.slider("Market yield (%)", 0.01, 20.0, 5.0, 0.05)
    settlement_offset_years = st.slider("Settlement (years after issue)", 0, max(years_to_maturity - 1, 0), 0)

    st.divider()
    st.markdown("### Yield curve inputs")
    st.caption("Illustrative par yields (%) — synthetic, not market data.")
    curve_cols = st.columns(2)
    default_curve = [("0.5y", 0.5, 3.0), ("1y", 1.0, 3.3), ("2y", 2.0, 3.7), ("5y", 5.0, 4.2), ("10y", 10.0, 4.5)]
    curve_yields: list[tuple[float, float]] = []
    for i, (label, t_years, default_rate) in enumerate(default_curve):
        with curve_cols[i % 2]:
            rate = st.number_input(f"{label} par yield (%)", value=default_rate, step=0.05, key=f"curve_{label}")
        curve_yields.append((t_years, rate))

FREQUENCY_MAP = {"Annual": Frequency.ANNUAL, "Semiannual": Frequency.SEMIANNUAL, "Quarterly": Frequency.QUARTERLY}
DAY_COUNT_MAP = {
    "30/360": DayCount.THIRTY_360,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/360": DayCount.ACT_360,
    "ACT/ACT": DayCount.ACT_ACT,
}

frequency = FREQUENCY_MAP[frequency_label]
day_count = DAY_COUNT_MAP[day_count_label]
coupon_rate = coupon_rate_pct / 100.0
market_yield = market_yield_pct / 100.0
settlement_date = issue_date + timedelta(days=int(settlement_offset_years * 365.25))


# ============================================================
# Header
# ============================================================
st.title("bondkit")
st.caption("Fixed-income analytics — bond pricing, duration & convexity, and yield-curve bootstrapping.")


# ============================================================
# Core computation (guarded: validation errors surface as a clean
# in-app message rather than a stack trace, since sidebar inputs can
# combine into an invalid bond, e.g. settlement >= maturity).
# ============================================================
try:
    bond = Bond(
        face_value=face_value,
        coupon_rate=coupon_rate,
        frequency=frequency,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count=day_count,
    )
    if settlement_date >= maturity_date:
        settlement_date = bond.periods[0].start

    dirty_price = bond.dirty_price(market_yield, settlement_date)
    clean_price = bond.clean_price(market_yield, settlement_date)
    accrued = bond.accrued_interest(settlement_date)
    d_mac = macaulay_duration(bond, market_yield, settlement_date)
    d_mod = modified_duration(bond, market_yield, settlement_date)
    conv = convexity(bond, market_yield, settlement_date)
    bond_dv01 = dv01(bond, market_yield, settlement_date)
    ytm_check = yield_to_maturity(bond, dirty_price, settlement_date)
    valid_bond = True
    error_message = None
except BondKitError as exc:
    valid_bond = False
    error_message = str(exc)

if not valid_bond:
    st.error(f"Invalid bond configuration: {error_message}")
    st.stop()


# ============================================================
# Metric cards
# ============================================================
st.subheader("Key metrics")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Clean price", f"{clean_price:,.4f}")
m2.metric("Yield to maturity", f"{market_yield:.3%}", help=f"Round-trip check: {ytm_check:.6%}")
m3.metric("Modified duration", f"{d_mod:.3f}")
m4.metric("Convexity", f"{conv:.3f}")
m5.metric("DV01 (per bond)", f"{bond_dv01:,.4f}")

st.caption(
    f"Dirty price {dirty_price:,.4f} = clean {clean_price:,.4f} + accrued {accrued:,.4f}  ·  "
    f"Macaulay duration {d_mac:.3f}y  ·  settlement {settlement_date.isoformat()}"
)

st.divider()


# ============================================================
# Chart helpers
# ============================================================
def plot_price_yield_curve(bond: Bond, settlement: date, current_yield: float) -> go.Figure:
    """Price as a function of yield across a wide range, with the
    current (yield, price) point marked -- demonstrates the convex
    price-yield relationship directly.
    """
    freq = int(bond.frequency)
    lo = max(-0.99 * freq, current_yield - 0.10)
    hi = current_yield + 0.10
    yields = np.linspace(lo, hi, 200)
    prices = [bond.dirty_price(float(y), settlement) for y in yields]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yields * 100,
            y=prices,
            mode="lines",
            name="Price",
            line={"color": COLORS["primary"], "width": 2.5},
            hovertemplate="Yield %{x:.2f}%<br>Price %{y:,.2f}<extra></extra>",
        )
    )
    current_price = bond.dirty_price(current_yield, settlement)
    fig.add_trace(
        go.Scatter(
            x=[current_yield * 100],
            y=[current_price],
            mode="markers",
            name="Current",
            marker={"color": COLORS["marker"], "size": 11, "symbol": "circle", "line": {"width": 2, "color": COLORS["primary"]}},
            hovertemplate="Current: %{x:.2f}%, %{y:,.2f}<extra></extra>",
        )
    )
    return finalize(fig, "Price–yield relationship", "Yield (%)", "Dirty price")


def plot_cash_flows(bond: Bond, settlement: date) -> go.Figure:
    """Bar chart of coupon cash flows over time, with the final flow
    (coupon + principal redemption) visually split out as a stacked
    principal component so the redemption is legible against the
    much-smaller coupon payments.
    """
    flows = bond.cash_flows(settlement)
    dates = [cf.date for cf in flows]
    coupon_amt = bond.coupon_payment
    coupons = [min(cf.amount, coupon_amt) for cf in flows]
    principal = [cf.amount - c for cf, c in zip(flows, coupons, strict=True)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=dates,
            y=coupons,
            name="Coupon",
            marker_color=COLORS["primary"],
            hovertemplate="%{x|%Y-%m-%d}<br>Coupon %{y:,.2f}<extra></extra>",
        )
    )
    if any(p > 0 for p in principal):
        fig.add_trace(
            go.Bar(
                x=dates,
                y=principal,
                name="Principal redemption",
                marker_color=COLORS["secondary"],
                hovertemplate="%{x|%Y-%m-%d}<br>Principal %{y:,.2f}<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    return finalize(fig, "Remaining cash flows", "Payment date", "Amount")


def plot_duration_convexity_sensitivity(bond: Bond, settlement: date, current_yield: float) -> go.Figure:
    """Actual (exact reprice) percentage price change vs. the
    duration-only (first-order) and duration+convexity (second-order)
    Taylor approximations, across a range of yield shifts -- shows
    where duration alone breaks down and how much convexity recovers.
    """
    shifts = np.linspace(-0.03, 0.03, 121)  # +/- 300bp
    p0 = bond.dirty_price(current_yield, settlement)

    actual = [(bond.dirty_price(current_yield + float(s), settlement) - p0) / p0 for s in shifts]
    duration_only = [
        price_change_for_yield_shift(bond, current_yield, settlement, float(s), order=1) for s in shifts
    ]
    duration_convexity = [
        price_change_for_yield_shift(bond, current_yield, settlement, float(s), order=2) for s in shifts
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=shifts * 10_000,
            y=[v * 100 for v in actual],
            mode="lines",
            name="Actual (exact reprice)",
            line={"color": COLORS["quaternary"], "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=shifts * 10_000,
            y=[v * 100 for v in duration_convexity],
            mode="lines",
            name="Duration + convexity",
            line={"color": COLORS["primary"], "width": 2, "dash": "dash"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=shifts * 10_000,
            y=[v * 100 for v in duration_only],
            mode="lines",
            name="Duration only",
            line={"color": COLORS["muted"], "width": 2, "dash": "dot"},
        )
    )
    fig.update_traces(hovertemplate="Shift %{x:+.0f}bp<br>%ΔPrice %{y:.3f}%<extra></extra>")
    return finalize(fig, "Duration & convexity approximation vs. actual", "Yield shift (bp)", "% price change")


def plot_yield_curve(curve: YieldCurve, instruments: list[CurveInstrument]) -> go.Figure:
    """Bootstrapped zero (spot) curve as a smooth line (sampled between
    nodes via the curve's own linear-on-zero-rate interpolation) with
    the input par yields marked as points, so the bootstrap's effect
    (spot vs. par) is visible.
    """
    t_dense = np.linspace(curve.node_t_years[0], curve.node_t_years[-1], 150)
    zero_rates = [curve.zero_rate(float(t)) * 100 for t in t_dense]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_dense,
            y=zero_rates,
            mode="lines",
            name="Bootstrapped zero (spot) curve",
            line={"color": COLORS["primary"], "width": 2.5},
            hovertemplate="t=%{x:.2f}y<br>Zero rate %{y:.3f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[curve.t_years(inst.maturity_date) for inst in instruments],
            y=[inst.coupon_rate * 100 for inst in instruments],
            mode="markers",
            name="Input par yields",
            marker={"color": COLORS["marker"], "size": 9, "symbol": "diamond", "line": {"width": 1.5, "color": COLORS["secondary"]}},
            hovertemplate="t=%{x:.2f}y<br>Par yield %{y:.3f}%<extra></extra>",
        )
    )
    return finalize(fig, "Bootstrapped yield curve: spot vs. par", "Maturity (years)", "Rate (%)")


# ============================================================
# Layout: two-column chart grid
# ============================================================
row1_left, row1_right = st.columns(2)
with row1_left:
    # `width` defaults to "stretch" (fill the column) in current
    # Streamlit; the older `use_container_width=True` spelling is
    # deprecated, so it's simply omitted here rather than pinned.
    st.plotly_chart(plot_price_yield_curve(bond, settlement_date, market_yield))
with row1_right:
    st.plotly_chart(plot_cash_flows(bond, settlement_date))

row2_left, row2_right = st.columns(2)
with row2_left:
    st.plotly_chart(plot_duration_convexity_sensitivity(bond, settlement_date, market_yield))

with row2_right:
    try:
        curve_instruments = [
            CurveInstrument(
                maturity_date=issue_date + timedelta(days=int(t_years * 365.25)),
                coupon_rate=rate_pct / 100.0,
                price=100.0,
                frequency=Frequency.SEMIANNUAL,
            )
            for t_years, rate_pct in curve_yields
        ]
        yield_curve = YieldCurve(valuation_date=issue_date, day_count=DayCount.THIRTY_360)
        yield_curve.bootstrap(curve_instruments)
        st.plotly_chart(plot_yield_curve(yield_curve, curve_instruments))
    except BondKitError as exc:
        st.warning(f"Could not bootstrap the curve from the current sidebar inputs: {exc}")

st.divider()
st.caption(
    "All prices/rates on this page are computed live by the bondkit library from the "
    "parameters in the sidebar. Curve inputs are illustrative par yields, not live market data. "
    "Source: [github.com/AgentJDrew/bondkit](https://github.com/AgentJDrew/bondkit)"
)
