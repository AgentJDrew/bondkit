"""Shared Plotly styling for the bondkit dashboard: a `plotly_dark` base
with chart-junk stripped out (thin, low-contrast gridlines; greyed axis
labels; compact title font; transparent backgrounds so the figure sits
flush against the Streamlit dark theme; unified hover; consistent
margins), plus a small, colorblind-friendly categorical palette used
consistently across every chart in the app.

Kept as a small module (not duplicated per-chart) so every figure in
``dashboard.py`` shares one visual identity.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

# Colorblind-friendly categorical palette (Okabe-Ito), reordered so the
# most-used series (spot/zero curve, actual price) land on the most
# distinct hues first.
COLORS = {
    "primary": "#3b82f6",     # blue -- accent color, matches Streamlit theme
    "secondary": "#f59e0b",   # amber
    "tertiary": "#10b981",    # green
    "quaternary": "#ef4444",  # red -- reserved for "actual/exact" reference lines
    "muted": "#8b949e",       # grey -- gridlines, secondary annotations
    "marker": "#e6edf3",      # near-white -- current-point markers
}

GRIDLINE_COLOR = "rgba(139, 148, 158, 0.15)"  # faint, low-contrast gridlines
AXIS_LABEL_COLOR = "#8b949e"  # greyed axis labels/ticks
FONT_FAMILY = "Inter, -apple-system, 'Segoe UI', sans-serif"


def base_layout(title: str, height: int = 380) -> dict[str, Any]:
    """A `plotly_dark`-derived layout dict shared by every chart: no
    chart background (transparent, so the Streamlit dark background
    shows through), a compact title, greyed/thin gridlines, unified
    hover, and tight-but-not-cramped margins.
    """
    return {
        "template": "plotly_dark",
        "title": {
            "text": title,
            "font": {"size": 15, "family": FONT_FAMILY, "color": "#e6edf3"},
            "x": 0.02,
            "xanchor": "left",
        },
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT_FAMILY, "color": AXIS_LABEL_COLOR, "size": 12},
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": "#161b22",
            "bordercolor": "rgba(139, 148, 158, 0.3)",
            "font": {"family": FONT_FAMILY, "size": 12, "color": "#e6edf3"},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 11, "color": AXIS_LABEL_COLOR},
            "bgcolor": "rgba(0,0,0,0)",
        },
        "margin": {"l": 50, "r": 30, "t": 60, "b": 45},
        "height": height,
    }


def style_axes(fig: go.Figure, x_title: str = "", y_title: str = "") -> None:
    """Apply the shared axis style (thin faint gridlines, greyed labels,
    no zeroline clutter) to every axis on ``fig``.
    """
    axis_kwargs = {
        "showgrid": True,
        "gridcolor": GRIDLINE_COLOR,
        "gridwidth": 1,
        "zeroline": False,
        "linecolor": GRIDLINE_COLOR,
        "tickfont": {"color": AXIS_LABEL_COLOR, "size": 11},
        "title": {"font": {"color": AXIS_LABEL_COLOR, "size": 12}},
        "showspikes": False,
    }
    fig.update_xaxes(title_text=x_title, **axis_kwargs)
    fig.update_yaxes(title_text=y_title, **axis_kwargs)


def finalize(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 380) -> go.Figure:
    """Apply the full shared style (layout + axes) to ``fig`` and return
    it, so every chart function in ``dashboard.py`` ends with a single
    ``return finalize(fig, ...)`` call rather than repeating this
    boilerplate.
    """
    fig.update_layout(**base_layout(title, height=height))
    style_axes(fig, x_title, y_title)
    return fig
