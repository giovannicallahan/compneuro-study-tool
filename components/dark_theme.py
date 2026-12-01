"""Shared Plotly figure theme helpers (dark and light)."""

import plotly.graph_objects as go

DARK_TEMPLATE = "plotly_dark"
LIGHT_TEMPLATE = "plotly_white"

DARK_LAYOUT = dict(
    template=DARK_TEMPLATE,
    paper_bgcolor="#19262a",
    plot_bgcolor="#142024",
    font=dict(color="#edf0dd", size=12),
    xaxis=dict(gridcolor="#354448", linecolor="#354448", zerolinecolor="#354448"),
    yaxis=dict(gridcolor="#354448", linecolor="#354448", zerolinecolor="#354448"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#354448"),
    margin=dict(l=20, r=20, t=35, b=20),
)

LIGHT_LAYOUT = dict(
    template=LIGHT_TEMPLATE,
    paper_bgcolor="#ffffff",
    plot_bgcolor="#f7f8f1",
    font=dict(color="#17221c", size=12),
    xaxis=dict(gridcolor="#d5dccf", linecolor="#d5dccf", zerolinecolor="#d5dccf"),
    yaxis=dict(gridcolor="#d5dccf", linecolor="#d5dccf", zerolinecolor="#d5dccf"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#d5dccf"),
    margin=dict(l=20, r=20, t=35, b=20),
)


def dark_fig(**extra_layout) -> go.Figure:
    """Return a blank Figure with dark layout applied."""
    fig = go.Figure()
    layout = {**DARK_LAYOUT, **extra_layout}
    fig.update_layout(**layout)
    return fig


def apply_dark(fig: go.Figure, **extra_layout) -> go.Figure:
    """Apply dark layout to an existing figure."""
    layout = {**DARK_LAYOUT, **extra_layout}
    fig.update_layout(**layout)
    return fig


def apply_theme(fig: go.Figure, theme: str, **extra_layout) -> go.Figure:
    """Apply light or dark layout depending on *theme* ('light' or 'dark')."""
    base = LIGHT_LAYOUT if theme == "light" else DARK_LAYOUT
    layout = {**base, **extra_layout}
    fig.update_layout(**layout)
    return fig
