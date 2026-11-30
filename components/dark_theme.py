"""Shared dark Plotly figure template and 3D chart helpers."""

import plotly.graph_objects as go

DARK_TEMPLATE = "plotly_dark"

DARK_LAYOUT = dict(
    template=DARK_TEMPLATE,
    paper_bgcolor="#161b22",
    plot_bgcolor="#0d1117",
    font=dict(color="#e6edf3", size=12),
    xaxis=dict(gridcolor="#30363d", linecolor="#30363d", zerolinecolor="#30363d"),
    yaxis=dict(gridcolor="#30363d", linecolor="#30363d", zerolinecolor="#30363d"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#30363d"),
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
