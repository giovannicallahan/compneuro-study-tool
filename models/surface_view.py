"""3D view: the model's curve drawn for every value of one parameter.

For any record whose simulate() returns a single x/y curve, sweeping one
parameter across its slider range gives a surface: x = the chart's x axis,
y = the swept parameter, z = the model output. The 2D chart above is one
slice of this surface; the highlighted line marks the current slider value.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from components.dark_theme import apply_theme
from models.registry import ModelRecord, all_records

N_SWEEP = 25   # values of the swept parameter
N_X = 60       # points along the x axis

# The parameter shown first: the one that changes the SHAPE of the curve.
DEFAULT_SWEEP = {
    "psychometric": "beta", "weber_fechner": "x0", "stevens_power": "n",
    "softmax_choice": "tau", "hyperbolic_discount": "k", "exponential_discount": "k",
    "prospect_value": "lam", "hick_hyman": "b", "fitts_law": "W",
    "speed_accuracy": "beta", "effort_discount": "k", "rescorla_wagner": "ab",
    "ebbinghaus_savings": "c", "practice_power": "c", "ddm_accuracy": "A", "ddm_rt": "A",
}


def has_surface(r: ModelRecord) -> bool:
    """True for single-curve models (the 17 CogViz curve models)."""
    return bool(r.cogviz_id) and bool(r.params)


def _curve(r: ModelRecord, params: dict):
    d = r.simulate(params)
    return np.asarray(d["x"], dtype=float), np.asarray(d["y"], dtype=float), bool(d.get("x_log"))


def build_surface(r: ModelRecord, params: dict, sweep: str, theme: str) -> go.Figure:
    spec = next((p for p in r.params if p.name == sweep), r.params[0])
    current = float(params.get(spec.name, spec.default))
    x0, _, x_log = _curve(r, params)
    grid = (np.geomspace(x0[0], x0[-1], N_X) if x_log and x0[0] > 0
            else np.linspace(x0[0], x0[-1], N_X))
    values = np.linspace(spec.min, spec.max, N_SWEEP)
    z = np.empty((N_SWEEP, N_X))
    for i, v in enumerate(values):
        xs, ys, _ = _curve(r, {**params, spec.name: float(v)})
        z[i] = np.interp(grid, xs, ys)
    xs, ys, _ = _curve(r, {**params, spec.name: current})
    z_now = np.interp(grid, xs, ys)

    light = theme == "light"
    line_col = "#cf222e" if light else "#ffa657"
    grid_col = "#d0d7de" if light else "#30363d"
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=grid, y=values, z=z, colorscale="Viridis", showscale=False, opacity=0.9,
        hovertemplate=(f"{r.x_label}: %{{x:.3g}}<br>{spec.label}: %{{y:.3g}}"
                       f"<br>{r.y_label}: %{{z:.3g}}<extra></extra>"),
    ))
    fig.add_trace(go.Scatter3d(
        x=grid, y=np.full(N_X, current), z=z_now, mode="lines",
        line=dict(color=line_col, width=7), name="current slider value",
        hoverinfo="skip", showlegend=False,
    ))
    axis = dict(gridcolor=grid_col, zerolinecolor=grid_col, backgroundcolor="rgba(0,0,0,0)")
    apply_theme(fig, theme, height=420, margin=dict(l=0, r=0, t=10, b=0))
    fig.update_layout(scene=dict(
        xaxis=dict(title=r.x_label, type="log" if x_log else "linear", **axis),
        yaxis=dict(title=f"{spec.label}" + (f" ({spec.unit})" if spec.unit else ""), **axis),
        zaxis=dict(title=r.y_label, **axis),
        camera=dict(eye=dict(x=-1.6, y=-1.6, z=0.9)),
    ))
    return fig


def surface_section(r: ModelRecord) -> list:
    if not has_surface(r):
        return []
    names = [p.name for p in r.params]
    first_name = DEFAULT_SWEEP.get(r.id) if DEFAULT_SWEEP.get(r.id) in names else names[0]
    return [html.Div([
        html.H5("3D view", className="section-label mt-0"),
        html.P(
            "The chart above shows one curve. Here that curve is drawn for every value of one "
            "slider, side by side, so you can see the whole range at once. The bright line is "
            "the curve for the current slider value. Drag to rotate.",
            className="explanation-text",
        ),
        html.Label("Slider to spread out:", htmlFor=f"model-surf-param-{r.id}",
                   style={"fontSize": "0.84rem", "color": "var(--text)", "marginRight": "0.5rem"}),
        dcc.Dropdown(
            id=f"model-surf-param-{r.id}",
            options=[{"label": p.label, "value": p.name} for p in r.params],
            value=first_name, clearable=False, searchable=False,
            className="surf-param-select",
            style={"maxWidth": "280px", "display": "inline-block", "width": "100%",
                   "verticalAlign": "middle"},
        ),
        dcc.Loading(dcc.Graph(
            id=f"model-surf-{r.id}",
            config={"displayModeBar": False, "scrollZoom": False},
            style={"minHeight": "420px"},
        ), type="dot"),
        html.P(id=f"model-surf-caption-{r.id}", className="slider-caption",
               style={"fontSize": "0.8rem", "color": "var(--muted)"},
               **{"aria-live": "polite"}),
    ], className="mb-3 surface-section"),
        html.Hr(style={"borderColor": "var(--border)"})]


def register(app) -> None:
    for record in all_records():
        if has_surface(record):
            _make_callback(app, record)


def _make_callback(app, record: ModelRecord) -> None:
    mid = record.id

    @app.callback(
        Output(f"model-surf-{mid}", "figure"),
        Output(f"model-surf-caption-{mid}", "children"),
        Input(f"model-surf-param-{mid}", "value"),
        [Input(f"model-slider-{mid}-{p.name}", "value") for p in record.params],
        Input("theme-store", "data"),
    )
    def _update(sweep, *args, _r=record):
        theme = args[-1] or "dark"
        params = {p.name: (v if v is not None else p.default)
                  for p, v in zip(_r.params, args[:-1])}
        spec = next((p for p in _r.params if p.name == sweep), _r.params[0])
        fig = build_surface(_r, params, spec.name, theme)
        caption = (f"Surface of {_r.y_label} against {_r.x_label} and "
                   f"{spec.label} from {spec.min:g} to {spec.max:g}. "
                   f"The bright line is {spec.label} = {params[spec.name]:g}.")
        return fig, caption
