"""
models/generic_callbacks.py — Server-side callbacks for every model page.

Registered once at startup for every model in the registry.

Handles:
- Figure update when any slider changes
- Per-slider value display (shows current value next to label)
- Per-slider caption (shows up_effect / down_effect sentence when value changes)
- Figure caption (shows simulate()'s caption key)
- Reset + Preset buttons (ONE callback per model using ctx.triggered_id)
- Check-yourself Q&A visibility
- Go-deeper visibility based on Beginner/Advanced toggle
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, ctx, html, no_update

from components.dark_theme import apply_theme
from models.generic_layout import _fmt
from models.registry import get, all_records, default_params, clean_params, clean_value

_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]

# Module-level dict to track the previous slider value for each component id.
# Keyed by component id string; value is the last value seen.
_prev_slider_values: dict[str, float | None] = {}


def register(app) -> None:
    from models import surface_view
    surface_view.register(app)
    for record in all_records():
        _make_figure_callback(app, record)
        _make_display_callbacks(app, record)
        _make_controls_callback(app, record)   # Reset + all presets in ONE callback
        for i in range(len(record.check_yourself)):
            _make_qa_callback(app, record.id, i)
        if record.expert:
            _make_deeper_visibility(app, record.id)


# ---------------------------------------------------------------------------
# Figure + figure caption
# ---------------------------------------------------------------------------

def _make_figure_callback(app, record) -> None:
    model_id = record.id
    slider_ids = [f"model-slider-{model_id}-{p.name}" for p in record.params]
    if not slider_ids:
        return

    @app.callback(
        Output(f"model-fig-{model_id}", "figure"),
        Output(f"model-fig-caption-{model_id}", "children"),
        [Input(sid, "value") for sid in slider_ids],
        Input("theme-store", "data"),
        prevent_initial_call=False,
    )
    def _update_fig(*args, _record=record):
        # Last positional arg is the theme; the rest are slider values.
        theme = "light" if args[-1] == "light" else "dark"
        params = clean_params(_record, args[:-1])
        try:
            data = _record.simulate(params)
        except Exception:
            fig = go.Figure()
            apply_theme(fig, theme,
                        xaxis_title=_record.x_label,
                        yaxis_title=_record.y_label)
            # No error text on the page: it can name files and internals.
            return fig, "This setting could not be simulated. Try Reset."

        x = np.asarray(data.get("x", []))
        y = np.asarray(data.get("y", []))
        fig = go.Figure()

        traces = data.get("traces")
        if traces:
            for i, tr in enumerate(traces):
                fig.add_trace(go.Scatter(
                    x=np.asarray(tr.get("x", x)),
                    y=np.asarray(tr.get("y", [])),
                    mode="lines",
                    name=tr.get("name", f"trace {i}"),
                    line=dict(color=_C[i % len(_C)], width=2),
                ))
        elif len(x) > 0 and len(y) > 0:
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="lines",
                line=dict(color=_C[0], width=2.5),
            ))

        apply_theme(fig, theme,
                    xaxis_title=_record.x_label,
                    yaxis_title=_record.y_label)
        if traces:
            # Legend under the plot so it never covers the curves on narrow screens.
            fig.update_layout(
                legend=dict(orientation="h", yanchor="top", y=-0.28, x=0, xanchor="left"),
                margin=dict(b=90),
            )
        if data.get("x_log"):
            # A simulate() may ask for a logarithmic x axis (e.g. Ebbinghaus).
            fig.update_xaxes(type="log")

        return fig, data.get("caption", "")


# ---------------------------------------------------------------------------
# Per-slider value display + caption
# ---------------------------------------------------------------------------

def _make_display_callbacks(app, record) -> None:
    model_id = record.id
    for p in record.params:
        sid = f"model-slider-{model_id}-{p.name}"
        _make_one_display_callback(app, sid, p)


def _make_one_display_callback(app, sid: str, p) -> None:
    display_id = f"{sid}-display"
    caption_id = f"{sid}-caption"

    @app.callback(
        Output(display_id, "children"),
        Output(caption_id, "children"),
        Input(sid, "value"),
        prevent_initial_call=False,
    )
    def _update_display(value, _p=p, _sid=sid):
        if value is None:
            _prev_slider_values[_sid] = _p.default
            return _fmt(_p.default), ""
        value = clean_value(_p, value)
        prev = _prev_slider_values.get(_sid)
        _prev_slider_values[_sid] = value
        if prev is None or abs(value - prev) < 1e-12:
            caption = ""
        elif value > prev:
            caption = _p.up_effect or ""
        else:
            # Moving down — show the reverse of up_effect or down_effect
            if _p.down_effect:
                caption = _p.down_effect
            elif _p.up_effect:
                caption = (
                    f"Lowered. "
                    f"Raising it: {_p.up_effect} "
                    f"Lowering it does the reverse."
                )
            else:
                caption = ""
        return _fmt(value), caption


# ---------------------------------------------------------------------------
# Controls: Reset + Preset buttons — ONE callback per model
# ---------------------------------------------------------------------------

def _make_controls_callback(app, record) -> None:
    """Single callback that handles Reset and all Preset buttons for one model.

    Using one callback avoids duplicate Output registrations (Dash raises
    'Duplicate callback outputs' if multiple callbacks write the same outputs).
    ctx.triggered_id identifies which button was pressed.
    """
    model_id = record.id
    slider_ids = [f"model-slider-{model_id}-{p.name}" for p in record.params]
    if not slider_ids:
        return

    reset_id = f"model-reset-{model_id}"
    preset_ids = [f"model-preset-{model_id}-{n}" for n in range(len(record.presets))]
    all_btn_ids = [reset_id] + preset_ids

    @app.callback(
        [Output(sid, "value") for sid in slider_ids],
        [Input(bid, "n_clicks") for bid in all_btn_ids],
        prevent_initial_call=True,
    )
    def _apply_control(*_clicks, _record=record, _preset_ids=preset_ids):
        triggered = ctx.triggered_id
        if triggered is None:
            return no_update

        # Reset
        if triggered == f"model-reset-{_record.id}":
            return [p.default for p in _record.params]

        # Preset: find which one
        for n, pid in enumerate(_preset_ids):
            if triggered == pid:
                pp = _record.presets[n]["params"]
                return [pp.get(p.name, p.default) for p in _record.params]

        return no_update


# ---------------------------------------------------------------------------
# Check-yourself Q&A visibility
# ---------------------------------------------------------------------------

def _make_qa_callback(app, model_id: str, q_idx: int) -> None:
    btn_id = f"model-qa-{model_id}-{q_idx}-btn"
    answer_id = f"model-qa-{model_id}-{q_idx}-answer"

    @app.callback(
        Output(answer_id, "style"),
        Input(btn_id, "n_clicks"),
        State(answer_id, "style"),
        prevent_initial_call=True,
    )
    def _toggle(n_clicks, current_style):
        if isinstance(current_style, dict) and current_style.get("display") == "none":
            return {"display": "block", "marginTop": "0.5rem"}
        return {"display": "none"}


# ---------------------------------------------------------------------------
# Go-deeper visibility (Beginner hides it)
# ---------------------------------------------------------------------------

def deeper_state(level, model_id: str):
    """What the Beginner/Advanced switch does to a model page.

    Advanced shows the "Go deeper" section already open and puts a note with a
    jump link beside the switch, because the section sits far down the page and
    a closed row appearing off-screen looked like the switch did nothing.
    """
    if level != "advanced":
        return {"display": "none"}, False, []
    note = [
        "Advanced adds a section: derivation, fitting and variants. ",
        html.A("Jump to Go deeper", href=f"#model-deeper-{model_id}"),
    ]
    return {"display": "block"}, True, note


def _make_deeper_visibility(app, model_id: str) -> None:
    @app.callback(
        Output(f"model-deeper-{model_id}", "style"),
        Output(f"model-deeper-{model_id}", "open"),
        Output(f"model-level-note-{model_id}", "children"),
        Input("model-level-toggle", "value"),
    )
    def _toggle_deeper(level):
        return deeper_state(level, model_id)
