"""
models/generic_callbacks.py — Server-side callbacks for every model page.

Registered once at startup for every model in the registry.

Handles:
- Figure update when any slider changes
- Per-slider value display (shows current value next to label)
- Per-slider caption (shows up_effect sentence when value changes)
- Figure caption (shows simulate()'s caption key)
- Reset to defaults
- Preset buttons (each resets sliders to named param set)
- Check-yourself Q&A visibility
- Go-deeper visibility based on Beginner/Advanced toggle
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, callback_context, no_update

from components.dark_theme import apply_dark
from models.generic_layout import _fmt
from models.registry import get, all_records, default_params

_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]


def register(app) -> None:
    for record in all_records():
        _make_figure_callback(app, record)
        _make_display_callbacks(app, record)
        _make_reset_callback(app, record)
        _make_preset_callbacks(app, record)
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
        prevent_initial_call=False,
    )
    def _update_fig(*slider_values, _record=record):
        params = {p.name: v for p, v in zip(_record.params, slider_values)}
        try:
            data = _record.simulate(params)
        except Exception as exc:
            fig = go.Figure()
            apply_dark(fig, height=320,
                       xaxis_title=_record.x_label,
                       yaxis_title=_record.y_label)
            return fig, f"Simulation error: {exc}"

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

        apply_dark(fig, height=340,
                   xaxis_title=_record.x_label,
                   yaxis_title=_record.y_label)

        return fig, data.get("caption", "")


# ---------------------------------------------------------------------------
# Per-slider value display + caption (shows up_effect on change)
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
    def _update_display(value, _p=p):
        if value is None:
            return _fmt(_p.default), ""
        caption = _p.up_effect if value > _p.default else ""
        # Show up_effect only when slider moved above default; otherwise blank
        return _fmt(value), caption


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

def _make_reset_callback(app, record) -> None:
    model_id = record.id
    slider_ids = [f"model-slider-{model_id}-{p.name}" for p in record.params]
    if not slider_ids:
        return

    @app.callback(
        [Output(sid, "value") for sid in slider_ids],
        Input(f"model-reset-{model_id}", "n_clicks"),
        prevent_initial_call=True,
    )
    def _reset(_clicks, _record=record):
        return [p.default for p in _record.params]


# ---------------------------------------------------------------------------
# Preset buttons — each preset sets all sliders to its param values
# ---------------------------------------------------------------------------

def _make_preset_callbacks(app, record) -> None:
    model_id = record.id
    if not record.presets:
        return
    slider_ids = [f"model-slider-{model_id}-{p.name}" for p in record.params]

    for preset in record.presets:
        preset_id = f"model-preset-{model_id}-{preset['label'].replace(' ', '-').lower()}"
        _make_one_preset_callback(app, preset_id, slider_ids, preset["params"], record)


def _make_one_preset_callback(app, preset_id, slider_ids, preset_params, record) -> None:
    @app.callback(
        [Output(sid, "value") for sid in slider_ids],
        Input(preset_id, "n_clicks"),
        prevent_initial_call=True,
    )
    def _apply_preset(_clicks, _record=record, _pp=preset_params):
        return [_pp.get(p.name, p.default) for p in _record.params]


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
        if current_style and current_style.get("display") == "none":
            return {"display": "block", "marginTop": "0.5rem"}
        return {"display": "none"}


# ---------------------------------------------------------------------------
# Go-deeper visibility (Beginner hides it)
# ---------------------------------------------------------------------------

def _make_deeper_visibility(app, model_id: str) -> None:
    @app.callback(
        Output(f"model-deeper-{model_id}", "style"),
        Input("model-level-toggle", "value"),
    )
    def _toggle_deeper(level):
        return {"display": "none"} if level == "beginner" else {"display": "block"}
