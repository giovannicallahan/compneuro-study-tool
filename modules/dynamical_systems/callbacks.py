"""Dynamical Systems module — Dash callbacks (dark theme)."""

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State

from components.code_editor import execute_code
from components.hint_panel import render_hints, render_solution
from components.dark_theme import apply_dark, DARK_LAYOUT
from modules.dynamical_systems.simulations import (
    run_hodgkin_huxley, run_lif, run_wilson_cowan,
)
from content.dynamical_systems import EXERCISES

_EX = {e["id"]: e for e in EXERCISES}
_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]


def register(app):
    # ------------------------------------------------------------------
    # Subtopic dropdown → swap content
    # ------------------------------------------------------------------
    @app.callback(
        Output("ds-subtopic-content", "children"),
        Input("ds-subtopic-select", "value"),
        prevent_initial_call=True,
    )
    def swap_subtopic(value):
        from modules.dynamical_systems.layout import _hh_content, _lif_content, _wc_content
        ex = {e["id"]: e for e in EXERCISES}
        if value == "hh":
            return _hh_content(ex)
        elif value == "lif":
            return _lif_content(ex)
        else:
            return _wc_content(ex)

    # ------------------------------------------------------------------
    # HH: sliders → V and gating figures
    # ------------------------------------------------------------------
    @app.callback(
        Output("ds-hh-fig", "figure"),
        Output("ds-hh-gating-fig", "figure"),
        Input("ds-hh-iext-slider", "value"),
        Input("ds-hh-gna-slider", "value"),
        Input("ds-hh-gk-slider", "value"),
        prevent_initial_call=True,
    )
    def update_hh(i_ext, gna, gk):
        r = run_hodgkin_huxley(I_ext=i_ext, T=100.0, gNa=gna, gK=gk)
        fig_v = go.Figure(go.Scatter(x=r["t"], y=r["V"], mode="lines",
                                     line=dict(color=_C[0], width=1.5), name="V (mV)"))
        for st in r["spike_times"]:
            fig_v.add_vline(x=st, line_width=0.5, line_color="#30363d")
        apply_dark(fig_v, height=300,
                   xaxis_title="Time (ms)", yaxis_title="V (mV)",
                   title=dict(text=f"I_ext={i_ext} µA/cm²  |  {len(r['spike_times'])} spike(s)",
                              font=dict(size=12)))

        fig_g = go.Figure()
        for var, color in [("m", _C[1]), ("h", _C[2]), ("n", _C[3])]:
            fig_g.add_trace(go.Scatter(x=r["t"], y=r[var], mode="lines",
                                       line=dict(color=color, width=1.5), name=var))
        apply_dark(fig_g, height=180,
                   xaxis_title="Time (ms)", yaxis_title="Gating variable",
                   legend=dict(orientation="h", y=-0.3, bgcolor="rgba(0,0,0,0)"))
        return fig_v, fig_g

    # ------------------------------------------------------------------
    # LIF: sliders → voltage trace + stats
    # ------------------------------------------------------------------
    @app.callback(
        Output("ds-lif-fig", "figure"),
        Output("ds-lif-stats", "children"),
        Input("ds-lif-iext-slider", "value"),
        Input("ds-lif-tau-slider", "value"),
        Input("ds-lif-thresh-slider", "value"),
        prevent_initial_call=True,
    )
    def update_lif(i_ext, tau_m, v_thresh):
        r = run_lif(I_ext=i_ext, tau_m=tau_m, V_thresh=v_thresh, T=500.0)
        fig = go.Figure(go.Scatter(x=r["t"], y=r["V"], mode="lines",
                                   line=dict(color=_C[0], width=0.8), name="V (mV)"))
        fig.add_hline(y=v_thresh, line_dash="dash", line_color=_C[1],
                      annotation_text="Threshold", annotation_font_color=_C[1])
        apply_dark(fig, height=300, xaxis_title="Time (ms)", yaxis_title="V (mV)")

        from dash import html
        n_spikes = len(r["spike_times"])
        mean_isi = float(np.mean(r["isi"])) if len(r["isi"]) > 0 else float("nan")
        firing_rate = n_spikes / 0.5
        stats = html.P(
            f"Spikes: {n_spikes}  |  Firing rate: {firing_rate:.1f} Hz  |  Mean ISI: {mean_isi:.1f} ms",
            style={"fontSize": "0.88rem", "color": "#8b949e"},
        )
        return fig, stats

    # ------------------------------------------------------------------
    # Wilson-Cowan: sliders → time series + 3D phase trajectory
    # ------------------------------------------------------------------
    @app.callback(
        Output("ds-wc-time-fig", "figure"),
        Output("ds-wc-phase-fig", "figure"),
        Input("ds-wc-cee-slider", "value"),
        Input("ds-wc-cei-slider", "value"),
        Input("ds-wc-cie-slider", "value"),
        Input("ds-wc-cii-slider", "value"),
        Input("ds-wc-ie-slider", "value"),
        prevent_initial_call=True,
    )
    def update_wc(cee, cei, cie, cii, ie):
        r = run_wilson_cowan(c_ee=cee, c_ei=cei, c_ie=cie, c_ii=cii, I_e=ie)

        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=r["t"], y=r["E"], mode="lines",
                                   line=dict(color=_C[0], width=2), name="E"))
        fig_t.add_trace(go.Scatter(x=r["t"], y=r["I_pop"], mode="lines",
                                   line=dict(color=_C[1], width=2), name="I"))
        apply_dark(fig_t, height=240, xaxis_title="Time (ms)", yaxis_title="Activity",
                   legend=dict(orientation="h", y=-0.3, bgcolor="rgba(0,0,0,0)"))

        t = r["t"]
        fig_3d = go.Figure(go.Scatter3d(
            x=r["E"], y=r["I_pop"], z=t,
            mode="lines",
            line=dict(color=t, colorscale="Plasma", width=3),
        ))
        fig_3d.update_layout(
            **{k: v for k, v in DARK_LAYOUT.items() if k not in ("xaxis", "yaxis")},
            height=380,
            scene=dict(
                xaxis=dict(title="E (excitatory)", backgroundcolor="#0d1117", gridcolor="#30363d"),
                yaxis=dict(title="I (inhibitory)", backgroundcolor="#0d1117", gridcolor="#30363d"),
                zaxis=dict(title="Time (ms)", backgroundcolor="#0d1117", gridcolor="#30363d"),
                bgcolor="#0d1117",
            ),
        )
        return fig_t, fig_3d

    # ------------------------------------------------------------------
    # Code editor: LIF
    # ------------------------------------------------------------------
    @app.callback(
        Output("ds-lif-output", "children"),
        Input("ds-lif-run-btn", "n_clicks"),
        State("ds-lif-editor", "value"),
        prevent_initial_call=True,
    )
    def run_lif_code(_, code):
        return execute_code(code, {"run_lif": run_lif})

    # ------------------------------------------------------------------
    # Hint panels
    # ------------------------------------------------------------------
    for ex_id, ex_data in _EX.items():
        _register_hint_callbacks(app, ex_id, ex_data["hints"], ex_data["solution"])


def _register_hint_callbacks(app, exercise_id, hints, solution):
    n_hints = len(hints)

    @app.callback(
        Output(f"{exercise_id}-hint-idx", "data"),
        Output(f"{exercise_id}-hint-btn", "children"),
        Input(f"{exercise_id}-hint-btn", "n_clicks"),
        State(f"{exercise_id}-hint-idx", "data"),
        prevent_initial_call=True,
    )
    def advance_hint(n_clicks, current_idx):
        new_idx = min(current_idx + 1, n_hints)
        return new_idx, f"💡 Get a Hint ({new_idx} / {n_hints})"

    @app.callback(
        Output(f"{exercise_id}-hint-area", "children"),
        Input(f"{exercise_id}-hint-idx", "data"),
    )
    def show_hints(idx):
        return render_hints(hints, idx)

    @app.callback(
        Output(f"{exercise_id}-solution-visible", "data"),
        Input(f"{exercise_id}-solution-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def show_solution(_):
        return True

    @app.callback(
        Output(f"{exercise_id}-solution-area", "children"),
        Input(f"{exercise_id}-solution-visible", "data"),
    )
    def render_sol(visible):
        return render_solution(solution, visible)
