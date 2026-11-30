"""Dynamical Systems module — layout (dark, dropdown, 3D Wilson-Cowan phase trajectory)."""

import numpy as np
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import dcc, html

from components.code_editor import make_code_editor
from components.hint_panel import make_hint_panel
from components.parameter_panel import make_parameter_panel
from components.reference_panel import make_reference_card
from components.dark_theme import apply_dark, DARK_LAYOUT
from content.dynamical_systems import MODULE_INTRO, HH_TEXT, LIF_TEXT, WC_TEXT, REFERENCES, EXERCISES
from modules.dynamical_systems.simulations import run_hodgkin_huxley, run_lif, run_wilson_cowan

_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]

SUBTOPIC_OPTIONS = [
    {"label": "⚡ Hodgkin-Huxley", "value": "hh"},
    {"label": "🔋 Integrate-and-Fire", "value": "lif"},
    {"label": "🌊 Wilson-Cowan", "value": "wc"},
]


def _hh_figs():
    r = run_hodgkin_huxley(I_ext=10.0, T=100.0)
    fig = go.Figure(go.Scatter(x=r["t"], y=r["V"], mode="lines",
                               line=dict(color=_C[0], width=1.5), name="V (mV)"))
    apply_dark(fig, height=300, xaxis_title="Time (ms)", yaxis_title="V (mV)")
    fig_g = go.Figure()
    for var, color in [("m", _C[1]), ("h", _C[2]), ("n", _C[3])]:
        fig_g.add_trace(go.Scatter(x=r["t"], y=r[var], mode="lines",
                                   line=dict(color=color, width=1.5), name=var))
    apply_dark(fig_g, height=180, xaxis_title="Time (ms)", yaxis_title="Gating",
               legend=dict(orientation="h", y=-0.3, bgcolor="rgba(0,0,0,0)"))
    return fig, fig_g


def _lif_fig():
    r = run_lif(I_ext=20.0, tau_m=20.0)
    fig = go.Figure(go.Scatter(x=r["t"], y=r["V"], mode="lines",
                               line=dict(color=_C[0], width=0.8), name="V (mV)"))
    fig.add_hline(y=-55.0, line_dash="dash", line_color=_C[1],
                  annotation_text="Threshold", annotation_font_color=_C[1])
    apply_dark(fig, height=300, xaxis_title="Time (ms)", yaxis_title="V (mV)")
    return fig


def _wc_figs():
    r = run_wilson_cowan()
    fig_t = go.Figure()
    fig_t.add_trace(go.Scatter(x=r["t"], y=r["E"], mode="lines",
                               line=dict(color=_C[0], width=2), name="E"))
    fig_t.add_trace(go.Scatter(x=r["t"], y=r["I_pop"], mode="lines",
                               line=dict(color=_C[1], width=2), name="I"))
    apply_dark(fig_t, height=240, xaxis_title="Time (ms)", yaxis_title="Activity",
               legend=dict(orientation="h", y=-0.3, bgcolor="rgba(0,0,0,0)"))

    # 3D phase trajectory: E(t), I(t), time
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


# ── Sub-topic content builders ─────────────────────────────────────────────

def _hh_content(ex):
    fig_v, fig_g = _hh_figs()
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(HH_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel([
                {"id": "ds-hh-iext", "label": "I_ext (µA/cm²)", "min": 0.0, "max": 20.0, "step": 0.5, "value": 10.0, "unit": ""},
                {"id": "ds-hh-gna", "label": "g_Na (mS/cm²)", "min": 50.0, "max": 180.0, "step": 5.0, "value": 120.0, "unit": ""},
                {"id": "ds-hh-gk", "label": "g_K (mS/cm²)", "min": 10.0, "max": 60.0, "step": 2.0, "value": 36.0, "unit": ""},
            ]),
            make_hint_panel(ex["ds-ex2"]["id"], ex["ds-ex2"]["hints"], ex["ds-ex2"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("Membrane potential V(t)", className="section-label"),
            dcc.Graph(id="ds-hh-fig", figure=fig_v, className="chart-wrapper"),
            html.P("Gating variables m, h, n", className="section-label mt-2"),
            dcc.Graph(id="ds-hh-gating-fig", figure=fig_g),
        ], md=7),
    ], className="mt-3")


def _lif_content(ex):
    code = """\
import numpy as np
tau_m, V_rest, V_thresh, V_reset = 20.0, -70.0, -55.0, -75.0
R, I_ext = 1.0, 20.0
dt, T = 0.1, 500.0
n_steps = int(T / dt)
V = np.full(n_steps, V_rest)
spike_times = []
for i in range(1, n_steps):
    dV = (-(V[i-1] - V_rest) + R * I_ext) / tau_m * dt
    V[i] = V[i-1] + dV
    if V[i] >= V_thresh:
        spike_times.append(i * dt)
        V[i] = V_reset
print(f"Spikes: {len(spike_times)}")
if len(spike_times) >= 2:
    print(f"Mean ISI: {np.mean(np.diff(spike_times)):.2f} ms")
    print(f"Firing rate: {len(spike_times) / (T/1000):.1f} Hz")
"""
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(LIF_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel([
                {"id": "ds-lif-iext", "label": "I_ext (pA)", "min": 0.0, "max": 50.0, "step": 1.0, "value": 20.0, "unit": "pA"},
                {"id": "ds-lif-tau", "label": "τ_m (ms)", "min": 5.0, "max": 50.0, "step": 1.0, "value": 20.0, "unit": "ms"},
                {"id": "ds-lif-thresh", "label": "V_thresh (mV)", "min": -65.0, "max": -40.0, "step": 1.0, "value": -55.0, "unit": "mV"},
            ]),
            make_code_editor("ds-lif", code),
            make_hint_panel(ex["ds-ex1"]["id"], ex["ds-ex1"]["hints"], ex["ds-ex1"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("Membrane potential V(t)", className="section-label"),
            dcc.Graph(id="ds-lif-fig", figure=_lif_fig(), className="chart-wrapper"),
            html.Div(id="ds-lif-stats", className="mt-2"),
        ], md=7),
    ], className="mt-3")


def _wc_content(ex):
    fig_t, fig_3d = _wc_figs()
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(WC_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel([
                {"id": "ds-wc-cee", "label": "c_EE", "min": 0.0, "max": 20.0, "step": 0.5, "value": 12.0, "unit": ""},
                {"id": "ds-wc-cei", "label": "c_EI", "min": 0.0, "max": 20.0, "step": 0.5, "value": 4.0, "unit": ""},
                {"id": "ds-wc-cie", "label": "c_IE", "min": 0.0, "max": 20.0, "step": 0.5, "value": 13.0, "unit": ""},
                {"id": "ds-wc-cii", "label": "c_II", "min": 0.0, "max": 20.0, "step": 0.5, "value": 11.0, "unit": ""},
                {"id": "ds-wc-ie", "label": "I_E (external)", "min": 0.0, "max": 3.0, "step": 0.1, "value": 1.25, "unit": ""},
            ]),
            make_hint_panel(ex["ds-ex3"]["id"], ex["ds-ex3"]["hints"], ex["ds-ex3"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("E / I time series", className="section-label"),
            dcc.Graph(id="ds-wc-time-fig", figure=fig_t),
            html.P("3D Phase trajectory  E × I × time", className="section-label mt-2"),
            dcc.Graph(id="ds-wc-phase-fig", figure=fig_3d, className="chart-wrapper"),
        ], md=7),
    ], className="mt-3")


def render() -> html.Div:
    ex = {e["id"]: e for e in EXERCISES}
    return html.Div([
        html.H2("⚡ Dynamical Systems", className="module-title"),
        html.P("Biophysical neuron models and population dynamics.", className="module-subtitle"),
        dcc.Markdown(MODULE_INTRO, className="explanation-text mb-3"),
        html.Hr(style={"borderColor": "#30363d"}),
        html.Div([
            html.P("Select sub-topic", className="section-label"),
            dbc.Select(id="ds-subtopic-select", options=SUBTOPIC_OPTIONS, value="hh",
                       className="subtopic-select"),
        ], className="mb-3"),
        html.Div(id="ds-subtopic-content", children=_hh_content(ex)),
        html.Hr(style={"borderColor": "#30363d"}),
        make_reference_card(REFERENCES),
    ])
