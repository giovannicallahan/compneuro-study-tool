"""Neural Networks module — Dash layout (dark, dropdown navigation, 3D charts)."""

import numpy as np
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import dcc, html

from components.code_editor import make_code_editor
from components.hint_panel import make_hint_panel
from components.parameter_panel import make_parameter_panel
from components.reference_panel import make_reference_card
from components.dark_theme import apply_dark, DARK_LAYOUT
from content.neural_networks import (
    MODULE_INTRO, PERCEPTRON_TEXT, MLP_TEXT, HOPFIELD_TEXT,
    RATE_NETWORK_TEXT, REFERENCES,
)
from modules.neural_networks.exercises import EXERCISES
from modules.neural_networks.simulations import (
    make_linearly_separable_data, run_perceptron,
    make_hopfield_patterns, add_noise, run_hopfield,
    make_rate_network_weights, run_rate_network, run_mlp_xor,
)

_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]

SUBTOPIC_OPTIONS = [
    {"label": "🔵 Perceptron", "value": "perceptron"},
    {"label": "🔀 MLP / Backprop", "value": "mlp"},
    {"label": "🕸  Hopfield Network", "value": "hopfield"},
    {"label": "📈 Rate-Coded Network", "value": "rate"},
]


# ── Initial figures (computed once at import) ──────────────────────────────

def _perc_figs():
    X, y = make_linearly_separable_data()
    res = run_perceptron(X, y, lr=0.1, n_epochs=20)
    w, b = res["weights_history"][-1]
    xs = np.linspace(-3, 3, 100)
    ys = -(w[0] * xs + b) / w[1] if abs(w[1]) > 1e-9 else np.zeros_like(xs)
    fig = go.Figure()
    for label, color, name in [(0, _C[0], "Class 0"), (1, _C[1], "Class 1")]:
        m = y == label
        fig.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode="markers",
                                 marker=dict(color=color, size=7), name=name))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                             line=dict(color=_C[2], width=2, dash="dash"),
                             name="Decision boundary"))
    apply_dark(fig, height=360, xaxis_title="Feature 1", yaxis_title="Feature 2",
               legend=dict(orientation="h", y=-0.18, bgcolor="rgba(0,0,0,0)"))
    acc_hist = res["accuracy_history"]
    fig_acc = go.Figure(go.Scatter(y=acc_hist, x=list(range(1, len(acc_hist)+1)),
                                   mode="lines+markers",
                                   line=dict(color=_C[2], width=2)))
    apply_dark(fig_acc, height=200, xaxis_title="Epoch", yaxis_title="Accuracy",
               yaxis=dict(range=[0, 1.05], gridcolor="#30363d"))
    return fig, fig_acc


def _mlp_fig():
    res = run_mlp_xor()
    fig = go.Figure(go.Scatter(y=res["loss_history"], mode="lines",
                               line=dict(color=_C[0], width=2)))
    apply_dark(fig, height=360, xaxis_title="Epoch", yaxis_title="MSE Loss")
    return fig


def _hopfield_figs():
    patterns = make_hopfield_patterns(3, 25)
    probe = add_noise(patterns[0], 0.3)
    res = run_hopfield(patterns, probe, n_steps=15)
    traj = res["trajectory"]

    # 2D heatmap
    fig_hm = go.Figure(go.Heatmap(z=traj,
                                  colorscale=[[0, _C[1]], [1, _C[0]]],
                                  showscale=False, xgap=1, ygap=1))
    apply_dark(fig_hm, height=280, xaxis_title="Neuron", yaxis_title="Update step")

    # 3D energy landscape: energy vs (step, pattern-overlap)
    n_steps, N = traj.shape
    steps = np.arange(n_steps)
    overlaps = np.array([np.dot(traj[i], patterns[0]) / N for i in range(n_steps)])
    energy = res["energy"]

    fig_3d = go.Figure(go.Scatter3d(
        x=steps, y=overlaps, z=energy,
        mode="lines+markers",
        line=dict(color=energy, colorscale="Viridis", width=4),
        marker=dict(size=3, color=energy, colorscale="Viridis"),
        name="Energy trajectory",
    ))
    fig_3d.update_layout(
        **{k: v for k, v in DARK_LAYOUT.items() if k not in ("xaxis", "yaxis")},
        height=360,
        scene=dict(
            xaxis=dict(title="Update step", backgroundcolor="#0d1117",
                       gridcolor="#30363d", zerolinecolor="#30363d"),
            yaxis=dict(title="Pattern overlap", backgroundcolor="#0d1117",
                       gridcolor="#30363d", zerolinecolor="#30363d"),
            zaxis=dict(title="Energy", backgroundcolor="#0d1117",
                       gridcolor="#30363d", zerolinecolor="#30363d"),
            bgcolor="#0d1117",
        ),
    )
    return fig_hm, fig_3d


def _rate_fig():
    W = make_rate_network_weights(N=5, w_ee=1.5, w_ii=0.8)
    I_ext = np.array([0.5, 0., 0., 0., 0.])
    res = run_rate_network(W, tau=10., I_ext=I_ext, T=500.)
    fig = go.Figure()
    for i in range(res["r"].shape[1]):
        fig.add_trace(go.Scatter(x=res["t"], y=res["r"][:, i],
                                 mode="lines", name=f"Unit {i+1}",
                                 line=dict(color=_C[i % len(_C)], width=1.5)))
    apply_dark(fig, height=360, xaxis_title="Time (ms)", yaxis_title="Firing rate",
               legend=dict(orientation="h", y=-0.22, bgcolor="rgba(0,0,0,0)"))
    return fig


# ── Sub-topic content builders ─────────────────────────────────────────────

def _perc_content(ex):
    fig_db, fig_acc = _perc_figs()
    code = """\
import numpy as np
X, y = make_linearly_separable_data(n=60, seed=42)
rng = np.random.default_rng(42)
w = rng.normal(0, 0.1, 2)
b = 0.0
lr = 0.15
for epoch in range(25):
    for xi, yi in zip(X, y):
        y_hat = int(np.dot(w, xi) + b >= 0.0)
        delta = lr * (int(yi) - y_hat)
        w += delta * xi
        b += delta
y_pred = (X @ w + b >= 0).astype(int)
print(f"Weights: {np.round(w, 3)}, Bias: {b:.3f}")
print(f"Accuracy: {np.mean(y_pred == y):.2%}")
"""
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(PERCEPTRON_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel([
                {"id": "nn-perc-lr", "label": "Learning rate α", "min": 0.01, "max": 1.0, "step": 0.01, "value": 0.1, "unit": ""},
                {"id": "nn-perc-epochs", "label": "Epochs", "min": 1, "max": 50, "step": 1, "value": 20, "unit": ""},
            ]),
            make_code_editor("nn-perc", code),
            make_hint_panel(ex["nn-ex1"]["id"], ex["nn-ex1"]["hints"], ex["nn-ex1"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("Decision Boundary", className="section-label"),
            dcc.Graph(id="nn-perc-fig", figure=fig_db, className="chart-wrapper"),
            html.P("Training Accuracy", className="section-label mt-2"),
            dcc.Graph(id="nn-perc-acc-fig", figure=fig_acc),
        ], md=7),
    ], className="mt-3")


def _mlp_content():
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(MLP_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel([
                {"id": "nn-mlp-lr", "label": "Learning rate", "min": 0.001, "max": 0.5, "step": 0.001, "value": 0.1, "unit": ""},
                {"id": "nn-mlp-epochs", "label": "Epochs", "min": 100, "max": 5000, "step": 100, "value": 2000, "unit": ""},
                {"id": "nn-mlp-hidden", "label": "Hidden units", "min": 2, "max": 16, "step": 1, "value": 4, "unit": ""},
            ]),
        ], md=5),
        dbc.Col([
            html.P("XOR Loss Curve", className="section-label"),
            dcc.Graph(id="nn-mlp-fig", figure=_mlp_fig(), className="chart-wrapper"),
            html.Div(id="nn-mlp-results", className="mt-2"),
        ], md=7),
    ], className="mt-3")


def _hopfield_content(ex):
    fig_hm, fig_3d = _hopfield_figs()
    code = """\
import numpy as np
N = 25
patterns = make_hopfield_patterns(n_patterns=3, N=N)
W = np.zeros((N, N))
for p in patterns:
    W += np.outer(p, p)
W /= N
np.fill_diagonal(W, 0)
probe = add_noise(patterns[0], noise_frac=0.25, seed=5)
state = probe.copy()
rng = np.random.default_rng(1)
for step in range(15):
    for i in rng.permutation(N):
        state[i] = 1.0 if W[i] @ state >= 0 else -1.0
overlap = np.dot(state, patterns[0]) / N
print(f"Overlap with pattern 0: {overlap:.3f}")
print(f"Hamming distance: {int(np.sum(state != patterns[0]))}")
"""
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(HOPFIELD_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel([
                {"id": "nn-hop-patterns", "label": "Stored patterns", "min": 1, "max": 6, "step": 1, "value": 3, "unit": ""},
                {"id": "nn-hop-noise", "label": "Probe noise", "min": 0.0, "max": 0.5, "step": 0.05, "value": 0.3, "unit": ""},
                {"id": "nn-hop-steps", "label": "Update steps", "min": 1, "max": 30, "step": 1, "value": 15, "unit": ""},
            ]),
            make_code_editor("nn-hop", code, height="240px"),
            make_hint_panel(ex["nn-ex2"]["id"], ex["nn-ex2"]["hints"], ex["nn-ex2"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("State Trajectory", className="section-label"),
            dcc.Graph(id="nn-hop-fig", figure=fig_hm),
            html.P("3D Energy Landscape (step × overlap × energy)", className="section-label mt-2"),
            dcc.Graph(id="nn-hop-energy-fig", figure=fig_3d, className="chart-wrapper"),
        ], md=7),
    ], className="mt-3")


def _rate_content(ex):
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(RATE_NETWORK_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel([
                {"id": "nn-rate-wee", "label": "w_EE (excitatory)", "min": 0.0, "max": 3.0, "step": 0.1, "value": 1.5, "unit": ""},
                {"id": "nn-rate-wii", "label": "w_II (inhibitory)", "min": 0.0, "max": 2.0, "step": 0.1, "value": 0.8, "unit": ""},
                {"id": "nn-rate-tau", "label": "τ (ms)", "min": 1.0, "max": 50.0, "step": 1.0, "value": 10.0, "unit": "ms"},
                {"id": "nn-rate-iext", "label": "I_ext", "min": 0.0, "max": 2.0, "step": 0.1, "value": 0.5, "unit": ""},
            ]),
            make_hint_panel(ex["nn-ex3"]["id"], ex["nn-ex3"]["hints"], ex["nn-ex3"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("Firing Rates r(t)", className="section-label"),
            dcc.Graph(id="nn-rate-fig", figure=_rate_fig(), className="chart-wrapper"),
        ], md=7),
    ], className="mt-3")


# ── Main render ────────────────────────────────────────────────────────────

def render() -> html.Div:
    ex = {e["id"]: e for e in EXERCISES}
    return html.Div([
        html.H2("🧠 Neural Networks", className="module-title"),
        html.P("Supervised learning, associative memory, and population dynamics.",
               className="module-subtitle"),
        dcc.Markdown(MODULE_INTRO, className="explanation-text mb-3"),
        html.Hr(style={"borderColor": "#30363d"}),

        # Sub-topic selector
        html.Div([
            html.P("Select sub-topic", className="section-label"),
            dbc.Select(
                id="nn-subtopic-select",
                options=SUBTOPIC_OPTIONS,
                value="perceptron",
                className="subtopic-select",
            ),
        ], className="mb-3"),

        # Sub-topic content area (swapped by callback)
        html.Div(id="nn-subtopic-content", children=_perc_content(ex)),

        html.Hr(style={"borderColor": "#30363d"}),
        make_reference_card(REFERENCES),
    ])
