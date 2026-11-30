"""Bayesian Models module — Dash layout (dark, dropdown, 3D posterior surface)."""

import numpy as np
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import dcc, html

from components.code_editor import make_code_editor
from components.hint_panel import make_hint_panel
from components.parameter_panel import make_parameter_panel
from components.reference_panel import make_reference_card
from components.dark_theme import apply_dark, DARK_LAYOUT
from content.bayesian import (
    MODULE_INTRO, GAUSSIAN_TEXT, KALMAN_TEXT, PRED_CODING_TEXT,
    BELIEF_TEXT, REFERENCES, EXERCISES,
)
from modules.bayesian.simulations import (
    run_gaussian_inference, run_kalman_filter,
    run_predictive_coding, run_belief_updating,
)

_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]

SUBTOPIC_OPTIONS = [
    {"label": "🔔 Gaussian Inference", "value": "gauss"},
    {"label": "📡 Kalman Filter",       "value": "kalman"},
    {"label": "🔮 Predictive Coding",   "value": "pc"},
    {"label": "🎯 Belief Updating",     "value": "belief"},
]


# ── Static figure builders (used for initial render) ───────────────────────

def _gauss_fig(prior_mean=0.0, prior_std=2.0, lik_std=1.0, obs=3.0):
    r = run_gaussian_inference(prior_mean, prior_std, lik_std, [obs])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["x_grid"], y=r["prior_pdf"], mode="lines",
                             line=dict(color=_C[0], width=2, dash="dot"), name="Prior"))
    fig.add_trace(go.Scatter(x=r["x_grid"], y=r["likelihoods"][0], mode="lines",
                             line=dict(color=_C[1], width=2, dash="dash"), name="Likelihood"))
    fig.add_trace(go.Scatter(x=r["x_grid"], y=r["posteriors"][0], mode="lines",
                             line=dict(color=_C[2], width=2.5), name="Posterior"))
    apply_dark(fig, height=320,
               xaxis_title="Stimulus value s", yaxis_title="Probability density",
               legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    return fig


def _gauss_surface_fig(obs=3.0):
    """3D posterior mean surface as a function of prior_std × observation."""
    sigma_grid = np.linspace(0.3, 5.0, 40)
    obs_grid = np.linspace(-6.0, 6.0, 40)
    Z_mean = np.zeros((len(sigma_grid), len(obs_grid)))
    Z_var = np.zeros_like(Z_mean)
    for i, sigma in enumerate(sigma_grid):
        for j, o in enumerate(obs_grid):
            post_var = 1 / (1 / sigma**2 + 1 / 1.0**2)
            post_mean = post_var * (0.0 / sigma**2 + o / 1.0**2)
            Z_mean[i, j] = post_mean
            Z_var[i, j] = post_var

    fig = go.Figure(go.Surface(
        x=obs_grid, y=sigma_grid, z=Z_mean,
        surfacecolor=Z_var,
        colorscale="Viridis",
        colorbar=dict(title="Post. var.", tickfont=dict(color="#e6edf3"),
                      titlefont=dict(color="#e6edf3")),
        opacity=0.9,
    ))
    fig.update_layout(
        **{k: v for k, v in DARK_LAYOUT.items() if k not in ("xaxis", "yaxis")},
        height=380,
        title=dict(text="Posterior mean (coloured by variance)", font=dict(size=12)),
        scene=dict(
            xaxis=dict(title="Observation x", backgroundcolor="#0d1117", gridcolor="#30363d"),
            yaxis=dict(title="Prior std σ", backgroundcolor="#0d1117", gridcolor="#30363d"),
            zaxis=dict(title="Post. mean μ", backgroundcolor="#0d1117", gridcolor="#30363d"),
            bgcolor="#0d1117",
        ),
    )
    return fig


def _kalman_fig():
    r = run_kalman_filter()
    ub = r["filtered"] + 1.96 * r["uncertainty"]
    lb = r["filtered"] - 1.96 * r["uncertainty"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["t"], y=r["true_signal"], mode="lines",
                             line=dict(color=_C[2], width=1.5, dash="dot"), name="True signal"))
    fig.add_trace(go.Scatter(x=r["t"], y=r["observations"], mode="markers",
                             marker=dict(color=_C[1], size=4, opacity=0.6), name="Noisy obs."))
    fig.add_trace(go.Scatter(
        x=np.concatenate([r["t"], r["t"][::-1]]),
        y=np.concatenate([ub, lb[::-1]]),
        fill="toself", fillcolor="rgba(88,166,255,0.12)",
        line=dict(color="rgba(0,0,0,0)"), name="95% CI", showlegend=True,
    ))
    fig.add_trace(go.Scatter(x=r["t"], y=r["filtered"], mode="lines",
                             line=dict(color=_C[0], width=2), name="Filtered"))
    apply_dark(fig, height=320,
               xaxis_title="Time step", yaxis_title="Signal value",
               legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    return fig


def _kalman_gain_fig():
    r = run_kalman_filter()
    fig = go.Figure(go.Scatter(x=r["t"], y=r["kalman_gain"], mode="lines",
                               line=dict(color=_C[3], width=2)))
    apply_dark(fig, height=180, xaxis_title="Time step", yaxis_title="Kalman gain K")
    return fig


def _pred_coding_fig():
    r = run_predictive_coding()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["t"], y=r["input_signal"], mode="lines",
                             line=dict(color="#8b949e", width=1.5, dash="dot"), name="Input s(t)"))
    fig.add_trace(go.Scatter(x=r["t"], y=r["representation"], mode="lines",
                             line=dict(color=_C[0], width=2), name="r(t)"))
    fig.add_trace(go.Scatter(x=r["t"], y=r["prediction"], mode="lines",
                             line=dict(color=_C[1], width=2, dash="dash"), name="r̂(t)"))
    fig.add_trace(go.Scatter(x=r["t"], y=r["pred_error"], mode="lines",
                             line=dict(color=_C[2], width=1.5), name="Error e(t)"))
    apply_dark(fig, height=320,
               xaxis_title="Time step", yaxis_title="Activity",
               legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    return fig


def _belief_fig():
    r = run_belief_updating()
    traj = r["belief_trajectory"]
    fig = go.Figure()
    state_names = ["State 0 (low)", "State 1 (mid)", "State 2 (high)"]
    for i in range(traj.shape[1]):
        fig.add_trace(go.Scatter(x=r["t"], y=traj[:, i], mode="lines",
                                 line=dict(color=_C[i % len(_C)], width=2),
                                 name=state_names[i] if i < len(state_names) else f"State {i}"))
    apply_dark(fig, height=320,
               xaxis_title="Observation #", yaxis_title="Belief P(state)",
               yaxis=dict(range=[0, 1], gridcolor="#30363d", linecolor="#30363d",
                          zerolinecolor="#30363d"),
               legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    return fig


# ── Sub-topic content builders ─────────────────────────────────────────────

def _gauss_content(ex):
    gauss_params = [
        {"id": "bay-gauss-mu",    "label": "Prior mean μ",     "min": -5.0, "max": 5.0,  "step": 0.1, "value": 0.0,  "unit": ""},
        {"id": "bay-gauss-sigma", "label": "Prior std σ",      "min": 0.1,  "max": 5.0,  "step": 0.1, "value": 2.0,  "unit": ""},
        {"id": "bay-gauss-lik",   "label": "Likelihood std",   "min": 0.1,  "max": 5.0,  "step": 0.1, "value": 1.0,  "unit": ""},
        {"id": "bay-gauss-obs",   "label": "Observation x",    "min": -8.0, "max": 8.0,  "step": 0.1, "value": 3.0,  "unit": ""},
    ]
    gauss_code = """\
# Gaussian Bayesian inference — modify and re-run
import numpy as np

mu_prior, sigma2_prior = 0.0, 4.0
sigma2_lik = 1.0

for obs in [3.0, 2.0, 1.5]:
    sigma2_post = 1 / (1/sigma2_prior + 1/sigma2_lik)
    mu_post = sigma2_post * (mu_prior/sigma2_prior + obs/sigma2_lik)
    print(f"obs={obs:.1f} → posterior N({mu_post:.3f}, {sigma2_post:.3f})")
    mu_prior, sigma2_prior = mu_post, sigma2_post
"""
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(GAUSSIAN_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel(gauss_params),
            make_code_editor("bay-gauss", gauss_code),
            make_hint_panel(ex["bay-ex1"]["id"], ex["bay-ex1"]["hints"], ex["bay-ex1"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("Prior · Likelihood · Posterior", className="section-label"),
            dcc.Graph(id="bay-gauss-fig", figure=_gauss_fig(), className="chart-wrapper"),
            html.Div(id="bay-gauss-stats", className="mt-2"),
            html.P("3D Posterior landscape: prior σ × observation", className="section-label mt-3"),
            dcc.Graph(id="bay-gauss-surface-fig", figure=_gauss_surface_fig(),
                      className="chart-wrapper"),
        ], md=7),
    ], className="mt-3")


def _kalman_content(ex):
    kalman_params = [
        {"id": "bay-kalman-q", "label": "Process noise Q",    "min": 0.01, "max": 3.0,  "step": 0.05, "value": 0.5, "unit": ""},
        {"id": "bay-kalman-r", "label": "Observation noise R", "min": 0.1,  "max": 10.0, "step": 0.1,  "value": 2.0, "unit": ""},
    ]
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(KALMAN_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel(kalman_params),
            make_hint_panel(ex["bay-ex2"]["id"], ex["bay-ex2"]["hints"], ex["bay-ex2"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("Filtered estimate with 95% CI", className="section-label"),
            dcc.Graph(id="bay-kalman-fig", figure=_kalman_fig(), className="chart-wrapper"),
            html.P("Kalman gain over time", className="section-label mt-2"),
            dcc.Graph(id="bay-kalman-gain-fig", figure=_kalman_gain_fig()),
        ], md=7),
    ], className="mt-3")


def _pc_content(_ex):
    pc_params = [
        {"id": "bay-pc-alpha-pred", "label": "Prediction LR α_pred", "min": 0.01, "max": 0.5, "step": 0.01, "value": 0.1, "unit": ""},
        {"id": "bay-pc-alpha-err",  "label": "Error LR α_err",       "min": 0.01, "max": 0.9, "step": 0.01, "value": 0.3, "unit": ""},
    ]
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(PRED_CODING_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel(pc_params),
        ], md=5),
        dbc.Col([
            html.P("Representations and prediction errors", className="section-label"),
            dcc.Graph(id="bay-pc-fig", figure=_pred_coding_fig(), className="chart-wrapper"),
        ], md=7),
    ], className="mt-3")


def _belief_content(ex):
    belief_params = [
        {"id": "bay-belief-states", "label": "Number of states", "min": 2,  "max": 5,  "step": 1, "value": 3,  "unit": ""},
        {"id": "bay-belief-true",   "label": "True state",       "min": 0,  "max": 4,  "step": 1, "value": 2,  "unit": ""},
        {"id": "bay-belief-nobs",   "label": "Observations",     "min": 5,  "max": 50, "step": 1, "value": 20, "unit": ""},
    ]
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(BELIEF_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel(belief_params),
            make_hint_panel(ex["bay-ex3"]["id"], ex["bay-ex3"]["hints"], ex["bay-ex3"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("Belief state trajectory", className="section-label"),
            dcc.Graph(id="bay-belief-fig", figure=_belief_fig(), className="chart-wrapper"),
        ], md=7),
    ], className="mt-3")


def render() -> html.Div:
    ex = {e["id"]: e for e in EXERCISES}
    return html.Div([
        html.H2("🎲 Bayesian Models", className="module-title"),
        html.P("Perception as inference, Kalman filtering, predictive coding, and belief updating.",
               className="module-subtitle"),
        dcc.Markdown(MODULE_INTRO, className="explanation-text mb-3"),
        html.Hr(style={"borderColor": "#30363d"}),
        html.Div([
            html.P("Select sub-topic", className="section-label"),
            dbc.Select(id="bay-subtopic-select", options=SUBTOPIC_OPTIONS, value="gauss",
                       className="subtopic-select"),
        ], className="mb-3"),
        html.Div(id="bay-subtopic-content", children=_gauss_content(ex)),
        html.Hr(style={"borderColor": "#30363d"}),
        make_reference_card(REFERENCES),
    ])
