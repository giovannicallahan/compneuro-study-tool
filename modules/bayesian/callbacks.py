"""Bayesian Models module — Dash callbacks (dark theme)."""

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State

from components.code_editor import execute_code
from components.hint_panel import render_hints, render_solution
from components.dark_theme import apply_dark, DARK_LAYOUT
from modules.bayesian.simulations import (
    run_gaussian_inference, run_kalman_filter,
    run_predictive_coding, run_belief_updating,
)
from content.bayesian import EXERCISES

_EX = {e["id"]: e for e in EXERCISES}
_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]


def register(app):
    # ------------------------------------------------------------------
    # Subtopic dropdown → swap content
    # ------------------------------------------------------------------
    @app.callback(
        Output("bay-subtopic-content", "children"),
        Input("bay-subtopic-select", "value"),
        prevent_initial_call=True,
    )
    def swap_subtopic(value):
        from modules.bayesian.layout import (
            _gauss_content, _kalman_content, _pc_content, _belief_content,
        )
        ex = {e["id"]: e for e in EXERCISES}
        if value == "gauss":
            return _gauss_content(ex)
        elif value == "kalman":
            return _kalman_content(ex)
        elif value == "pc":
            return _pc_content(ex)
        else:
            return _belief_content(ex)

    # ------------------------------------------------------------------
    # Gaussian: sliders → distribution figure
    # ------------------------------------------------------------------
    @app.callback(
        Output("bay-gauss-fig", "figure"),
        Output("bay-gauss-stats", "children"),
        Input("bay-gauss-mu-slider", "value"),
        Input("bay-gauss-sigma-slider", "value"),
        Input("bay-gauss-lik-slider", "value"),
        Input("bay-gauss-obs-slider", "value"),
        prevent_initial_call=True,
    )
    def update_gauss(mu, sigma, lik_std, obs):
        r = run_gaussian_inference(mu, sigma, lik_std, [obs])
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

        from dash import html
        post_mu = r["means"][-1]
        post_var = r["variances"][-1]
        stats = html.P(
            f"Posterior: μ = {post_mu:.3f},  σ² = {post_var:.3f},  σ = {post_var**0.5:.3f}",
            style={"fontSize": "0.88rem", "color": "#8b949e"},
        )
        return fig, stats

    # ------------------------------------------------------------------
    # Kalman: sliders → filtered trace + gain chart
    # ------------------------------------------------------------------
    @app.callback(
        Output("bay-kalman-fig", "figure"),
        Output("bay-kalman-gain-fig", "figure"),
        Input("bay-kalman-q-slider", "value"),
        Input("bay-kalman-r-slider", "value"),
        prevent_initial_call=True,
    )
    def update_kalman(q, r_noise):
        r = run_kalman_filter(process_noise=q, obs_noise=r_noise)
        ub = r["filtered"] + 1.96 * r["uncertainty"]
        lb = r["filtered"] - 1.96 * r["uncertainty"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r["t"], y=r["true_signal"], mode="lines",
                                 line=dict(color=_C[2], width=1.5, dash="dot"), name="True"))
        fig.add_trace(go.Scatter(x=r["t"], y=r["observations"], mode="markers",
                                 marker=dict(color=_C[1], size=4, opacity=0.6), name="Observed"))
        fig.add_trace(go.Scatter(
            x=np.concatenate([r["t"], r["t"][::-1]]),
            y=np.concatenate([ub, lb[::-1]]),
            fill="toself", fillcolor="rgba(88,166,255,0.12)",
            line=dict(color="rgba(0,0,0,0)"), showlegend=False,
        ))
        fig.add_trace(go.Scatter(x=r["t"], y=r["filtered"], mode="lines",
                                 line=dict(color=_C[0], width=2), name="Filtered"))
        apply_dark(fig, height=300,
                   xaxis_title="Time step", yaxis_title="Value",
                   legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))

        fig_k = go.Figure(go.Scatter(x=r["t"], y=r["kalman_gain"], mode="lines",
                                     line=dict(color=_C[3], width=2)))
        apply_dark(fig_k, height=180, xaxis_title="Time step", yaxis_title="Kalman gain K")
        return fig, fig_k

    # ------------------------------------------------------------------
    # Predictive coding: sliders → trace
    # ------------------------------------------------------------------
    @app.callback(
        Output("bay-pc-fig", "figure"),
        Input("bay-pc-alpha-pred-slider", "value"),
        Input("bay-pc-alpha-err-slider", "value"),
        prevent_initial_call=True,
    )
    def update_pc(alpha_pred, alpha_err):
        r = run_predictive_coding(alpha_pred=alpha_pred, alpha_err=alpha_err)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r["t"], y=r["input_signal"], mode="lines",
                                 line=dict(color="#8b949e", width=1.5, dash="dot"), name="Input"))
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

    # ------------------------------------------------------------------
    # Belief updating: sliders → belief trajectory
    # ------------------------------------------------------------------
    @app.callback(
        Output("bay-belief-fig", "figure"),
        Input("bay-belief-states-slider", "value"),
        Input("bay-belief-true-slider", "value"),
        Input("bay-belief-nobs-slider", "value"),
        prevent_initial_call=True,
    )
    def update_belief(n_states, true_state, n_obs):
        n_states = int(n_states)
        true_state = min(int(true_state), n_states - 1)
        r = run_belief_updating(n_states=n_states, n_obs=int(n_obs), true_state=true_state)
        traj = r["belief_trajectory"]
        fig = go.Figure()
        for i in range(n_states):
            fig.add_trace(go.Scatter(x=r["t"], y=traj[:, i], mode="lines",
                                     line=dict(color=_C[i % len(_C)], width=2),
                                     name=f"State {i}"))
        apply_dark(fig, height=320,
                   xaxis_title="Observation #", yaxis_title="Belief",
                   yaxis=dict(range=[0, 1], gridcolor="#30363d", linecolor="#30363d",
                              zerolinecolor="#30363d"),
                   legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
        return fig

    # ------------------------------------------------------------------
    # Code editor: Gaussian
    # ------------------------------------------------------------------
    @app.callback(
        Output("bay-gauss-output", "children"),
        Input("bay-gauss-run-btn", "n_clicks"),
        State("bay-gauss-editor", "value"),
        prevent_initial_call=True,
    )
    def run_gauss_code(_, code):
        return execute_code(code, {"run_gaussian_inference": run_gaussian_inference})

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
