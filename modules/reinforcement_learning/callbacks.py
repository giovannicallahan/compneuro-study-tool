"""Reinforcement Learning module — Dash callbacks (dark theme)."""

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State

from components.code_editor import execute_code
from components.hint_panel import render_hints, render_solution
from components.dark_theme import apply_dark
from modules.reinforcement_learning.simulations import (
    run_rescorla_wagner, run_td_learning, run_actor_critic, run_bandit,
)
from content.reinforcement_learning import EXERCISES

_EX = {e["id"]: e for e in EXERCISES}
_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]


def register(app):
    # ------------------------------------------------------------------
    # Subtopic dropdown → swap content
    # ------------------------------------------------------------------
    @app.callback(
        Output("rl-subtopic-content", "children"),
        Input("rl-subtopic-select", "value"),
        prevent_initial_call=True,
    )
    def swap_subtopic(value):
        from modules.reinforcement_learning.layout import (
            _rw_content, _td_content, _ac_content, _bandit_content,
        )
        ex = {e["id"]: e for e in EXERCISES}
        if value == "rw":
            return _rw_content(ex)
        elif value == "td":
            return _td_content(ex)
        elif value == "ac":
            return _ac_content(ex)
        else:
            return _bandit_content(ex)

    # ------------------------------------------------------------------
    # Rescorla-Wagner
    # ------------------------------------------------------------------
    @app.callback(
        Output("rl-rw-fig", "figure"),
        Input("rl-rw-alpha-slider", "value"),
        Input("rl-rw-prob-slider", "value"),
        Input("rl-rw-trials-slider", "value"),
        prevent_initial_call=True,
    )
    def update_rw(alpha, prob, n_trials):
        r = run_rescorla_wagner(alpha=alpha, n_trials=int(n_trials), reward_prob=prob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r["trials"], y=r["V"], mode="lines",
                                 line=dict(color=_C[0], width=2), name="V"))
        fig.add_trace(go.Scatter(x=r["trials"], y=r["delta"], mode="lines",
                                 line=dict(color=_C[1], width=1.5, dash="dash"), name="δ"))
        reward_idx = np.where(r["rewards"] == 1)[0]
        if len(reward_idx):
            fig.add_trace(go.Scatter(
                x=reward_idx, y=np.ones(len(reward_idx)) * 1.05,
                mode="markers", marker=dict(color=_C[2], symbol="triangle-down", size=6),
                name="Reward",
            ))
        apply_dark(fig, height=320,
                   xaxis_title="Trial", yaxis_title="Value",
                   legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
        return fig

    # ------------------------------------------------------------------
    # TD Learning
    # ------------------------------------------------------------------
    @app.callback(
        Output("rl-td-fig", "figure"),
        Output("rl-td-bar-fig", "figure"),
        Input("rl-td-alpha-slider", "value"),
        Input("rl-td-gamma-slider", "value"),
        Input("rl-td-episodes-slider", "value"),
        prevent_initial_call=True,
    )
    def update_td(alpha, gamma, n_episodes):
        r = run_td_learning(alpha=alpha, gamma=gamma, n_episodes=int(n_episodes))
        fig = go.Figure()
        for s in range(r["V_history"].shape[1] - 1):
            fig.add_trace(go.Scatter(x=r["episodes"], y=r["V_history"][:, s],
                                     mode="lines", name=f"V(s{s})",
                                     line=dict(color=_C[s % len(_C)], width=1.5)))
        apply_dark(fig, height=280,
                   xaxis_title="Episode", yaxis_title="V(s)",
                   legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))

        v_final = r["V_final"]
        fig_bar = go.Figure(go.Bar(
            x=[f"s{i}" for i in range(len(v_final))],
            y=v_final,
            marker_color=_C[:len(v_final)],
        ))
        apply_dark(fig_bar, height=180, xaxis_title="State", yaxis_title="V(s)")
        return fig, fig_bar

    # ------------------------------------------------------------------
    # Actor-Critic
    # ------------------------------------------------------------------
    @app.callback(
        Output("rl-ac-fig", "figure"),
        Output("rl-ac-reward-fig", "figure"),
        Input("rl-ac-alphav-slider", "value"),
        Input("rl-ac-alphapi-slider", "value"),
        Input("rl-ac-gamma-slider", "value"),
        prevent_initial_call=True,
    )
    def update_ac(alpha_v, alpha_pi, gamma):
        r = run_actor_critic(alpha_v=alpha_v, alpha_pi=alpha_pi, gamma=gamma)
        fig = go.Figure()
        for s in range(r["V_history"].shape[1] - 1):
            fig.add_trace(go.Scatter(x=r["episodes"], y=r["V_history"][:, s],
                                     mode="lines", name=f"V(s{s})",
                                     line=dict(color=_C[s % len(_C)], width=1.5)))
        apply_dark(fig, height=240,
                   xaxis_title="Episode", yaxis_title="V(s)",
                   legend=dict(orientation="h", y=-0.3, bgcolor="rgba(0,0,0,0)"))

        fig_r = go.Figure(go.Scatter(x=r["episodes"], y=r["reward_per_episode"], mode="lines",
                                     line=dict(color=_C[2], width=2)))
        apply_dark(fig_r, height=180, xaxis_title="Episode", yaxis_title="Reward")
        return fig, fig_r

    # ------------------------------------------------------------------
    # Bandit
    # ------------------------------------------------------------------
    @app.callback(
        Output("rl-bandit-fig", "figure"),
        Output("rl-bandit-counts-fig", "figure"),
        Input("rl-bandit-eps-slider", "value"),
        Input("rl-bandit-arms-slider", "value"),
        Input("rl-bandit-trials-slider", "value"),
        prevent_initial_call=True,
    )
    def update_bandit(eps, n_arms, n_trials):
        r = run_bandit(n_arms=int(n_arms), n_trials=int(n_trials), epsilon=eps)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r["trials"], y=r["regret_eps"], mode="lines",
                                 line=dict(color=_C[0], width=2), name=f"ε-greedy (ε={eps})"))
        fig.add_trace(go.Scatter(x=r["trials"], y=r["regret_ucb"], mode="lines",
                                 line=dict(color=_C[2], width=2), name="UCB1"))
        apply_dark(fig, height=280,
                   xaxis_title="Trial", yaxis_title="Cumulative regret",
                   legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))

        arm_names = [f"Arm {i} (p={r['true_means'][i]:.2f})" for i in range(int(n_arms))]
        fig_counts = go.Figure()
        fig_counts.add_trace(go.Bar(x=arm_names, y=r["arm_counts_eps"], name="ε-greedy",
                                    marker_color=_C[0], opacity=0.7))
        fig_counts.add_trace(go.Bar(x=arm_names, y=r["arm_counts_ucb"], name="UCB1",
                                    marker_color=_C[2], opacity=0.7))
        apply_dark(fig_counts, height=200,
                   xaxis_title="Arm", yaxis_title="Pulls",
                   barmode="group",
                   legend=dict(orientation="h", y=-0.35, bgcolor="rgba(0,0,0,0)"))
        return fig, fig_counts

    # ------------------------------------------------------------------
    # Code editors
    # ------------------------------------------------------------------
    @app.callback(
        Output("rl-rw-output", "children"),
        Input("rl-rw-run-btn", "n_clicks"),
        State("rl-rw-editor", "value"),
        prevent_initial_call=True,
    )
    def run_rw_code(_, code):
        return execute_code(code, {"run_rescorla_wagner": run_rescorla_wagner})

    @app.callback(
        Output("rl-td-output", "children"),
        Input("rl-td-run-btn", "n_clicks"),
        State("rl-td-editor", "value"),
        prevent_initial_call=True,
    )
    def run_td_code(_, code):
        return execute_code(code, {"run_td_learning": run_td_learning})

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
