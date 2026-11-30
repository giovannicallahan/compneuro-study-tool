"""Reinforcement Learning module — Dash layout (dark, dropdown)."""

import numpy as np
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import dcc, html

from components.code_editor import make_code_editor
from components.hint_panel import make_hint_panel
from components.parameter_panel import make_parameter_panel
from components.reference_panel import make_reference_card
from components.dark_theme import apply_dark
from content.reinforcement_learning import (
    MODULE_INTRO, RW_TEXT, TD_TEXT, AC_TEXT, BANDIT_TEXT, REFERENCES, EXERCISES,
)
from modules.reinforcement_learning.simulations import (
    run_rescorla_wagner, run_td_learning, run_actor_critic, run_bandit,
)

_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]

SUBTOPIC_OPTIONS = [
    {"label": "🧪 Rescorla-Wagner",    "value": "rw"},
    {"label": "⏱ TD Learning",         "value": "td"},
    {"label": "🎭 Actor-Critic",        "value": "ac"},
    {"label": "🎰 Multi-Armed Bandit",  "value": "bandit"},
]


# ── Static figure builders (used for initial render) ───────────────────────

def _rw_fig():
    r = run_rescorla_wagner()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["trials"], y=r["V"], mode="lines",
                             line=dict(color=_C[0], width=2), name="V (associative strength)"))
    fig.add_trace(go.Scatter(x=r["trials"], y=r["delta"], mode="lines",
                             line=dict(color=_C[1], width=1.5, dash="dash"), name="δ (prediction error)"))
    reward_idx = np.where(r["rewards"] == 1)[0]
    if len(reward_idx):
        fig.add_trace(go.Scatter(x=reward_idx, y=np.ones(len(reward_idx)) * 1.05, mode="markers",
                                 marker=dict(color=_C[2], symbol="triangle-down", size=6),
                                 name="Reward"))
    apply_dark(fig, height=320,
               xaxis_title="Trial", yaxis_title="Value",
               legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    return fig


def _td_fig():
    r = run_td_learning()
    fig = go.Figure()
    for s in range(r["V_history"].shape[1] - 1):
        fig.add_trace(go.Scatter(x=r["episodes"], y=r["V_history"][:, s],
                                 mode="lines", name=f"V(s{s})",
                                 line=dict(color=_C[s % len(_C)], width=1.5)))
    apply_dark(fig, height=300,
               xaxis_title="Episode", yaxis_title="V(s)",
               legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    return fig


def _td_bar_fig():
    r = run_td_learning()
    v_final = r["V_final"]
    fig = go.Figure(go.Bar(
        x=[f"s{i}" for i in range(len(v_final))],
        y=v_final,
        marker_color=_C[:len(v_final)],
    ))
    apply_dark(fig, height=180, xaxis_title="State", yaxis_title="V(s)")
    return fig


def _bandit_fig():
    r = run_bandit()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["trials"], y=r["regret_eps"], mode="lines",
                             line=dict(color=_C[0], width=2), name="ε-greedy regret"))
    fig.add_trace(go.Scatter(x=r["trials"], y=r["regret_ucb"], mode="lines",
                             line=dict(color=_C[2], width=2), name="UCB1 regret"))
    apply_dark(fig, height=300,
               xaxis_title="Trial", yaxis_title="Cumulative regret",
               legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    return fig


# ── Sub-topic content builders ─────────────────────────────────────────────

def _rw_content(ex):
    rw_params = [
        {"id": "rl-rw-alpha",  "label": "Learning rate α",    "min": 0.01, "max": 0.5,  "step": 0.01, "value": 0.1,  "unit": ""},
        {"id": "rl-rw-prob",   "label": "Reward probability", "min": 0.0,  "max": 1.0,  "step": 0.05, "value": 0.7,  "unit": ""},
        {"id": "rl-rw-trials", "label": "Trials",             "min": 20,   "max": 200,  "step": 10,   "value": 80,   "unit": ""},
    ]
    rw_code = """\
# Rescorla-Wagner — modify and re-run
import numpy as np

rng = np.random.default_rng(42)
alpha = 0.1
reward_prob = 0.7
V = 0.0
V_history = []

for trial in range(80):
    r = int(rng.random() < reward_prob)
    delta = r - V
    V += alpha * delta
    V_history.append(V)

# Try extinction: no reward after trial 50
# reward_prob = 0 for trials 51-80
print(f"V after 80 trials: {V:.4f}")
print(f"V at trial 20: {V_history[19]:.4f}")
"""
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(RW_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel(rw_params),
            make_code_editor("rl-rw", rw_code),
            make_hint_panel(ex["rl-ex1"]["id"], ex["rl-ex1"]["hints"], ex["rl-ex1"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("V(t) and prediction errors δ(t)", className="section-label"),
            dcc.Graph(id="rl-rw-fig", figure=_rw_fig(), className="chart-wrapper"),
        ], md=7),
    ], className="mt-3")


def _td_content(ex):
    td_params = [
        {"id": "rl-td-alpha",    "label": "Learning rate α", "min": 0.01, "max": 0.5,  "step": 0.01, "value": 0.1,  "unit": ""},
        {"id": "rl-td-gamma",    "label": "Discount γ",      "min": 0.5,  "max": 1.0,  "step": 0.05, "value": 0.9,  "unit": ""},
        {"id": "rl-td-episodes", "label": "Episodes",        "min": 10,   "max": 500,  "step": 10,   "value": 200,  "unit": ""},
    ]
    td_code = """\
# TD(0) learning — modify and re-run
import numpy as np

V = np.zeros(5)  # 5-state chain
alpha, gamma = 0.1, 0.9

for episode in range(200):
    s = 0
    while s < 4:
        s_next = s + 1
        r = 1.0 if s_next == 4 else 0.0
        V_next = V[s_next] if s_next < 4 else 0.0
        delta = r + gamma * V_next - V[s]
        V[s] += alpha * delta
        s = s_next

print("V(s):", np.round(V, 3))
# Analytical solution: V(s) = gamma^(4-s) for deterministic chain
true_V = np.array([gamma**4, gamma**3, gamma**2, gamma**1, 0.0])
print("Exact:", np.round(true_V, 3))
"""
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(TD_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel(td_params),
            make_code_editor("rl-td", td_code),
            make_hint_panel(ex["rl-ex2"]["id"], ex["rl-ex2"]["hints"], ex["rl-ex2"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("V(s) convergence over episodes", className="section-label"),
            dcc.Graph(id="rl-td-fig", figure=_td_fig(), className="chart-wrapper"),
            html.P("Final V(s) bar chart", className="section-label mt-2"),
            dcc.Graph(id="rl-td-bar-fig", figure=_td_bar_fig()),
        ], md=7),
    ], className="mt-3")


def _ac_content(_ex):
    ac_params = [
        {"id": "rl-ac-alphav",   "label": "Critic LR α_V", "min": 0.01, "max": 0.5,  "step": 0.01,  "value": 0.1,  "unit": ""},
        {"id": "rl-ac-alphapi",  "label": "Actor LR α_π",  "min": 0.001,"max": 0.2,  "step": 0.005, "value": 0.05, "unit": ""},
        {"id": "rl-ac-gamma",    "label": "Discount γ",    "min": 0.5,  "max": 1.0,  "step": 0.05,  "value": 0.9,  "unit": ""},
    ]
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(AC_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel(ac_params),
        ], md=5),
        dbc.Col([
            html.P("Value function V(s) over episodes", className="section-label"),
            dcc.Graph(id="rl-ac-fig", figure=go.Figure(), className="chart-wrapper"),
            html.P("Reward per episode", className="section-label mt-2"),
            dcc.Graph(id="rl-ac-reward-fig", figure=go.Figure()),
        ], md=7),
    ], className="mt-3")


def _bandit_content(ex):
    bandit_params = [
        {"id": "rl-bandit-eps",    "label": "ε (exploration)",  "min": 0.0,  "max": 0.5,  "step": 0.01, "value": 0.1,  "unit": ""},
        {"id": "rl-bandit-arms",   "label": "Number of arms",   "min": 2,    "max": 10,   "step": 1,    "value": 5,    "unit": ""},
        {"id": "rl-bandit-trials", "label": "Trials",           "min": 100,  "max": 1000, "step": 50,   "value": 500,  "unit": ""},
    ]
    return dbc.Row([
        dbc.Col([
            dcc.Markdown(BANDIT_TEXT, className="explanation-text", mathjax=True),
            make_parameter_panel(bandit_params),
            make_hint_panel(ex["rl-ex3"]["id"], ex["rl-ex3"]["hints"], ex["rl-ex3"]["solution"]),
        ], md=5),
        dbc.Col([
            html.P("Cumulative regret: ε-greedy vs UCB1", className="section-label"),
            dcc.Graph(id="rl-bandit-fig", figure=_bandit_fig(), className="chart-wrapper"),
            html.P("Arm selection frequency", className="section-label mt-2"),
            dcc.Graph(id="rl-bandit-counts-fig", figure=go.Figure()),
        ], md=7),
    ], className="mt-3")


def render() -> html.Div:
    ex = {e["id"]: e for e in EXERCISES}
    return html.Div([
        html.H2("🏆 Reinforcement Learning", className="module-title"),
        html.P("Reward learning, prediction errors, and the neuroscience of dopamine.",
               className="module-subtitle"),
        dcc.Markdown(MODULE_INTRO, className="explanation-text mb-3"),
        html.Hr(style={"borderColor": "#30363d"}),
        html.Div([
            html.P("Select sub-topic", className="section-label"),
            dbc.Select(id="rl-subtopic-select", options=SUBTOPIC_OPTIONS, value="rw",
                       className="subtopic-select"),
        ], className="mb-3"),
        html.Div(id="rl-subtopic-content", children=_rw_content(ex)),
        html.Hr(style={"borderColor": "#30363d"}),
        make_reference_card(REFERENCES),
    ])
