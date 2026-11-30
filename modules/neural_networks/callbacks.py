"""Neural Networks module — Dash callbacks."""

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State

from components.code_editor import execute_code
from components.dark_theme import apply_dark
from components.hint_panel import render_hints, render_solution
from modules.neural_networks.simulations import (
    make_linearly_separable_data, run_perceptron,
    make_hopfield_patterns, add_noise, run_hopfield,
    make_rate_network_weights, run_rate_network, run_mlp_xor,
)
from modules.neural_networks.exercises import EXERCISES

_EX = {e["id"]: e for e in EXERCISES}
_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]


def register(app):
    # ── Dropdown → sub-topic content swap ─────────────────────────────
    @app.callback(
        Output("nn-subtopic-content", "children"),
        Input("nn-subtopic-select", "value"),
        prevent_initial_call=True,
    )
    def swap_subtopic(value):
        from modules.neural_networks.layout import (
            _perc_content, _mlp_content, _hopfield_content, _rate_content,
        )
        ex = {e["id"]: e for e in EXERCISES}
        if value == "perceptron":
            return _perc_content(ex)
        elif value == "mlp":
            return _mlp_content()
        elif value == "hopfield":
            return _hopfield_content(ex)
        else:
            return _rate_content(ex)

    # ── Perceptron sliders ─────────────────────────────────────────────
    @app.callback(
        Output("nn-perc-fig", "figure"),
        Output("nn-perc-acc-fig", "figure"),
        Input("nn-perc-lr-slider", "value"),
        Input("nn-perc-epochs-slider", "value"),
        prevent_initial_call=True,
    )
    def update_perceptron(lr, n_epochs):
        X, y = make_linearly_separable_data()
        result = run_perceptron(X, y, lr=lr, n_epochs=int(n_epochs))
        w, b = result["weights_history"][-1]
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

        acc = result["accuracy_history"]
        fig_acc = go.Figure(go.Scatter(x=list(range(1, len(acc)+1)), y=acc,
                                       mode="lines+markers", line=dict(color=_C[2], width=2)))
        apply_dark(fig_acc, height=200, xaxis_title="Epoch", yaxis_title="Accuracy",
                   yaxis=dict(range=[0, 1.05], gridcolor="#30363d"))
        return fig, fig_acc

    # ── MLP sliders ────────────────────────────────────────────────────
    @app.callback(
        Output("nn-mlp-fig", "figure"),
        Output("nn-mlp-results", "children"),
        Input("nn-mlp-lr-slider", "value"),
        Input("nn-mlp-epochs-slider", "value"),
        Input("nn-mlp-hidden-slider", "value"),
        prevent_initial_call=True,
    )
    def update_mlp(lr, n_epochs, hidden):
        result = run_mlp_xor(lr=lr, n_epochs=int(n_epochs), hidden_size=int(hidden))
        fig = go.Figure(go.Scatter(y=result["loss_history"], mode="lines",
                                   line=dict(color=_C[0], width=2)))
        apply_dark(fig, height=360, xaxis_title="Epoch", yaxis_title="MSE Loss")
        from dash import html
        preds = result["predictions"]
        summary = html.Div([
            html.P(f"Loss: {result['final_loss']:.5f} | Accuracy: {result['final_accuracy']:.0%}",
                   style={"fontSize": "0.88rem", "color": "#e6edf3"}),
            html.P(f"Outputs: {', '.join(f'{p:.3f}' for p in preds)}  (expect: 0, 1, 1, 0)",
                   style={"fontSize": "0.85rem", "color": "#8b949e"}),
        ])
        return fig, summary

    # ── Hopfield sliders ───────────────────────────────────────────────
    @app.callback(
        Output("nn-hop-fig", "figure"),
        Output("nn-hop-energy-fig", "figure"),
        Input("nn-hop-patterns-slider", "value"),
        Input("nn-hop-noise-slider", "value"),
        Input("nn-hop-steps-slider", "value"),
        prevent_initial_call=True,
    )
    def update_hopfield(n_patterns, noise_frac, n_steps):
        from components.dark_theme import DARK_LAYOUT
        patterns = make_hopfield_patterns(n_patterns=int(n_patterns), N=25)
        probe = add_noise(patterns[0], noise_frac=noise_frac)
        result = run_hopfield(patterns, probe, n_steps=int(n_steps))
        traj = result["trajectory"]

        fig_hm = go.Figure(go.Heatmap(z=traj, colorscale=[[0, _C[1]], [1, _C[0]]],
                                      showscale=False, xgap=1, ygap=1))
        apply_dark(fig_hm, height=280, xaxis_title="Neuron", yaxis_title="Update step")

        n_s, N = traj.shape
        steps = np.arange(n_s)
        overlaps = np.array([np.dot(traj[i], patterns[0]) / N for i in range(n_s)])
        energy = result["energy"]
        fig_3d = go.Figure(go.Scatter3d(
            x=steps, y=overlaps, z=energy, mode="lines+markers",
            line=dict(color=energy, colorscale="Viridis", width=4),
            marker=dict(size=3, color=energy, colorscale="Viridis"),
        ))
        fig_3d.update_layout(
            **{k: v for k, v in DARK_LAYOUT.items() if k not in ("xaxis", "yaxis")},
            height=360,
            scene=dict(
                xaxis=dict(title="Step", backgroundcolor="#0d1117", gridcolor="#30363d"),
                yaxis=dict(title="Overlap", backgroundcolor="#0d1117", gridcolor="#30363d"),
                zaxis=dict(title="Energy", backgroundcolor="#0d1117", gridcolor="#30363d"),
                bgcolor="#0d1117",
            ),
        )
        return fig_hm, fig_3d

    # ── Rate network sliders ───────────────────────────────────────────
    @app.callback(
        Output("nn-rate-fig", "figure"),
        Input("nn-rate-wee-slider", "value"),
        Input("nn-rate-wii-slider", "value"),
        Input("nn-rate-tau-slider", "value"),
        Input("nn-rate-iext-slider", "value"),
        prevent_initial_call=True,
    )
    def update_rate_network(w_ee, w_ii, tau, i_ext):
        W = make_rate_network_weights(N=5, w_ee=w_ee, w_ii=w_ii)
        I_ext = np.array([i_ext, 0., 0., 0., 0.])
        result = run_rate_network(W, tau=tau, I_ext=I_ext, T=500.)
        fig = go.Figure()
        for i in range(result["r"].shape[1]):
            fig.add_trace(go.Scatter(x=result["t"], y=result["r"][:, i],
                                     mode="lines", name=f"Unit {i+1}",
                                     line=dict(color=_C[i % len(_C)], width=1.5)))
        apply_dark(fig, height=360, xaxis_title="Time (ms)", yaxis_title="Firing rate",
                   legend=dict(orientation="h", y=-0.22, bgcolor="rgba(0,0,0,0)"))
        return fig

    # ── Code editors ───────────────────────────────────────────────────
    @app.callback(
        Output("nn-perc-output", "children"),
        Input("nn-perc-run-btn", "n_clicks"),
        State("nn-perc-editor", "value"),
        prevent_initial_call=True,
    )
    def run_perc_code(_, code):
        X, y = make_linearly_separable_data()
        return execute_code(code, {
            "X": X, "y": y,
            "make_linearly_separable_data": make_linearly_separable_data,
        })

    @app.callback(
        Output("nn-hop-output", "children"),
        Input("nn-hop-run-btn", "n_clicks"),
        State("nn-hop-editor", "value"),
        prevent_initial_call=True,
    )
    def run_hop_code(_, code):
        return execute_code(code, {
            "make_hopfield_patterns": make_hopfield_patterns,
            "add_noise": add_noise,
        })

    # ── Hint panels ────────────────────────────────────────────────────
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
