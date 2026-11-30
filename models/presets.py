"""
models/presets.py — Named presets and equation-step reordering for every model.

Called after all model files have registered their records.
Equation steps must follow DIRECTION.md: step 1 = simplest piece, each step adds one term.
Presets provide 2–3 named parameter configurations per model.

This file is imported at the bottom of registry.py.
"""

from __future__ import annotations
from models.registry import get, EquationStep


def _patch(model_id: str, presets=None, equation_steps=None) -> None:
    rec = get(model_id)
    if rec is None:
        return
    if presets is not None:
        rec.presets = presets
    if equation_steps is not None:
        rec.equation_steps = equation_steps


# ===========================================================================
# Psychometric Function
# ===========================================================================
_patch("psychometric",
    presets=[
        {"label": "2-AFC default", "params": {"alpha": 5, "beta": 1.5, "gamma": 0.5, "lapse": 0.02}},
        {"label": "Yes/No task",   "params": {"alpha": 5, "beta": 1.5, "gamma": 0.0, "lapse": 0.02}},
        {"label": "Broad spread",  "params": {"alpha": 5, "beta": 6.0, "gamma": 0.5, "lapse": 0.05}},
    ],
    equation_steps=[
        EquationStep(
            r"\Phi(z) = \frac{1}{2}\!\left[1 + \text{erf}\!\left(\frac{z}{\sqrt{2}}\right)\right]",
            "Φ is the cumulative normal: maps any number z to a probability between 0 and 1.",
        ),
        EquationStep(
            r"z = \frac{x - \alpha}{\beta}",
            "z-score: how many spread-widths (β) the stimulus x is above threshold α. "
            "At x = α, z = 0 and Φ = 0.5.",
        ),
        EquationStep(
            r"P(x) = \gamma + (1 - \gamma - \lambda) \cdot \Phi\!\left(\frac{x - \alpha}{\beta}\right)",
            "Full function: add the guess-rate floor γ and subtract the lapse-rate ceiling λ. "
            "P ranges from γ to 1 − λ.",
        ),
    ],
)

# ===========================================================================
# SDT 2-AFC
# ===========================================================================
_patch("sdt_2afc",
    presets=[
        {"label": "Low sensitivity",  "params": {"s": 0.2}},
        {"label": "Default",          "params": {"s": 0.5}},
        {"label": "High sensitivity", "params": {"s": 2.0}},
    ],
    equation_steps=[
        EquationStep(
            r"d' = s \cdot x",
            "d' (d-prime) measures sensitivity. It is the signal-to-noise ratio at signal strength x, "
            "scaled by sensitivity s.",
        ),
        EquationStep(
            r"P(\text{correct}) = \Phi\!\left(\frac{d'}{\sqrt{2}}\right)",
            "In a two-alternative forced-choice task, accuracy depends only on d'. "
            "The √2 comes from comparing two independent Gaussian samples.",
        ),
    ],
)

# ===========================================================================
# Weber–Fechner
# ===========================================================================
_patch("weber_fechner",
    presets=[
        {"label": "Bright light",   "params": {"k": 10, "x0": 1}},
        {"label": "Quiet room",     "params": {"k": 5,  "x0": 5}},
        {"label": "Tactile (high)", "params": {"k": 20, "x0": 2}},
    ],
    equation_steps=[
        EquationStep(
            r"\Delta I / I = \text{const}  \quad \text{(Weber's law)}",
            "Weber's observation: the smallest detectable change ΔI is a constant fraction of I. "
            "This is the foundation for the logarithmic law.",
        ),
        EquationStep(
            r"dS = C \cdot \frac{dI}{I}",
            "Fechner's step: each equal ratio increase in intensity adds the same increment to sensation. "
            "Integrating this gives a logarithm.",
        ),
        EquationStep(
            r"S = k \cdot \ln\!\left(\frac{x}{x_0}\right) \quad (x \ge x_0)",
            "Final form: sensation S is k times the natural log of intensity over threshold. "
            "Below threshold (x < x₀), S = 0.",
        ),
    ],
)

# ===========================================================================
# Stevens' Power Law
# ===========================================================================
_patch("stevens_power",
    presets=[
        {"label": "Loudness (n=0.67)",  "params": {"k": 1, "n": 0.67}},
        {"label": "Brightness (n=0.33)","params": {"k": 1, "n": 0.33}},
        {"label": "Electric shock (n=3.5)", "params": {"k": 0.1, "n": 3.5}},
    ],
    equation_steps=[
        EquationStep(
            r"\psi = k \cdot x^n",
            "Perceived magnitude ψ is intensity x raised to the power n, then scaled by k.",
        ),
        EquationStep(
            r"\log \psi = \log k + n \cdot \log x",
            "In log-log coordinates this is a straight line with slope n — "
            "the empirical test for the power law.",
        ),
        EquationStep(
            r"n < 1 \Rightarrow \text{compressive},\quad n > 1 \Rightarrow \text{expansive}",
            "The exponent determines the curvature: compressive for most senses "
            "(brightness, loudness), expansive for pain (electric shock ≈ 3.5).",
        ),
    ],
)

# ===========================================================================
# Softmax Choice
# ===========================================================================
_patch("softmax_choice",
    presets=[
        {"label": "Near-deterministic", "params": {"tau": 0.2, "b": 0}},
        {"label": "Default",            "params": {"tau": 1.0, "b": 0}},
        {"label": "Near-random",        "params": {"tau": 8.0, "b": 0}},
    ],
    equation_steps=[
        EquationStep(
            r"x = V_A - V_B",
            "x is the value advantage of option A over B — the input to the choice function.",
        ),
        EquationStep(
            r"P(\text{choose A}) = \sigma\!\left(\frac{x - b}{\tau}\right)",
            "σ is the logistic (sigmoid) function. τ controls how deterministic the choice is; "
            "b is the indifference point.",
        ),
        EquationStep(
            r"\sigma(z) = \frac{1}{1 + e^{-z}}",
            "The logistic function: maps any real number to (0, 1). "
            "At z = 0, P = 0.5 (indifference). At large positive z, P → 1.",
        ),
    ],
)

# ===========================================================================
# Hyperbolic Discounting
# ===========================================================================
_patch("hyperbolic_discount",
    presets=[
        {"label": "Patient (k=0.01)",   "params": {"A": 100, "k": 0.01}},
        {"label": "Default (k=0.05)",   "params": {"A": 100, "k": 0.05}},
        {"label": "Impulsive (k=0.5)",  "params": {"A": 100, "k": 0.5}},
    ],
    equation_steps=[
        EquationStep(
            r"V(D) = \frac{A}{1 + k \cdot D}",
            "Subjective value V(D): reward A divided by (1 + k×D). "
            "At D = 0, V = A. As D grows, V falls steeply then slowly.",
        ),
        EquationStep(
            r"D_{1/2} = \frac{1}{k}",
            "Half-life: the delay at which V = A/2. "
            "High k → short half-life → steep discounting.",
        ),
    ],
)

# ===========================================================================
# Exponential Discounting
# ===========================================================================
_patch("exponential_discount",
    presets=[
        {"label": "Patient (k=0.01)",  "params": {"A": 100, "k": 0.01}},
        {"label": "Default (k=0.05)",  "params": {"A": 100, "k": 0.05}},
        {"label": "Impulsive (k=0.5)", "params": {"A": 100, "k": 0.5}},
    ],
    equation_steps=[
        EquationStep(
            r"V(D) = A \cdot e^{-k D}",
            "Value V(D) falls by a constant proportion per unit of delay. "
            "Each added unit multiplies V by e^{-k}.",
        ),
        EquationStep(
            r"\ln V = \ln A - k D",
            "In semi-log coordinates (ln V vs D) this is a straight line with slope −k. "
            "If data are linear here, discounting is exponential.",
        ),
    ],
)

# ===========================================================================
# Prospect Theory
# ===========================================================================
_patch("prospect_value",
    presets=[
        {"label": "Tversky & Kahneman 1992", "params": {"alpha": 0.88, "beta": 0.88, "lam": 2.25}},
        {"label": "No loss aversion",         "params": {"alpha": 0.88, "beta": 0.88, "lam": 1.0}},
        {"label": "Linear (expected value)",  "params": {"alpha": 1.0,  "beta": 1.0,  "lam": 1.0}},
    ],
    equation_steps=[
        EquationStep(
            r"v(x) = x^\alpha \quad (x \ge 0)",
            "For gains: a power function with α < 1 produces diminishing sensitivity — "
            "each extra pound feels less valuable.",
        ),
        EquationStep(
            r"v(x) = -\lambda \cdot (-x)^\beta \quad (x < 0)",
            "For losses: mirror power function scaled by λ. "
            "λ > 1 means losses loom larger than equal gains.",
        ),
        EquationStep(
            r"\lambda \approx 2.25,\; \alpha \approx \beta \approx 0.88",
            "Empirical estimates from Tversky & Kahneman (1992). "
            "Individual differences are large.",
        ),
    ],
)

# ===========================================================================
# Hick–Hyman
# ===========================================================================
_patch("hick_hyman",
    presets=[
        {"label": "Fast processor",  "params": {"a": 100, "b": 100}},
        {"label": "Default",         "params": {"a": 200, "b": 150}},
        {"label": "High uncertainty","params": {"a": 200, "b": 300}},
    ],
    equation_steps=[
        EquationStep(
            r"H = \log_2(n)",
            "Information H in bits needed to identify one of n equally likely alternatives. "
            "Each doubling of n adds 1 bit.",
        ),
        EquationStep(
            r"\mathrm{RT} = a + b \cdot \log_2(n + 1)",
            "Reaction time is base time a plus b milliseconds per bit of stimulus information. "
            "The +1 handles n = 1 (simple reaction time, 0 bits).",
        ),
    ],
)

# ===========================================================================
# Fitts' Law
# ===========================================================================
_patch("fitts_law",
    presets=[
        {"label": "Small target (W=1)", "params": {"a": 100, "b": 150, "W": 1}},
        {"label": "Default (W=2)",      "params": {"a": 100, "b": 150, "W": 2}},
        {"label": "Large target (W=10)","params": {"a": 100, "b": 150, "W": 10}},
    ],
    equation_steps=[
        EquationStep(
            r"\mathrm{ID} = \log_2\!\left(\frac{D}{W} + 1\right)",
            "Index of difficulty in bits: grows with distance D and shrinks with target width W.",
        ),
        EquationStep(
            r"\mathrm{MT} = a + b \cdot \mathrm{ID}",
            "Movement time is base time a plus b milliseconds per bit of difficulty.",
        ),
    ],
)

# ===========================================================================
# Speed–Accuracy Tradeoff
# ===========================================================================
_patch("speed_accuracy",
    presets=[
        {"label": "Fast processor", "params": {"lam": 3, "beta": 8,  "delta": 0.15}},
        {"label": "Default",        "params": {"lam": 3, "beta": 3,  "delta": 0.3}},
        {"label": "Slow processor", "params": {"lam": 3, "beta": 1,  "delta": 0.5}},
    ],
    equation_steps=[
        EquationStep(
            r"d'(t) = 0 \quad (t \le \delta)",
            "Before information onset δ, accuracy is at chance.",
        ),
        EquationStep(
            r"d'(t) = \lambda \left(1 - e^{-\beta(t - \delta)}\right) \quad (t > \delta)",
            "After δ, accuracy rises exponentially toward asymptote λ at rate β.",
        ),
    ],
)

# ===========================================================================
# Effort Discounting
# ===========================================================================
_patch("effort_discount",
    presets=[
        {"label": "Low sensitivity (k=0.1)",  "params": {"R": 100, "k": 0.1}},
        {"label": "Default (k=1)",             "params": {"R": 100, "k": 1.0}},
        {"label": "High sensitivity (k=5)",   "params": {"R": 100, "k": 5.0}},
    ],
    equation_steps=[
        EquationStep(
            r"\mathrm{SV} = R - k \cdot E^2",
            "Subjective value SV is reward R minus the quadratic effort cost k·E². "
            "Negative means the effort exceeds the reward.",
        ),
        EquationStep(
            r"E_{\max} = \sqrt{R / k}",
            "Maximum effort: set SV = 0 and solve for E. "
            "Above this, the task is not worth doing.",
        ),
    ],
)

# ===========================================================================
# Rescorla–Wagner (CogViz closed-form)
# ===========================================================================
_patch("rescorla_wagner",
    presets=[
        {"label": "Slow learner (αβ=0.05)",   "params": {"lam": 100, "ab": 0.05}},
        {"label": "Default (αβ=0.2)",          "params": {"lam": 100, "ab": 0.2}},
        {"label": "Fast learner (αβ=0.6)",     "params": {"lam": 100, "ab": 0.6}},
    ],
    equation_steps=[
        EquationStep(
            r"\Delta V = \alpha\beta(\lambda - V)",
            "Change in V: proportional to the prediction error (λ − V). "
            "αβ is the learning rate; λ is the maximum associative strength.",
        ),
        EquationStep(
            r"V_n = \lambda\left(1 - (1 - \alpha\beta)^n\right)",
            "Closed form after n reinforced trials starting from V₀ = 0.",
        ),
        EquationStep(
            r"V_n \xrightarrow{n \to \infty} \lambda",
            "V asymptotes toward λ as n grows — prediction error shrinks to zero.",
        ),
    ],
)

# ===========================================================================
# Ebbinghaus Savings
# ===========================================================================
_patch("ebbinghaus_savings",
    presets=[
        {"label": "Ebbinghaus original", "params": {"k": 1.84, "c": 1.25}},
        {"label": "Slower decay",        "params": {"k": 3.0,  "c": 0.8}},
        {"label": "Faster decay",        "params": {"k": 1.0,  "c": 2.0}},
    ],
    equation_steps=[
        EquationStep(
            r"(\log_{10} t)^c",
            "Take the base-10 log of time t (in minutes) and raise it to the power c. "
            "This produces the rapid initial drop followed by slow long-term forgetting.",
        ),
        EquationStep(
            r"b = \frac{100 \cdot k}{(\log_{10} t)^c + k}",
            "Savings b (%): divide 100k by the denominator term plus k. "
            "At t = 1 min, log₁₀(1) = 0 so b = 100% (perfect retention immediately).",
        ),
    ],
)

# ===========================================================================
# Power Law of Practice
# ===========================================================================
_patch("practice_power",
    presets=[
        {"label": "Novice",   "params": {"a": 300, "b": 1500, "c": 0.3}},
        {"label": "Default",  "params": {"a": 300, "b": 1000, "c": 0.5}},
        {"label": "Expert",   "params": {"a": 200, "b": 500,  "c": 0.8}},
    ],
    equation_steps=[
        EquationStep(
            r"b \cdot N^{-c}",
            "Improvement component: starts at b (N=1) and falls as N grows. "
            "c controls how fast it falls.",
        ),
        EquationStep(
            r"\mathrm{RT}(N) = a + b \cdot N^{-c}",
            "Response time: asymptote a plus the improvement component. "
            "As N → ∞, RT → a.",
        ),
        EquationStep(
            r"\log(\mathrm{RT} - a) = \log b - c \cdot \log N",
            "In log-log coordinates (after subtracting the asymptote) this is a straight line. "
            "Slope = −c; intercept = log b.",
        ),
    ],
)

# ===========================================================================
# DDM Accuracy
# ===========================================================================
_patch("ddm_accuracy",
    presets=[
        {"label": "Cautious (A=1.5)",    "params": {"A": 1.5, "k": 10}},
        {"label": "Default",             "params": {"A": 0.8, "k": 10}},
        {"label": "High sensitivity",    "params": {"A": 0.8, "k": 25}},
    ],
    equation_steps=[
        EquationStep(
            r"v = k \cdot x",
            "Drift rate v: proportional to signal strength x, scaled by sensitivity k.",
        ),
        EquationStep(
            r"P(\text{correct}) = \frac{1}{1 + e^{-2vA}}",
            "Accuracy: logistic function of the product v×A. "
            "At v = 0 (no signal), P = 0.5. As v×A grows, P → 1.",
        ),
    ],
)

# ===========================================================================
# DDM Mean RT
# ===========================================================================
_patch("ddm_rt",
    presets=[
        {"label": "Cautious (A=1.5)",  "params": {"A": 1.5, "k": 10, "TR": 0.35}},
        {"label": "Default",           "params": {"A": 0.8, "k": 10, "TR": 0.35}},
        {"label": "Long non-decision", "params": {"A": 0.8, "k": 10, "TR": 0.6}},
    ],
    equation_steps=[
        EquationStep(
            r"T_R",
            "Non-decision time T_R: encoding + motor execution. "
            "This is the floor RT cannot go below, regardless of signal strength.",
        ),
        EquationStep(
            r"\frac{A}{kx} \tanh(Akx)",
            "Decision time: falls with signal strength (kx). "
            "At zero signal, it equals A² (random walk to either boundary).",
        ),
        EquationStep(
            r"\mathrm{RT} = \frac{A}{kx} \tanh(Akx) + T_R",
            "Full mean RT: decision time plus non-decision time.",
        ),
    ],
)

# ===========================================================================
# Existing models — presets + equation step reordering
# ===========================================================================

_patch("perceptron",
    presets=[
        {"label": "Fast learner",  "params": {"lr": 0.3, "n_epochs": 10}},
        {"label": "Default",       "params": {"lr": 0.1, "n_epochs": 20}},
        {"label": "Slow learner",  "params": {"lr": 0.01,"n_epochs": 50}},
    ],
    equation_steps=[
        EquationStep(
            r"\hat{y} = \mathbf{1}[\mathbf{w}^T \mathbf{x} + b \ge 0]",
            "Output is 1 if the weighted sum of inputs plus bias is non-negative, else 0.",
        ),
        EquationStep(
            r"\delta = \alpha (y - \hat{y})",
            "Error signal δ: difference between true label y and prediction ŷ, scaled by α.",
        ),
        EquationStep(
            r"\mathbf{w} \leftarrow \mathbf{w} + \delta \mathbf{x},\quad b \leftarrow b + \delta",
            "Weight update: add δ × input. No change when correct (δ = 0).",
        ),
    ],
)

_patch("mlp_backprop",
    presets=[
        {"label": "Small network (H=2)", "params": {"lr": 0.1, "n_epochs": 2000, "hidden": 2}},
        {"label": "Default (H=4)",       "params": {"lr": 0.1, "n_epochs": 2000, "hidden": 4}},
        {"label": "Large network (H=16)","params": {"lr": 0.05,"n_epochs": 2000, "hidden": 16}},
    ],
)

_patch("hopfield_network",
    presets=[
        {"label": "1 pattern, low noise", "params": {"n_patterns": 1, "noise": 0.1, "n_steps": 20}},
        {"label": "Default (3 patterns)", "params": {"n_patterns": 3, "noise": 0.2, "n_steps": 20}},
        {"label": "Near capacity (5 p.)", "params": {"n_patterns": 5, "noise": 0.2, "n_steps": 20}},
    ],
)

_patch("hodgkin_huxley",
    presets=[
        {"label": "Sub-threshold (I=4)",    "params": {"I_ext": 4,  "gNa": 120, "gK": 36}},
        {"label": "Default (I=10)",         "params": {"I_ext": 10, "gNa": 120, "gK": 36}},
        {"label": "High frequency (I=18)", "params": {"I_ext": 18, "gNa": 120, "gK": 36}},
    ],
)

_patch("lif_neuron",
    presets=[
        {"label": "Sub-threshold (I=10)", "params": {"I_ext": 10, "tau_m": 20, "V_thresh": -55}},
        {"label": "Default (I=20)",       "params": {"I_ext": 20, "tau_m": 20, "V_thresh": -55}},
        {"label": "High rate (I=40)",     "params": {"I_ext": 40, "tau_m": 20, "V_thresh": -55}},
    ],
)

_patch("wilson_cowan",
    presets=[
        {"label": "Fixed point",    "params": {"c_ee": 8,  "c_ei": 4, "c_ie": 10, "c_ii": 8,  "I_e": 1.0}},
        {"label": "Default (osc.)", "params": {"c_ee": 12, "c_ei": 4, "c_ie": 13, "c_ii": 11, "I_e": 1.25}},
        {"label": "High drive",     "params": {"c_ee": 12, "c_ei": 4, "c_ie": 13, "c_ii": 11, "I_e": 2.5}},
    ],
)

_patch("gaussian_inference",
    presets=[
        {"label": "Wide prior",     "params": {"prior_mean": 0, "prior_std": 4, "lik_std": 1, "obs": 3}},
        {"label": "Default",        "params": {"prior_mean": 0, "prior_std": 2, "lik_std": 1, "obs": 3}},
        {"label": "Noisy sensor",   "params": {"prior_mean": 0, "prior_std": 2, "lik_std": 4, "obs": 3}},
    ],
)

_patch("kalman_filter",
    presets=[
        {"label": "Stable signal (Q=0.1)", "params": {"Q": 0.1,  "R": 2}},
        {"label": "Default",               "params": {"Q": 0.5,  "R": 2}},
        {"label": "Very noisy obs.",        "params": {"Q": 0.5,  "R": 8}},
    ],
)

_patch("predictive_coding",
    presets=[
        {"label": "Slow updates",   "params": {"alpha_pred": 0.02, "alpha_err": 0.15}},
        {"label": "Default",        "params": {"alpha_pred": 0.1,  "alpha_err": 0.3}},
        {"label": "Fast updates",   "params": {"alpha_pred": 0.3,  "alpha_err": 0.7}},
    ],
)

_patch("belief_updating",
    presets=[
        {"label": "Few trials (N=8)",    "params": {"n_obs": 8,  "true_state": 2}},
        {"label": "Default (N=20)",      "params": {"n_obs": 20, "true_state": 2}},
        {"label": "Many trials (N=40)",  "params": {"n_obs": 40, "true_state": 2}},
    ],
)

_patch("rescorla_wagner_sim",
    presets=[
        {"label": "Low reward prob. (p=0.3)", "params": {"alpha": 0.1, "n_trials": 80, "reward_prob": 0.3}},
        {"label": "Default (p=0.7)",          "params": {"alpha": 0.1, "n_trials": 80, "reward_prob": 0.7}},
        {"label": "Partial extinction",       "params": {"alpha": 0.1, "n_trials": 80, "reward_prob": 0.5}},
    ],
)

_patch("td_learning",
    presets=[
        {"label": "Low discount (γ=0.6)", "params": {"alpha": 0.1, "gamma": 0.6, "n_episodes": 200}},
        {"label": "Default (γ=0.9)",      "params": {"alpha": 0.1, "gamma": 0.9, "n_episodes": 200}},
        {"label": "No discount (γ=1.0)",  "params": {"alpha": 0.1, "gamma": 1.0, "n_episodes": 200}},
    ],
)

_patch("actor_critic",
    presets=[
        {"label": "Slow actor",   "params": {"alpha_v": 0.1, "alpha_pi": 0.005, "gamma": 0.9}},
        {"label": "Default",      "params": {"alpha_v": 0.1, "alpha_pi": 0.05,  "gamma": 0.9}},
        {"label": "Fast actor",   "params": {"alpha_v": 0.1, "alpha_pi": 0.15,  "gamma": 0.9}},
    ],
)

_patch("multi_armed_bandit",
    presets=[
        {"label": "Low ε (exploit)", "params": {"epsilon": 0.01, "n_arms": 5, "n_trials": 500}},
        {"label": "Default (ε=0.1)", "params": {"epsilon": 0.1,  "n_arms": 5, "n_trials": 500}},
        {"label": "High ε (explore)","params": {"epsilon": 0.4,  "n_arms": 5, "n_trials": 500}},
    ],
)

_patch("rate_network",
    presets=[
        {"label": "Low E-E",      "params": {"w_ee": 0.8, "w_ii": 0.8, "tau": 10, "i_ext": 1}},
        {"label": "Default",      "params": {"w_ee": 1.5, "w_ii": 0.8, "tau": 10, "i_ext": 1}},
        {"label": "Strong E-E",   "params": {"w_ee": 2.5, "w_ii": 0.8, "tau": 10, "i_ext": 1}},
    ],
)
