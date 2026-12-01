"""
models/cogviz_models.py — All 17 CogViz models registered.

Formulas, parameter ranges, defaults, and x/y ranges must exactly match
the evaluators in reference/cogviz_models_extract.py so that the curve on
the CompNeuro page equals CogViz's evaluator at every set of parameters.
"""

from __future__ import annotations

import math
import numpy as np

from models.registry import ModelRecord, ParamSpec, EquationStep, register


# ---------------------------------------------------------------------------
# Shared maths helpers (identical to CogViz evaluators)
# ---------------------------------------------------------------------------

def _phi(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _safe_exp(z: float) -> float:
    return math.exp(max(-700.0, min(700.0, z)))


# ---------------------------------------------------------------------------
# Shared simulate builder
# ---------------------------------------------------------------------------

def _xy_simulate(evaluator, x_min: float, x_max: float, n: int = 300, caption_fn=None):
    """Return a simulate() function that evaluates `evaluator(x, params)` on a grid.

    caption_fn(params, ys) -> str  — optional; produces the figure caption.
    """
    def simulate(params: dict) -> dict:
        xs = np.linspace(x_min, x_max, n)
        ys = np.array([evaluator(float(x), params) for x in xs])
        caption = caption_fn(params, ys) if caption_fn is not None else ""
        return {"x": xs, "y": ys, "caption": caption}
    return simulate


# ===========================================================================
# 1. Psychometric Function
# ===========================================================================

def _psych_eval(x, p):
    return p["gamma"] + (1 - p["gamma"] - p["lapse"]) * _phi((x - p["alpha"]) / p["beta"])


def _psych_sim(params):
    alpha, beta = params["alpha"], params["beta"]
    span = max(4 * beta, 3.0)
    # Fixed window (-5 to 15) so moving a slider visibly moves the curve;
    # the window only widens when the curve would leave it.
    xs = np.linspace(min(-5.0, alpha - span), max(15.0, alpha + span), 400)
    ys = np.array([_psych_eval(float(xi), params) for xi in xs])
    mid_p = _psych_eval(float(alpha), params)
    caption = (
        f"The curve crosses its halfway point at a stimulus level of {alpha:.1f} "
        f"and rises from {params['gamma']*100:.0f}% to {(1 - params['lapse'])*100:.0f}% correct "
        f"over a range of about {4*beta:.1f} intensity units."
    )
    return {"x": xs, "y": ys, "caption": caption}


register(ModelRecord(
    id="psychometric",
    name="Psychometric Function",
    family="Perception and psychophysics",
    level="intro",
    cogviz_id="psychometric",
    one_line="The S-shaped curve relating stimulus intensity to detection probability.",
    question_it_answers=(
        "As a stimulus gets stronger, how quickly does detection go from "
        "barely above guessing to nearly perfect?"
    ),
    everyday_example=(
        "Think of turning up the volume on a barely audible tone. At very low "
        "volumes you can't hear it at all; at very high volumes you always can. "
        "In between there is a rising S-shape — that is the psychometric function."
    ),
    params=[
        ParamSpec("alpha", "α", "Threshold", -50, 50, 5.0, 0.5, "",
                  "The stimulus intensity at the midpoint of the rising section.",
                  "The curve slides right — detection requires a stronger stimulus."),
        ParamSpec("beta", "β", "Spread", 0.1, 20, 1.5, 0.1, "",
                  "Controls how steep the curve is; smaller values mean a sharper rise.",
                  "The curve flattens and spreads out over a wider range of intensities."),
        ParamSpec("gamma", "γ", "Guess rate", 0, 0.5, 0.5, 0.01, "",
                  "The lower floor of the curve, set by chance (0.5 in a two-alternative forced-choice task, 2-AFC, where the person must pick one of two options).",
                  "The left tail of the curve rises — chance performance is higher."),
        ParamSpec("lapse", "λ", "Lapse rate", 0, 0.1, 0.02, 0.005, "",
                  "The fraction of trials answered incorrectly even at high intensity (inattention).",
                  "The upper ceiling of the curve drops slightly."),
    ],
    simulate=_psych_sim,
    x_label="Stimulus intensity",
    y_label="P(correct)",
    equation_steps=[
        EquationStep(
            r'z = \frac{x - \alpha}{\beta}',
            'z-score: how many spread-widths (β) the stimulus x is above threshold α. At x = α, z = 0.',
        ),
        EquationStep(
            r'\Phi(z) = \frac{1}{2}\!\left[1 + \text{erf}\!\left(\frac{z}{\sqrt{2}}\right)\right]',
            'Φ is the cumulative normal: maps any number z to a probability between 0 and 1; at z = 0 it gives 0.5.',
        ),
        EquationStep(
            r'P(x) = \gamma + (1 - \gamma - \lambda) \cdot \Phi\!\left(\frac{x - \alpha}{\beta}\right)',
            'Full function: add the guess-rate floor γ and subtract the lapse-rate ceiling λ. P ranges from γ to 1 − λ.',
        ),
    ],
    assumptions=[
        "Responses at each intensity are independent of each other.",
        "The underlying sensory variable is normally distributed.",
        "Guess and lapse rates are constant across all intensities.",
    ],
    when_not_to_use=[
        "When the response curve has multiple inflection points (non-monotonic detection).",
        "When you suspect a mixture of different strategies across the session.",
        "For stimuli below absolute threshold — the function starts at γ, not at zero.",
    ],
    check_yourself=[
        {
            "q": "If the guess rate γ = 0.5 and lapse rate λ = 0.02, what is the highest P(correct) the model can predict?",
            "a": "1 − λ = 1 − 0.02 = 0.98. Even at infinite stimulus intensity, 2% of trials are still errors.",
        },
        {
            "q": "What does it mean to 'measure threshold' from a psychometric function?",
            "a": "Threshold α is read off the x-axis at the midpoint of the rising portion — usually where P = 0.75 (midway between γ = 0.5 and ceiling = 0.98 in a 2-AFC task).",
        },
        {
            "q": "If you halve β (make the spread smaller), what happens to the curve?",
            "a": "It becomes steeper — detection improves more sharply near threshold. The curve rises from chance to ceiling over a narrower range of intensities.",
        },
    ],
    expert=(
        "**Fitting the psychometric function.**  "
        "Fit by maximum likelihood using a binomial response model: "
        "each trial is a Bernoulli draw with success probability P(x).  "
        "The log-likelihood is ∑ [k·log P(xᵢ) + (n−k)·log(1−P(xᵢ))], "
        "summed over all intensity levels, where k is the number of correct responses out of n trials.\n\n"
        "**Parameter recovery.**  α and β are well-identified if you have data spanning "
        "near-chance to near-ceiling.  γ should be fixed to its theoretical value (0.5 for 2-AFC) "
        "unless you have many trials.  λ is hard to estimate reliably without a large dataset.\n\n"
        "**Common variants.**  Weibull psychometric function (uses a Weibull CDF instead of Gaussian — "
        "better for log-spaced stimuli).  "
        "Logistic function (computationally simpler, nearly identical for β not too small).  "
        "For yes/no tasks γ ≈ 0 and λ ≈ 0.02–0.05."
    ),
    references=[
        {
            "authors": "Wichmann, F. A., & Hill, N. J.",
            "year": 2001,
            "title": "The psychometric function: I. Fitting, sampling, and goodness of fit",
            "journal": "Perception & Psychophysics",
            "url": "",
        },
        {
            "authors": "Kingdom, F. A. A., & Prins, N.",
            "year": 2016,
            "title": "Psychophysics: A Practical Introduction (2nd ed.)",
            "journal": "Academic Press",
            "url": "",
        },
    ],
    presets=[
        {"label": '2-AFC default', "params": {'alpha': 5, 'beta': 1.5, 'gamma': 0.5, 'lapse': 0.02}},
        {"label": 'Yes/No task', "params": {'alpha': 5, 'beta': 1.5, 'gamma': 0.0, 'lapse': 0.02}},
        {"label": 'Broad spread', "params": {'alpha': 5, 'beta': 6.0, 'gamma': 0.5, 'lapse': 0.05}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 2. Signal Detection Theory — 2-AFC
# ===========================================================================

def _sdt_eval(x, p):
    return _phi(p["s"] * x / math.sqrt(2.0))


register(ModelRecord(
    id="sdt_2afc",
    name="Signal Detection Theory (2-AFC)",
    family="Perception and psychophysics",
    level="intro",
    cogviz_id="sdt_2afc",
    one_line="Separates how sensitive a person is from how willing they are to say 'yes'.",
    question_it_answers=(
        "Given a signal in one of two intervals, how accurately can a person pick the right one "
        "as the signal gets stronger, once you remove the effect of response bias?"
    ),
    everyday_example=(
        "Imagine comparing two cups of coffee to find which has more sugar. "
        "SDT separates whether you can truly taste the difference (sensitivity, d') "
        "from whether you guess 'cup A' or 'cup B' by default (bias). "
        "In a two-alternative forced choice, bias drops out entirely."
    ),
    params=[
        ParamSpec("s", "s", "Sensitivity per unit", 0.05, 5, 0.5, 0.05, "",
                  "d' gained per unit increase in signal strength.",
                  "The curve rises faster — accuracy improves more steeply with signal strength."),
    ],
    simulate=_xy_simulate(
        _sdt_eval, 0, 10,
        caption_fn=lambda p, ys: (
            f"At a signal strength of 5 the model predicts {_sdt_eval(5.0, p)*100:.0f}% correct, "
            f"with accuracy improving by {p['s']:.2g} d-prime units per unit of signal."
        ),
    ),
    x_label="Signal strength",
    y_label="P(correct)",
    equation_steps=[
        EquationStep(
            r"d' = s \cdot x",
            "d' (d-prime) measures sensitivity. It is the signal-to-noise ratio at signal strength x, scaled by sensitivity s.",
        ),
        EquationStep(
            r"P(\text{correct}) = \Phi\!\left(\frac{d'}{\sqrt{2}}\right)",
            "In a two-alternative forced-choice task, accuracy depends only on d'. The √2 comes from comparing two independent Gaussian samples.",
        ),
    ],
    assumptions=[
        "Signal and noise evidence are normally distributed with equal variance.",
        "d' is proportional to signal strength.",
        "The observer is unbiased between the two intervals; the formula assumes no interval preference.",
    ],
    when_not_to_use=[
        "When the equal-variance Gaussian assumption is violated (e.g., unequal ROC slopes).",
        "For yes/no tasks — use the full d' formula with criterion c instead.",
        "When the subject's strategy changes within the session.",
    ],
    check_yourself=[
        {
            "q": "What does the 2-AFC formula assume about interval bias?",
            "a": "It assumes an unbiased observer — equal preference for the two intervals. Interval bias is possible in practice but is not modelled here; use a bias-corrected version if needed.",
        },
        {
            "q": "If s = 1 and signal strength x = 2, what is d'?",
            "a": "d' = s × x = 1 × 2 = 2. This corresponds to P(correct) = Φ(2/√2) = Φ(√2) ≈ 0.921.",
        },
        {
            "q": "What would d' = 0 mean?",
            "a": "Zero sensitivity — the observer cannot distinguish signal from noise and performs at chance (P = 0.5).",
        },
    ],
    expert=(
        "**Equal vs unequal variance SDT.**  The model here assumes the signal and noise distributions "
        "have the same variance.  If they differ (empirical ROC slope ≠ 1), use da (area d') instead.  "
        "Fit by maximum likelihood on hit rate H and false-alarm rate F from yes/no data: "
        "d' = Φ⁻¹(H) − Φ⁻¹(F), criterion c = −0.5·(Φ⁻¹(H) + Φ⁻¹(F)).\n\n"
        "**ROC analysis.**  Vary criterion c across values to trace the ROC curve; area under ROC = Φ(d'/√2) = P(correct in 2-AFC).  "
        "This equivalence is a key result linking threshold and suprathreshold measures."
    ),
    references=[
        {
            "authors": "Green, D. M., & Swets, J. A.",
            "year": 1966,
            "title": "Signal Detection Theory and Psychophysics",
            "journal": "Wiley",
            "url": "",
        },
        {
            "authors": "Macmillan, N. A., & Creelman, C. D.",
            "year": 2005,
            "title": "Detection Theory: A User's Guide (2nd ed.)",
            "journal": "Lawrence Erlbaum",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Low sensitivity', "params": {'s': 0.2}},
        {"label": 'Default', "params": {'s': 0.5}},
        {"label": 'High sensitivity', "params": {'s': 2.0}},
    ],
    prerequisites=["psychometric"],
))


# ===========================================================================
# 3. Weber–Fechner Law
# ===========================================================================

def _wf_eval(x, p):
    return p["k"] * math.log(x / p["x0"]) if x >= p["x0"] else 0.0


register(ModelRecord(
    id="weber_fechner",
    name="Weber–Fechner Law",
    family="Perception and psychophysics",
    level="intro",
    cogviz_id="weber_fechner",
    one_line="Perceived intensity grows with the logarithm of physical intensity.",
    question_it_answers=(
        "If you double the physical energy of a stimulus, how much does it feel like it changed?"
    ),
    everyday_example=(
        "Adding one candle to a room with one other candle doubles the light and is very noticeable. "
        "Adding one candle to a room with a hundred barely registers. "
        "This compressive relationship is what Weber–Fechner describes."
    ),
    params=[
        ParamSpec("k", "k", "Scale", 0.1, 50, 10.0, 0.1, "",
                  "Number of sensation units added per natural-log unit of intensity.",
                  "The whole curve stretches upward — the same physical intensity feels stronger."),
        ParamSpec("x0", "x₀", "Absolute threshold", 0.1, 50, 1.0, 0.1, "",
                  "The lowest intensity that produces any sensation at all.",
                  "The curve starts rising later — a stronger stimulus is needed before anything is felt."),
    ],
    simulate=_xy_simulate(
        _wf_eval, 0, 100,
        caption_fn=lambda p, ys: (
            f"At an intensity of 100 the model predicts a sensation of {_wf_eval(100, p):.1f} units; "
            f"each ten-fold increase in intensity adds {p['k'] * math.log(10):.1f} sensation units "
            f"(scale factor {p['k']:.2g} times ln 10)."
        ),
    ),
    x_label="Stimulus intensity",
    y_label="Perceived magnitude",
    equation_steps=[
        EquationStep(
            r"\Delta I / I = \text{const}  \quad \text{(Weber's law)}",
            "Weber's observation: the smallest detectable change ΔI is a constant fraction of I. This is the foundation for the logarithmic law.",
        ),
        EquationStep(
            r'dS = C \cdot \frac{dI}{I}',
            "Fechner's step: each equal ratio increase in intensity adds the same increment to sensation. Integrating this gives a logarithm.",
        ),
        EquationStep(
            r'S = k \cdot \ln\!\left(\frac{x}{x_0}\right) \quad (x \ge x_0)',
            'Final form: sensation S is k times the natural log of intensity over threshold. Below threshold (x < x₀), S = 0.',
        ),
    ],
    assumptions=[
        "Just-noticeable differences are proportional to stimulus intensity (Weber's law).",
        "Sensation is zero at and below the absolute threshold.",
        "One scale factor k describes the whole intensity range.",
    ],
    when_not_to_use=[
        "Near the absolute threshold, where Weber's law breaks down.",
        "For continua where magnitude estimation shows a non-logarithmic relationship (use Stevens' power law instead).",
        "For modalities with expansive exponents (e.g., electric shock).",
    ],
    check_yourself=[
        {
            "q": "By how much must you increase a 100-unit stimulus to produce the same change in sensation as increasing a 10-unit stimulus by 1 unit?",
            "a": "By 10 units (Weber's law: Δx/x = constant, so Δx = k×x. At 100 units you need Δx = 10).",
        },
        {
            "q": "What is the sensation when x = e × x₀ (i.e., one natural-log unit above threshold)?",
            "a": "S = k × ln(e) = k × 1 = k. So k is the sensation added per e-fold increase in intensity.",
        },
        {
            "q": "Why does the curve flatten at high intensities?",
            "a": "Because the logarithm grows increasingly slowly — equal multiplicative increases in physical intensity produce equal additive increases in sensation, which get smaller and smaller on an absolute scale.",
        },
    ],
    expert=(
        "**Derivation from Weber's law.**  Weber observed that the just-noticeable difference (JND) "
        "ΔI satisfies ΔI/I = k (constant fraction). Treating sensation S as a continuous function "
        "and writing dS = C·(dI/I), integration gives S = C·ln(I/I₀).  "
        "Fechner identified C·ln(I₀) as the zero point of sensation.\n\n"
        "**Limitations.**  Weber's law itself fails near threshold and at very high intensities, "
        "so the logarithmic law is approximate over the middle range.  "
        "Stevens later argued for a power law from direct magnitude estimation."
    ),
    references=[
        {
            "authors": "Fechner, G. T.",
            "year": 1860,
            "title": "Elemente der Psychophysik",
            "journal": "Breitkopf & Härtel",
            "url": "",
        },
        {
            "authors": "Gescheider, G. A.",
            "year": 1997,
            "title": "Psychophysics: The Fundamentals (3rd ed.)",
            "journal": "Lawrence Erlbaum",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Bright light', "params": {'k': 10, 'x0': 1}},
        {"label": 'Quiet room', "params": {'k': 5, 'x0': 5}},
        {"label": 'Tactile (high)', "params": {'k': 20, 'x0': 2}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 4. Stevens' Power Law
# ===========================================================================

def _stevens_eval(x, p):
    return p["k"] * (max(x, 0.0) ** p["n"])


register(ModelRecord(
    id="stevens_power",
    name="Stevens' Power Law",
    family="Perception and psychophysics",
    level="intro",
    cogviz_id="stevens_power",
    one_line="Perceived magnitude is a power function of physical intensity, with an exponent that depends on the sense.",
    question_it_answers=(
        "Across a wide range of intensities, what is the mathematical shape of the relationship "
        "between physical stimulus strength and perceived magnitude?"
    ),
    everyday_example=(
        "Loudness roughly follows a power law with exponent ≈ 0.67: doubling the physical sound "
        "energy increases perceived loudness by only about 60%. "
        "Pain (electric shock) has an exponent of about 3.5 — a small physical increase "
        "feels much larger."
    ),
    params=[
        ParamSpec("k", "k", "Scale", 0.01, 10, 1.0, 0.01, "",
                  "Overall scale of the judgements; sets the height of the curve.",
                  "The whole curve shifts upward — all magnitudes are judged larger."),
        ParamSpec("n", "n", "Exponent", 0.1, 3.5, 0.67, 0.01, "",
                  "Below 1: compressive (diminishing returns). Above 1: expansive (accelerating).",
                  "The curve bends upward more steeply — small physical changes produce large perceived changes."),
    ],
    simulate=_xy_simulate(
        _stevens_eval, 0, 10,
        caption_fn=lambda p, ys: (
            f"At the highest intensity shown the perceived magnitude is {_stevens_eval(10, p):.2g} units; "
            f"doubling physical intensity multiplies perceived magnitude by {2**p['n']:.2f} "
            f"({'compressive' if p['n'] < 1 else 'expansive' if p['n'] > 1 else 'linear'})."
        ),
    ),
    x_label="Stimulus intensity",
    y_label="Perceived magnitude",
    equation_steps=[
        EquationStep(
            r'\psi = k \cdot x^n',
            'Perceived magnitude ψ is intensity x raised to the power n, then scaled by k.',
        ),
        EquationStep(
            r'\log \psi = \log k + n \cdot \log x',
            'In log-log coordinates this is a straight line with slope n — the empirical test for the power law.',
        ),
        EquationStep(
            r'n < 1 \Rightarrow \text{compressive},\quad n > 1 \Rightarrow \text{expansive}',
            'The exponent determines the curvature: compressive for most senses (brightness, loudness), expansive for pain (electric shock ≈ 3.5).',
        ),
    ],
    assumptions=[
        "Magnitude estimates are proportional to sensation (direct scaling is valid).",
        "One exponent describes the entire intensity range.",
        "No floor or ceiling effects within the tested range.",
    ],
    when_not_to_use=[
        "Near absolute threshold (log(0) is undefined).",
        "When adaptation changes the perceived scale within the session.",
        "When Weber–Fechner fits better (some modalities are well described by a logarithm).",
    ],
    check_yourself=[
        {
            "q": "If n = 0.67 and you double the physical intensity, by what factor does perceived magnitude change?",
            "a": "2^0.67 ≈ 1.59 — perception increases by about 59%, not 100%.",
        },
        {
            "q": "How would you estimate the exponent n from data?",
            "a": "Plot log(perceived magnitude) against log(stimulus intensity). The slope of the best-fit line is the exponent n.",
        },
        {
            "q": "What does it mean for a sense to have n > 1?",
            "a": "Perception is expansive: small physical increases produce disproportionately large perceived increases. This means the sense amplifies small differences.",
        },
    ],
    expert=(
        "**Direct magnitude estimation.**  Participants assign numbers to stimuli proportional to their "
        "perceived magnitude. The standard stimulus (modulus) is assigned a convenient number, and "
        "all other stimuli are scaled relative to it.  "
        "Exponents vary across studies and individuals; averaging over participants reduces noise.\n\n"
        "**Cross-modality matching.**  Instead of numbers, participants adjust one modality to match another. "
        "If both follow power laws, the matching exponent is the ratio of the two individual exponents — "
        "a test of the power law independent of numerical judgements."
    ),
    references=[
        {
            "authors": "Stevens, S. S.",
            "year": 1957,
            "title": "On the psychophysical law",
            "journal": "Psychological Review",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Loudness (n=0.67)', "params": {'k': 1, 'n': 0.67}},
        {"label": 'Brightness (n=0.33)', "params": {'k': 1, 'n': 0.33}},
        {"label": 'Electric shock (n=3.5)', "params": {'k': 0.1, 'n': 3.5}},
    ],
    prerequisites=["weber_fechner"],
))


# ===========================================================================
# 5. Softmax (Luce) Choice Rule
# ===========================================================================

def _softmax_eval(x, p):
    return 1.0 / (1.0 + _safe_exp(-(x - p["b"]) / p["tau"]))


register(ModelRecord(
    id="softmax_choice",
    name="Softmax (Luce) Choice Rule",
    family="Decision and choice",
    level="intro",
    cogviz_id="softmax_choice",
    one_line="The probability of choosing the better option as an S-shaped function of value difference.",
    question_it_answers=(
        "Given two options with different values, how likely is a person to pick the better one, "
        "and how does that probability change with choice temperature?"
    ),
    everyday_example=(
        "You prefer restaurant A to B, but sometimes go to B out of variety. "
        "A higher temperature (τ) means more random choices — you go to your preferred "
        "restaurant only slightly more often. Near zero temperature you always pick the best option."
    ),
    params=[
        ParamSpec("tau", "τ", "Temperature", 0.05, 20, 1.0, 0.05, "",
                  "Controls how deterministic choices are; near zero = always pick the best.",
                  "Choices become noisier — you pick the better option only slightly more often."),
        ParamSpec("b", "b", "Indifference point", -10, 10, 0.0, 0.1, "",
                  "Value difference at which both options are equally likely to be chosen.",
                  "The curve slides right — you need a bigger advantage before preferring option A."),
    ],
    simulate=_xy_simulate(
        _softmax_eval, -10, 10,
        caption_fn=lambda p, ys: (
            f"At the indifference point (value difference = {p['b']:.1f}) each option "
            f"is equally likely; 5 units above it P(choose A) = "
            f"{_softmax_eval(p['b']+5, p)*100:.0f}%."
        ),
    ),
    x_label="Value difference (A − B)",
    y_label="P(choose A)",
    equation_steps=[
        EquationStep(
            r'x = V_A - V_B',
            'x is the value advantage of option A over B — the input to the choice function.',
        ),
        EquationStep(
            r'P(\text{choose A}) = \sigma\!\left(\frac{x - b}{\tau}\right)',
            'σ is the logistic (sigmoid) function. τ controls how deterministic the choice is; b is the indifference point.',
        ),
        EquationStep(
            r'\sigma(z) = \frac{1}{1 + e^{-z}}',
            'The logistic function: maps any real number to (0, 1). At z = 0, P = 0.5 (indifference). At large positive z, P → 1.',
        ),
    ],
    assumptions=[
        "Choices depend only on the value difference between the two options.",
        "Independence from irrelevant alternatives (Luce's choice axiom).",
        "Temperature and indifference point are constant within the block.",
    ],
    when_not_to_use=[
        "When the choice set has more than two options and independence of irrelevant alternatives is violated.",
        "When the value difference is computed from latent variables that require a separate model.",
        "When context effects (compromise, attraction) are present.",
    ],
    check_yourself=[
        {
            "q": "At what value difference does P(choose A) = 0.5?",
            "a": "When x = b (the indifference point). With b = 0, that is when V_A = V_B.",
        },
        {
            "q": "If τ → 0, what does the choice rule become?",
            "a": "A step function: P = 1 if x > b, P = 0.5 if x = b, P = 0 if x < b. Choices are purely deterministic.",
        },
        {
            "q": "What does a large τ (e.g., 10) imply about behaviour?",
            "a": "Choices are nearly random — the person picks the better option only slightly more than half the time even when it has a large value advantage.",
        },
    ],
    expert=(
        "**Fitting temperature from data.**  Given N binary choices with value differences xᵢ, "
        "fit τ and b by maximising the log-likelihood ∑ [yᵢ·log P(xᵢ) + (1−yᵢ)·log(1−P(xᵢ))].  "
        "τ is well-identified if value differences span a wide range.  "
        "Regularise τ away from zero (which produces a degenerate fit).\n\n"
        "**Luce's axiom.**  The softmax is the unique choice rule satisfying the independence from "
        "irrelevant alternatives axiom: P(A | {A,B}) = P(A | {A,B,C}) × [1 − P(C | {A,B,C})]⁻¹.  "
        "This axiom is often violated in real choices (see Tversky, 1972)."
    ),
    references=[
        {
            "authors": "Luce, R. D.",
            "year": 1959,
            "title": "Individual Choice Behavior: A Theoretical Analysis",
            "journal": "Wiley",
            "url": "",
        },
        {
            "authors": "Sutton, R. S., & Barto, A. G.",
            "year": 2018,
            "title": "Reinforcement Learning: An Introduction (2nd ed.)",
            "journal": "MIT Press",
            "url": "http://incompleteideas.net/book/the-book-2nd.html",
        },
    ],
    presets=[
        {"label": 'Near-deterministic', "params": {'tau': 0.2, 'b': 0}},
        {"label": 'Default', "params": {'tau': 1.0, 'b': 0}},
        {"label": 'Near-random', "params": {'tau': 8.0, 'b': 0}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 6. Hyperbolic Delay Discounting
# ===========================================================================

def _hyp_eval(x, p):
    return p["A"] / (1.0 + p["k"] * max(x, 0.0))


register(ModelRecord(
    id="hyperbolic_discount",
    name="Hyperbolic Delay Discounting",
    family="Decision and choice",
    level="intro",
    cogviz_id="hyperbolic_discount",
    one_line="Subjective value falls hyperbolically with delay, predicting preference reversals.",
    question_it_answers=(
        "Given a reward of fixed size, how much is it worth to you right now "
        "if you have to wait a certain amount of time to receive it?"
    ),
    everyday_example=(
        "Most people prefer £100 today over £110 in a week, but prefer £110 in 5 weeks "
        "over £100 in 4 weeks — even though the week's wait is identical. "
        "This preference reversal is explained by hyperbolic discounting: short delays "
        "shrink value more steeply than long ones."
    ),
    params=[
        ParamSpec("A", "A", "Reward amount", 0, 1000, 100.0, 5.0, "",
                  "The value of the reward if received immediately (no waiting).",
                  "The whole curve shifts up — all delayed values are larger."),
        ParamSpec("k", "k", "Discount rate", 0.001, 2, 0.05, 0.001, "",
                  "How steeply value falls with delay; higher = more impulsive.",
                  "Value drops faster — even short delays sharply reduce subjective worth."),
    ],
    simulate=_xy_simulate(
        _hyp_eval, 0, 100,
        caption_fn=lambda p, ys: (
            f"The reward loses half its value after a delay of {1/p['k']:.1f} units; "
            f"at a delay of 50 it is worth {_hyp_eval(50, p):.1f} out of {p['A']:.0f}."
        ),
    ),
    x_label="Delay",
    y_label="Subjective value",
    equation_steps=[
        EquationStep(
            r'V(D) = \frac{A}{1 + k \cdot D}',
            'Subjective value V(D): reward A divided by (1 + k×D). At D = 0, V = A. As D grows, V falls steeply then slowly.',
        ),
        EquationStep(
            r'D_{1/2} = \frac{1}{k}',
            'Half-life: the delay at which V = A/2. High k → short half-life → steep discounting.',
        ),
    ],
    assumptions=[
        "Discounting depends only on the absolute delay, not on when in the future the choice is made.",
        "One discount rate k per person or condition.",
        "Reward size A does not affect the shape (only the scale) of the discounting curve.",
    ],
    when_not_to_use=[
        "When discounting is time-consistent (use exponential discounting instead, which predicts no preference reversals).",
        "When both delay and probability are involved (requires probability discounting too).",
        "When reward size changes the shape of the curve (magnitude effect).",
    ],
    check_yourself=[
        {
            "q": "Why does hyperbolic discounting predict preference reversals while exponential discounting does not?",
            "a": "Hyperbolic discounting decreases more steeply at short delays than at long ones, so the relative value of two future rewards can flip as both draw nearer. Exponential discounting decreases at a constant rate, so relative preference is stable.",
        },
        {
            "q": "If k = 0.1 and A = 100, at what delay does V = 50?",
            "a": "V = A/(1+kD) = 50 → 1+0.1D = 2 → D = 10.",
        },
        {
            "q": "What does k = 0 mean?",
            "a": "No discounting: the reward is worth A regardless of delay. The person is perfectly patient.",
        },
    ],
    expert=(
        "**Fitting k from indifference points.**  At each delay D, find the amount SS (smaller-sooner) "
        "that the person finds equally attractive to A (larger-later). Then k = (A/SS − 1)/D.  "
        "Average over delays for a stable estimate.\n\n"
        "**Magnitude effect.**  Empirically, k is smaller for larger rewards (people are more patient "
        "for larger stakes). This violates the simplest version of the model; some researchers fit "
        "k as a function of A.\n\n"
        "**Comparison with exponential.**  To test whether discounting is hyperbolic or exponential, "
        "plot V(D) on a log scale: exponential gives a straight line; hyperbolic gives a concave curve."
    ),
    references=[
        {
            "authors": "Mazur, J. E.",
            "year": 1987,
            "title": "An adjusting procedure for studying delayed reinforcement",
            "journal": "In M. L. Commons et al. (Eds.), Quantitative analyses of behavior",
            "url": "",
        },
        {
            "authors": "Kirby, K. N., & Herrnstein, R. J.",
            "year": 1995,
            "title": "Preference reversals due to myopic discounting of delayed reward",
            "journal": "Psychological Science",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Patient (k=0.01)', "params": {'A': 100, 'k': 0.01}},
        {"label": 'Default (k=0.05)', "params": {'A': 100, 'k': 0.05}},
        {"label": 'Impulsive (k=0.5)', "params": {'A': 100, 'k': 0.5}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 7. Exponential Delay Discounting
# ===========================================================================

def _exp_disc_eval(x, p):
    return p["A"] * _safe_exp(-p["k"] * max(x, 0.0))


register(ModelRecord(
    id="exponential_discount",
    name="Exponential Delay Discounting",
    family="Decision and choice",
    level="intro",
    cogviz_id="exponential_discount",
    one_line="The normative economic model of delay discounting: time-consistent, no preference reversals.",
    question_it_answers=(
        "If preferences were perfectly rational and time-consistent, how would subjective value "
        "fall with delay?"
    ),
    everyday_example=(
        "A bank account paying 5% annual interest applies exponential discounting in reverse: "
        "each year the future value grows by the same multiplicative factor. "
        "Exponential discounting is equivalent: each additional day's wait reduces value "
        "by the same proportion."
    ),
    params=[
        ParamSpec("A", "A", "Reward amount", 0, 1000, 100.0, 5.0, "",
                  "Value if received immediately.",
                  "The curve scales up — all delayed values are larger."),
        ParamSpec("k", "k", "Discount rate", 0.001, 2, 0.05, 0.001, "",
                  "Continuous discount rate; the fraction lost per unit delay is 1 − e^(−k) ≈ k for small k.",
                  "Value falls faster — a constant-rate steepening."),
    ],
    simulate=_xy_simulate(
        _exp_disc_eval, 0, 100,
        caption_fn=lambda p, ys: (
            f"Value falls by half every {math.log(2)/p['k']:.1f} delay units; "
            f"at a delay of 50 the reward is worth {_exp_disc_eval(50, p):.1f} out of {p['A']:.0f}."
        ),
    ),
    x_label="Delay",
    y_label="Subjective value",
    equation_steps=[
        EquationStep(
            r'V(D) = A \cdot e^{-k D}',
            'Value V(D) falls by a constant proportion per unit of delay. Each added unit multiplies V by e^{-k}.',
        ),
        EquationStep(
            r'\ln V = \ln A - k D',
            'In semi-log coordinates (ln V vs D) this is a straight line with slope −k. If data are linear here, discounting is exponential.',
        ),
    ],
    assumptions=[
        "Constant discount rate per unit time.",
        "Preferences are time-consistent: the relative value of two future rewards does not change as both draw nearer.",
    ],
    when_not_to_use=[
        "When empirical data show preference reversals (use hyperbolic discounting).",
        "When you are specifically modelling the magnitude effect or other anomalies.",
    ],
    check_yourself=[
        {
            "q": "What is the half-life (delay where V = A/2) of exponential discounting?",
            "a": "ln(2)/k ≈ 0.693/k.",
        },
        {
            "q": "On a semi-log plot (log V vs D), what shape does exponential discounting produce?",
            "a": "A straight line with slope −k. This is the key diagnostic: if the data are linear on a semi-log plot, discounting is exponential.",
        },
        {
            "q": "Why does exponential discounting not predict preference reversals?",
            "a": "Because the ratio V(D₁)/V(D₂) = e^{−k(D₁−D₂)} depends only on the difference D₁−D₂, not on absolute time. So relative preference is constant.",
        },
    ],
    expert=(
        "**Comparison with hyperbolic.**  Plot both models on the same axes at matched parameters. "
        "Exponential is steeper at long delays and shallower at short delays than hyperbolic — "
        "the crossover explains preference reversals.\n\n"
        "**Stationarity test.**  To empirically distinguish the two, use the common difference effect: "
        "ask participants to choose SS now versus LL in one month, then SS in 6 months versus LL in 7 months. "
        "Exponential predicts consistent choice; hyperbolic predicts a switch."
    ),
    references=[
        {
            "authors": "Samuelson, P. A.",
            "year": 1937,
            "title": "A note on measurement of utility",
            "journal": "Review of Economic Studies",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Patient (k=0.01)', "params": {'A': 100, 'k': 0.01}},
        {"label": 'Default (k=0.05)', "params": {'A': 100, 'k': 0.05}},
        {"label": 'Impulsive (k=0.5)', "params": {'A': 100, 'k': 0.5}},
    ],
    prerequisites=["hyperbolic_discount"],
))


# ===========================================================================
# 8. Prospect Theory Value Function
# ===========================================================================

def _prospect_eval(x, p):
    if x >= 0:
        return x ** p["alpha"]
    else:
        return -p["lam"] * ((-x) ** p["beta"])


register(ModelRecord(
    id="prospect_value",
    name="Prospect Theory Value Function",
    family="Decision and choice",
    level="intermediate",
    cogviz_id="prospect_value",
    one_line="Gains and losses are valued asymmetrically, with losses looming larger than equal gains.",
    question_it_answers=(
        "Given an outcome framed as a gain or loss relative to some reference point, "
        "how does its psychological impact scale with size?"
    ),
    everyday_example=(
        "Losing £50 feels roughly twice as bad as winning £50 feels good. "
        "Also, the difference between winning £0 and £50 feels larger than between £450 and £500 — "
        "both effects are captured by the kinked, curved value function."
    ),
    params=[
        ParamSpec("alpha", "α", "Gain curvature", 0.1, 1.0, 0.88, 0.02, "",
                  "Diminishing sensitivity for gains; near 1 = almost linear, near 0 = very concave.",
                  "The gain curve becomes more linear — large gains feel more different from small ones."),
        ParamSpec("beta", "β", "Loss curvature", 0.1, 1.0, 0.88, 0.02, "",
                  "Diminishing sensitivity for losses; same interpretation as α but for the loss side.",
                  "The loss curve becomes more linear — large losses feel more different from small ones."),
        ParamSpec("lam", "λ", "Loss aversion", 1.0, 5.0, 2.25, 0.05, "",
                  "How much more a loss of a given size hurts compared with an equal gain feeling good.",
                  "Losses hurt more — the kink at zero deepens and the curve steepens on the loss side."),
    ],
    simulate=_xy_simulate(
        _prospect_eval, -100, 100,
        caption_fn=lambda p, ys: (
            f"A gain of 50 is worth {_prospect_eval(50, p):.1f} value units, "
            f"while a loss of 50 feels {abs(_prospect_eval(-50, p))/_prospect_eval(50, p):.1f} times worse "
            f"({abs(_prospect_eval(-50, p)):.1f} units)"
            + (", showing loss aversion." if p["lam"] > 1 else "; with loss aversion set to 1, any remaining difference comes only from the two curvatures.")
        ),
    ),
    x_label="Outcome relative to reference point",
    y_label="Subjective value",
    equation_steps=[
        EquationStep(
            r'v(x) = x^\alpha \quad (x \ge 0)',
            'For gains: a power function with α < 1 produces diminishing sensitivity — each extra pound feels less valuable.',
        ),
        EquationStep(
            r'v(x) = -\lambda \cdot (-x)^\beta \quad (x < 0)',
            'For losses: mirror power function scaled by λ. When α = β, λ > 1 means losses loom larger than equal gains; when α ≠ β the curvatures also differ.',
        ),
        EquationStep(
            r'\lambda \approx 2.25,\; \alpha \approx \beta \approx 0.88',
            'Empirical estimates from Tversky & Kahneman (1992). Individual differences are large.',
        ),
    ],
    assumptions=[
        "Outcomes are coded as deviations from a reference point (not as absolute wealth).",
        "Probability weighting is not modelled here (only the value function).",
        "One curvature parameter per domain (gains vs losses).",
    ],
    when_not_to_use=[
        "When people use total wealth rather than changes as the reference point.",
        "When probability weighting is the main phenomenon of interest (use the full Prospect Theory).",
        "In repeated-game settings where the reference point shifts with outcomes.",
    ],
    check_yourself=[
        {
            "q": "With α = β = 0.88 and λ = 2.25, what is the value of winning £100?",
            "a": "v(100) = 100^0.88 ≈ 57.5 value units.",
        },
        {
            "q": "What is the value of losing £100?",
            "a": "v(−100) = −2.25 × 100^0.88 ≈ −129.5 value units. The loss is worth more than twice the gain.",
        },
        {
            "q": "What would λ = 1 and α = β = 1 produce?",
            "a": "A straight line through the origin — the standard expected-value model with no loss aversion and no diminishing sensitivity.",
        },
    ],
    expert=(
        "**Full Prospect Theory.**  Add a probability-weighting function w(p) that over-weights small "
        "probabilities and under-weights moderate ones: w(p) = p^γ / (p^γ + (1−p)^γ)^(1/γ), γ ≈ 0.69.  "
        "The weighted value of a gamble is then ∑ w(pᵢ) v(xᵢ).\n\n"
        "**Reference-point adaptation.**  In sequences of outcomes the reference point shifts. "
        "Various models of reference-point updating (aspiration levels, recent outcomes) modify "
        "the basic static function."
    ),
    references=[
        {
            "authors": "Kahneman, D., & Tversky, A.",
            "year": 1979,
            "title": "Prospect theory: An analysis of decision under risk",
            "journal": "Econometrica",
            "url": "",
        },
        {
            "authors": "Tversky, A., & Kahneman, D.",
            "year": 1992,
            "title": "Advances in prospect theory: Cumulative representation of uncertainty",
            "journal": "Journal of Risk and Uncertainty",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Tversky & Kahneman 1992', "params": {'alpha': 0.88, 'beta': 0.88, 'lam': 2.25}},
        {"label": 'No loss aversion', "params": {'alpha': 0.88, 'beta': 0.88, 'lam': 1.0}},
        {"label": 'Linear (expected value)', "params": {'alpha': 1.0, 'beta': 1.0, 'lam': 1.0}},
    ],
    prerequisites=["softmax_choice"],
))


# ===========================================================================
# 9. Hick–Hyman Law
# ===========================================================================

def _hick_eval(x, p):
    return p["a"] + p["b"] * math.log2(max(x, 0.0) + 1.0)


register(ModelRecord(
    id="hick_hyman",
    name="Hick–Hyman Law",
    family="Response time and effort",
    level="intro",
    cogviz_id="hick_hyman",
    one_line="Choice reaction time increases logarithmically with the number of alternatives.",
    question_it_answers=(
        "How much longer does it take to react when there are more possible stimuli to choose between?"
    ),
    everyday_example=(
        "A telephone keypad with 10 digits is slower to dial than a simple 2-button choice. "
        "But the difference between 2 and 4 options is bigger than between 8 and 16 — "
        "each doubling adds the same amount of time."
    ),
    params=[
        ParamSpec("a", "a", "Base time", 0, 1000, 200.0, 10.0, "ms",
                  "The part of reaction time that does not depend on the number of alternatives (the time at zero bits).",
                  "The whole curve shifts up — all reaction times are longer."),
        ParamSpec("b", "b", "Time per bit", 0, 500, 150.0, 5.0, "ms",
                  "Milliseconds added for each additional bit of stimulus information.",
                  "The slope steepens — more alternatives add more time."),
    ],
    simulate=_xy_simulate(
        _hick_eval, 1, 10,
        caption_fn=lambda p, ys: (
            f"With 1 alternative reaction time is {_hick_eval(1, p):.0f} ms; "
            f"with 8 alternatives it rises to {_hick_eval(8, p):.0f} ms, "
            f"adding {p['b']:.0f} ms for each additional bit of information."
        ),
    ),
    x_label="Number of alternatives",
    y_label="Reaction time (ms)",
    equation_steps=[
        EquationStep(
            r'H = \log_2(n)',
            'Information H in bits needed to identify one of n equally likely alternatives. Each doubling of n adds 1 bit.',
        ),
        EquationStep(
            r'\mathrm{RT} = a + b \cdot \log_2(n + 1)',
            'Reaction time is base time a plus b milliseconds per bit of stimulus information. The +1 handles n = 1 (simple reaction time, 0 bits).',
        ),
    ],
    assumptions=[
        "All n alternatives are equally likely.",
        "The stimulus–response mapping is consistent and well practised.",
        "RT is measured as mean latency over many trials.",
    ],
    when_not_to_use=[
        "When alternatives are not equally likely (unequal probability reduces information).",
        "When stimulus–response compatibility strongly favours some mappings.",
        "For very large n (usually tested only up to ~8–10).",
    ],
    check_yourself=[
        {
            "q": "With a = 200 ms and b = 150 ms, what is the predicted RT for 4 alternatives?",
            "a": "RT = 200 + 150 × log₂(5) ≈ 200 + 150 × 2.32 ≈ 548 ms.",
        },
        {
            "q": "By how much does RT increase when you go from 1 alternative to 2?",
            "a": "ΔRT = b × (log₂(3) − log₂(2)) = b × (1.585 − 1) ≈ 0.585 × b. For b = 150 ms, that is about 88 ms.",
        },
        {
            "q": "What does it mean for b to be 0?",
            "a": "RT does not depend on the number of alternatives — consistent with simple RT or perfectly practised responses.",
        },
    ],
    expert=(
        "**Information-theoretic interpretation.**  Hyman's (1953) reformulation of Hick's (1952) "
        "finding emphasised that it is stimulus information H = −∑ pᵢ log₂ pᵢ (Shannon entropy) "
        "that drives RT, not simply the number of alternatives.  "
        "With equal probabilities H = log₂ n, reproducing the formula above.\n\n"
        "**Limitations.**  The law holds well up to 4–8 alternatives; beyond that it may saturate. "
        "Individual differences in slope b are substantial.  "
        "Practice reduces b, eventually to near zero for highly compatible S–R pairs."
    ),
    references=[
        {
            "authors": "Hick, W. E.",
            "year": 1952,
            "title": "On the rate of gain of information",
            "journal": "Quarterly Journal of Experimental Psychology",
            "url": "",
        },
        {
            "authors": "Hyman, R.",
            "year": 1953,
            "title": "Stimulus information as a determinant of reaction time",
            "journal": "Journal of Experimental Psychology",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Fast processor', "params": {'a': 100, 'b': 100}},
        {"label": 'Default', "params": {'a': 200, 'b': 150}},
        {"label": 'High uncertainty', "params": {'a': 200, 'b': 300}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 10. Fitts' Law
# ===========================================================================

def _fitts_eval(x, p):
    return p["a"] + p["b"] * math.log2(max(x, 0.0) / p["W"] + 1.0)


register(ModelRecord(
    id="fitts_law",
    name="Fitts' Law",
    family="Response time and effort",
    level="intro",
    cogviz_id="fitts_law",
    one_line="Movement time to a target grows with distance and shrinks with target width.",
    question_it_answers=(
        "How long does it take to move a hand, mouse, or cursor to a target, "
        "given how far away it is and how big it is?"
    ),
    everyday_example=(
        "Clicking a large button is easy and fast; clicking a tiny close button at the edge of "
        "the screen is slower and more error-prone. Fitts' Law quantifies this tradeoff."
    ),
    params=[
        ParamSpec("a", "a", "Intercept", 0, 1000, 100.0, 10.0, "ms",
                  "Movement time not explained by distance or width.",
                  "The whole curve shifts up — all movements take longer."),
        ParamSpec("b", "b", "Slope", 0, 500, 150.0, 5.0, "ms/bit",
                  "Additional time per unit of movement difficulty (index of difficulty).",
                  "The curve steepens — far or small targets add much more time."),
        ParamSpec("W", "W", "Target width", 0.1, 100, 2.0, 0.1, "",
                  "Width of the target (same units as distance).",
                  "With a wider target the curve flattens — movement time rises more slowly with distance."),
    ],
    simulate=_xy_simulate(
        _fitts_eval, 0, 50,
        caption_fn=lambda p, ys: (
            f"At the target width shown, a movement to distance 10 takes {_fitts_eval(10, p):.0f} ms "
            f"and to distance 40 takes {_fitts_eval(40, p):.0f} ms; "
            f"the increase per bit of difficulty is {p['b']:.0f} ms."
        ),
    ),
    x_label="Distance to target",
    y_label="Movement time (ms)",
    equation_steps=[
        EquationStep(
            r'\mathrm{ID} = \log_2\!\left(\frac{D}{W} + 1\right)',
            'Index of difficulty in bits: grows with distance D and shrinks with target width W.',
        ),
        EquationStep(
            r'\mathrm{MT} = a + b \cdot \mathrm{ID}',
            'Movement time is base time a plus b milliseconds per bit of difficulty.',
        ),
    ],
    assumptions=[
        "Movements are rapid and aimed (not drawing or tracing).",
        "Index of difficulty uses the Shannon (MacKenzie) formulation.",
        "One pair (a, b) describes all movements in the session.",
    ],
    when_not_to_use=[
        "For slow, carefully controlled movements where accuracy is controlled by speed.",
        "When target shape is not circular or rectangular (the width measure may not apply).",
        "For multi-segment movements.",
    ],
    check_yourself=[
        {
            "q": "What is the index of difficulty for D = 10, W = 2?",
            "a": "ID = log₂(10/2 + 1) = log₂(6) ≈ 2.58 bits.",
        },
        {
            "q": "If you halve the target width while keeping the same distance, what happens to MT?",
            "a": "ID increases (log₂(D/(W/2) + 1) > log₂(D/W + 1)), so MT increases. Movement takes longer.",
        },
        {
            "q": "What does b represent in terms of human information processing?",
            "a": "The time to process one additional bit of spatial information — the information-processing rate for aimed movements, in ms per bit.",
        },
    ],
    expert=(
        "**Original vs Shannon formulation.**  Fitts (1954) used ID = log₂(2D/W). "
        "MacKenzie (1992) proposed ID = log₂(D/W + 1) for a better fit when targets are small. "
        "Both are common; always state which you use.\n\n"
        "**HCI applications.**  Fitts' Law predicts cursor-to-target times in GUIs. "
        "MacKenzie & Soukoreff (2003) review its use in pointing device evaluation and menu design."
    ),
    references=[
        {
            "authors": "Fitts, P. M.",
            "year": 1954,
            "title": "The information capacity of the human motor system in controlling the amplitude of movement",
            "journal": "Journal of Experimental Psychology",
            "url": "",
        },
        {
            "authors": "MacKenzie, I. S.",
            "year": 1992,
            "title": "Fitts' law as a research and design tool in human-computer interaction",
            "journal": "Human-Computer Interaction",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Small target (W=1)', "params": {'a': 100, 'b': 150, 'W': 1}},
        {"label": 'Default (W=2)', "params": {'a': 100, 'b': 150, 'W': 2}},
        {"label": 'Large target (W=10)', "params": {'a': 100, 'b': 150, 'W': 10}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 11. Speed–Accuracy Tradeoff Function
# ===========================================================================

def _sat_eval(x, p):
    if x <= p["delta"]:
        return 0.0
    return p["lam"] * (1.0 - _safe_exp(-p["beta"] * (x - p["delta"])))


register(ModelRecord(
    id="speed_accuracy",
    name="Speed–Accuracy Tradeoff Function",
    family="Response time and effort",
    level="intermediate",
    cogviz_id="speed_accuracy",
    one_line="Accuracy rises from chance as processing time increases, following a rising exponential.",
    question_it_answers=(
        "If you force a person to respond by a deadline, how accurately do they perform "
        "at different response-signal delays?"
    ),
    everyday_example=(
        "In an emergency stop you react fast but may brake in the wrong direction. "
        "Given a fraction more time, accuracy rises steeply. "
        "The SAT function captures this: the first useful information arrives after a lag, "
        "then accuracy improves rapidly and plateaus."
    ),
    params=[
        ParamSpec("lam", "λ", "Asymptotic accuracy", 0, 5, 3.0, 0.1, "d'",
                  "Accuracy with unlimited processing time, in d' units.",
                  "The ceiling rises — better performance is possible at long deadlines."),
        ParamSpec("beta", "β", "Rate", 0.1, 20, 3.0, 0.1, "per s",
                  "How quickly accuracy approaches its ceiling after the onset of information.",
                  "Accuracy rises more steeply — information is used more efficiently early on."),
        ParamSpec("delta", "δ", "Intercept delay", 0, 1, 0.3, 0.01, "s",
                  "The time before any useful information is available.",
                  "The curve shifts right — the useful information arrives later."),
    ],
    simulate=_xy_simulate(
        _sat_eval, 0, 3,
        caption_fn=lambda p, ys: (
            f"Information first becomes available at {p['delta']:.2f} s; "
            f"accuracy at 1 second is {_sat_eval(1.0, p):.2f} d-prime, "
            f"rising toward a ceiling of {p['lam']:.2g} d-prime with unlimited time."
        ),
    ),
    x_label="Processing time (s)",
    y_label="Accuracy (d')",
    equation_steps=[
        EquationStep(
            r"d'(t) = 0 \quad (t \le \delta)",
            'Before information onset δ, accuracy is at chance.',
        ),
        EquationStep(
            r"d'(t) = \lambda \left(1 - e^{-\beta(t - \delta)}\right) \quad (t > \delta)",
            'After δ, accuracy rises exponentially toward asymptote λ at rate β.',
        ),
    ],
    assumptions=[
        "Responses are made exactly at the response-signal deadline.",
        "Accuracy is measured as d' (requires hit and false-alarm rates).",
        "One exponential process describes information accumulation.",
    ],
    when_not_to_use=[
        "When the SAT curve is non-monotonic (some tasks show accuracy overshooting then falling).",
        "When you need to model full response-time distributions rather than group accuracy.",
    ],
    check_yourself=[
        {
            "q": "What is d' at t = δ (the intercept)?",
            "a": "d' = 0. No useful information has arrived yet, so accuracy is at chance.",
        },
        {
            "q": "At what time does d' reach half its asymptotic value?",
            "a": "λ(1 − e^{−β(t−δ)}) = λ/2 → e^{−β(t−δ)} = 0.5 → t = δ + ln(2)/β.",
        },
        {
            "q": "How would you use the SAT function to decide whether a manipulation affects processing speed or capacity?",
            "a": "Speed: β changes (the slope of the rising portion). Capacity: λ changes (the asymptote). An interaction with time-point tests which is affected.",
        },
    ],
    expert=(
        "**Response-signal procedure.**  On each trial, a response-signal tone sounds at a variable delay "
        "after stimulus onset. The observer must respond within ~300 ms of the signal. "
        "This yields d' at each delay, tracing the SAT function.\n\n"
        "**Link to DDM.**  The SAT function is an approximation to the accuracy over time predicted by "
        "the drift-diffusion model for varying deadlines. β relates to drift rate; δ to non-decision time."
    ),
    references=[
        {
            "authors": "Reed, A. V.",
            "year": 1973,
            "title": "Speed-accuracy tradeoff in recognition memory",
            "journal": "Science",
            "url": "",
        },
        {
            "authors": "Dosher, B. A.",
            "year": 1976,
            "title": "The retrieval of sentences from memory: A speed-accuracy study",
            "journal": "Cognitive Psychology",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Fast processor', "params": {'lam': 3, 'beta': 8, 'delta': 0.15}},
        {"label": 'Default', "params": {'lam': 3, 'beta': 3, 'delta': 0.3}},
        {"label": 'Slow processor', "params": {'lam': 3, 'beta': 1, 'delta': 0.5}},
    ],
    prerequisites=["sdt_2afc"],
))


# ===========================================================================
# 12. Effort Discounting (parabolic)
# ===========================================================================

def _effort_eval(x, p):
    return p["R"] - p["k"] * max(x, 0.0) ** 2


register(ModelRecord(
    id="effort_discount",
    name="Effort Discounting (parabolic)",
    family="Response time and effort",
    level="intro",
    cogviz_id="effort_discount",
    one_line="Reward value falls with the square of the required effort.",
    question_it_answers=(
        "Given a reward for completing a task, how does its attractiveness fall "
        "as the task demands more physical or cognitive effort?"
    ),
    everyday_example=(
        "You might walk 5 minutes for a free coffee, but not 20 minutes. "
        "The quadratic shape means that large amounts of effort are disproportionately unattractive — "
        "it costs more than twice as much to double the effort."
    ),
    params=[
        ParamSpec("R", "R", "Reward value", 0, 1000, 100.0, 5.0, "",
                  "The value of the reward with zero effort required.",
                  "The curve shifts up — the task is more attractive at all effort levels."),
        ParamSpec("k", "k", "Effort sensitivity", 0, 10, 1.0, 0.1, "",
                  "How quickly effort reduces value; higher = steeper cost.",
                  "The curve drops faster — moderate effort already makes the task feel not worth it."),
    ],
    simulate=_xy_simulate(
        _effort_eval, 0, 10,
        caption_fn=lambda p, ys: (
            f"At an effort level of 5, the reward is worth {_effort_eval(5, p):.1f} out of {p['R']:.0f}; "
            f"effort stops being worthwhile above a level of {(p['R']/p['k'])**0.5:.1f}."
            if p['k'] > 0 else
            f"With zero effort sensitivity the reward keeps its full value of {p['R']:.0f} at any effort."
        ),
    ),
    x_label="Effort level",
    y_label="Subjective value",
    equation_steps=[
        EquationStep(
            r'\mathrm{SV} = R - k \cdot E^2',
            'Subjective value SV is reward R minus the quadratic effort cost k·E². Negative means the effort exceeds the reward.',
        ),
        EquationStep(
            r'E_{\max} = \sqrt{R / k}',
            'Maximum effort: set SV = 0 and solve for E. Above this, the task is not worth doing.',
        ),
    ],
    assumptions=[
        "Effort cost is quadratic in effort level.",
        "Effort is on a comparable scale (e.g., proportion of maximum grip force).",
        "One sensitivity parameter k per person or condition.",
    ],
    when_not_to_use=[
        "When effort costs are approximately linear over the tested range.",
        "When the effort measure is categorical rather than continuous.",
        "For cognitive effort if the quadratic form does not fit the data.",
    ],
    check_yourself=[
        {
            "q": "With R = 100 and k = 1, at what effort level does SV = 0?",
            "a": "SV = 100 − E² = 0 → E = 10.",
        },
        {
            "q": "What does it mean when SV < 0?",
            "a": "The effort required costs more than the reward is worth — a rational agent would not perform the task.",
        },
        {
            "q": "How would you measure k from behavioural data?",
            "a": "Find indifference points: for each effort level E, find the smallest reward R' that makes the participant willing to try. Then k = R'/E².",
        },
    ],
    expert=(
        "**Physical vs cognitive effort.**  "
        "Westbrook et al. (2013) used the demand-selection task to measure cognitive effort discounting. "
        "Physical effort discounting has been studied with grip force (Croxson et al., 2009). "
        "Both show individual differences correlated with striatal dopamine.\n\n"
        "**Alternative cost functions.**  Some studies favour a linear model SV = R − k·E or "
        "a hyperbolic model SV = R/(1 + k·E). Fit multiple forms and compare by BIC."
    ),
    references=[
        {
            "authors": "Westbrook, A., Kester, D., & Braver, T. S.",
            "year": 2013,
            "title": "What is the subjective cost of cognitive effort? Load, trait, and aging effects revealed by economic preference",
            "journal": "PLOS ONE",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Low sensitivity (k=0.1)', "params": {'R': 100, 'k': 0.1}},
        {"label": 'Default (k=1)', "params": {'R': 100, 'k': 1.0}},
        {"label": 'High sensitivity (k=5)', "params": {'R': 100, 'k': 5.0}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 13. Rescorla–Wagner Learning
# ===========================================================================

def _rw_eval(x, p):
    return p["lam"] * (1.0 - (1.0 - p["ab"]) ** max(x, 0.0))


register(ModelRecord(
    id="rescorla_wagner",
    name="Rescorla–Wagner Learning",
    family="Learning and memory",
    level="intro",
    cogviz_id="rescorla_wagner",
    one_line="Associative strength grows trial-by-trial toward an asymptote, driven by prediction error.",
    question_it_answers=(
        "After n learning trials, how much has an organism learned to associate "
        "a cue with an outcome?"
    ),
    everyday_example=(
        "A dog learning to sit for a treat: on early trials the behaviour is new and "
        "each reward teaches it a lot. After many trials the dog has learned most of "
        "what it can, and additional reinforcement changes little."
    ),
    params=[
        ParamSpec("lam", "λ", "Asymptote", 0, 100, 100.0, 1.0, "",
                  "Maximum associative strength the outcome can support.",
                  "Learning converges to a higher level."),
        ParamSpec("ab", "αβ", "Learning rate", 0.01, 1.0, 0.2, 0.01, "",
                  "Fraction of the remaining prediction error absorbed per trial.",
                  "Learning is faster — the curve rises more steeply and plateaus sooner."),
    ],
    simulate=_xy_simulate(
        _rw_eval, 0, 30,
        caption_fn=lambda p, ys: (
            f"After 30 trials associative strength reaches {ys[-1]:.1f} out of a maximum of {p['lam']:.0f}, "
            f"with each trial absorbing {p['ab']*100:.0f}% of the remaining gap to that maximum."
        ),
    ),
    x_label="Trial",
    y_label="Associative strength",
    equation_steps=[
        EquationStep(
            r'\Delta V = \alpha\beta(\lambda - V)',
            'Change in V: proportional to the prediction error (λ − V). αβ is the learning rate; λ is the maximum associative strength.',
        ),
        EquationStep(
            r'V_n = \lambda\left(1 - (1 - \alpha\beta)^n\right)',
            'Closed form after n reinforced trials starting from V₀ = 0.',
        ),
        EquationStep(
            r'V_n \xrightarrow{n \to \infty} \lambda',
            'V asymptotes toward λ as n grows — prediction error shrinks to zero.',
        ),
    ],
    assumptions=[
        "Every trial is reinforced (acquisition only — this curve does not model extinction).",
        "A single cue: no cue competition, blocking, or overshadowing.",
        "Learning rate and asymptote are constant across trials.",
    ],
    when_not_to_use=[
        "When modelling extinction (use the full delta-rule iteration, not the closed form).",
        "When cue competition (blocking, overshadowing) is the main phenomenon.",
        "For temporal credit assignment — use temporal difference learning instead.",
    ],
    check_yourself=[
        {
            "q": "With λ = 100 and αβ = 0.2, what is V after 5 trials?",
            "a": "V₅ = 100 × (1 − 0.8⁵) = 100 × (1 − 0.328) ≈ 67.2.",
        },
        {
            "q": "What happens to learning when V = λ?",
            "a": "The prediction error (λ − V) = 0, so ΔV = 0. Learning stops.",
        },
        {
            "q": "Why does the curve decelerate over trials?",
            "a": "Because each update moves V closer to λ, reducing the prediction error and therefore the size of each subsequent update.",
        },
    ],
    expert=(
        "**Blocking.**  If a conditioned stimulus (CS, the cue) A already predicts the unconditioned stimulus (US, the outcome) fully (V_A = λ), adding a novel CS B on "
        "compound trials produces no prediction error, so B acquires no associative strength. "
        "This blocking effect is a key prediction of the model and was confirmed by Kamin (1969).\n\n"
        "**Relationship to TD learning.**  Rescorla–Wagner is a special case of TD(0) with one-step "
        "look-ahead and no temporal component. TD learning extends it to sequences of states."
    ),
    references=[
        {
            "authors": "Rescorla, R. A., & Wagner, A. R.",
            "year": 1972,
            "title": "A theory of Pavlovian conditioning: Variations in the effectiveness of reinforcement and nonreinforcement",
            "journal": "Classical Conditioning II (Prokasy, ed.)",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Slow learner (αβ=0.05)', "params": {'lam': 100, 'ab': 0.05}},
        {"label": 'Default (αβ=0.2)', "params": {'lam': 100, 'ab': 0.2}},
        {"label": 'Fast learner (αβ=0.6)', "params": {'lam': 100, 'ab': 0.6}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 14. Ebbinghaus Savings Function
# ===========================================================================

def _ebb_eval(x, p):
    return 100.0 * p["k"] / (math.log10(max(x, 1.0)) ** p["c"] + p["k"])


def _ebb_sim(params):
    """Custom simulate using a log (geomspace) time axis so the rapid initial
    drop is visible at the left side of the chart."""
    xs = np.geomspace(1, 44640, 300)  # 1 minute to ~31 days (44640 min)
    ys = np.array([_ebb_eval(float(x), params) for x in xs])
    caption = (
        f"After one day {_ebb_eval(1440, params):.0f}% of the original learning is retained as savings; "
        f"after one week that falls to {_ebb_eval(10080, params):.0f}%."
    )
    return {"x": xs, "y": ys, "caption": caption, "x_log": True}


register(ModelRecord(
    id="ebbinghaus_savings",
    name="Ebbinghaus Savings Function",
    family="Learning and memory",
    level="intro",
    cogviz_id="ebbinghaus_savings",
    one_line="Memory retention, measured by time saved when relearning, falls rapidly then slowly over time.",
    question_it_answers=(
        "Given that you have learned something, how much of that learning remains "
        "after a certain amount of time?"
    ),
    everyday_example=(
        "You once memorised a poem. A year later you can't recite it, but relearning it takes "
        "much less time than the first time. That reduction — the savings — falls sharply over "
        "the first few hours, then slowly over days and weeks."
    ),
    params=[
        ParamSpec("k", "k", "Scale", 0.1, 10, 1.84, 0.02, "",
                  "Ebbinghaus's fitted value was 1.84.",
                  "The curve still starts at 100% at 1 minute but stays higher at every later time: more is retained."),
        ParamSpec("c", "c", "Exponent", 0.5, 3, 1.25, 0.05, "",
                  "Ebbinghaus's fitted value was 1.25.",
                  "After 10 minutes forgetting is faster and the curve drops more steeply; in the first 10 minutes the drop is gentler. The curve pivots around the 10 minute point."),
    ],
    simulate=_ebb_sim,
    x_label="Minutes since learning (log scale)",
    y_label="Savings (%)",
    equation_steps=[
        EquationStep(
            r'(\log_{10} t)^c',
            'Take the base-10 log of time t (in minutes) and raise it to the power c. This produces the rapid initial drop followed by slow long-term forgetting.',
        ),
        EquationStep(
            r'b = \frac{100 \cdot k}{(\log_{10} t)^c + k}',
            'Savings b (%): divide 100k by the denominator term plus k. At t = 1 min, log₁₀(1) = 0 so b = 100% (perfect retention immediately).',
        ),
    ],
    assumptions=[
        "Retention is measured by savings in relearning time.",
        "Time is in minutes since the end of original learning.",
        "One pair (k, c) fits the whole forgetting curve.",
    ],
    when_not_to_use=[
        "For recall or recognition tests (savings measures a different process).",
        "When the material is very simple or very meaningful (single-item retention differs).",
    ],
    check_yourself=[
        {
            "q": "At t = 1 minute, what are savings? (Use k = 1.84, c = 1.25)",
            "a": "b = 100 × 1.84 / (log₁₀(1)^1.25 + 1.84) = 100 × 1.84 / (0 + 1.84) = 100%. Everything is retained immediately.",
        },
        {
            "q": "At t = 1 day (1440 min), what are savings approximately?",
            "a": "log₁₀(1440) ≈ 3.158; 3.158^1.25 ≈ 4.21; b = 100 × 1.84 / (4.21 + 1.84) ≈ 30.4%.",
        },
        {
            "q": "What does a savings score of 0% mean?",
            "a": "No savings — relearning takes as long as original learning. Effectively all accessible memory traces are gone.",
        },
    ],
    expert=(
        "**Savings vs recall.**  Ebbinghaus designed the savings measure because it is more sensitive: "
        "people may show zero recall but still relearn faster. Modern work (Murre & Dros, 2015) "
        "replicated the savings curve with the original parameters.\n\n"
        "**Power-law of forgetting.**  Wixted & Ebbesen (1991) argue a power law fits forgetting data "
        "as well as or better than Ebbinghaus's formula. Compare BIC across models."
    ),
    references=[
        {
            "authors": "Ebbinghaus, H.",
            "year": 1885,
            "title": "Über das Gedächtnis: Untersuchungen zur experimentellen Psychologie",
            "journal": "Duncker & Humblot",
            "url": "",
        },
        {
            "authors": "Murre, J. M. J., & Dros, J.",
            "year": 2015,
            "title": "Replication and analysis of Ebbinghaus' forgetting curve",
            "journal": "PLOS ONE",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Ebbinghaus original', "params": {'k': 1.84, 'c': 1.25}},
        {"label": 'Slower decay', "params": {'k': 3.0, 'c': 0.8}},
        {"label": 'Faster decay', "params": {'k': 1.0, 'c': 2.0}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 15. Power Law of Practice
# ===========================================================================

def _practice_eval(x, p):
    return p["a"] + p["b"] * max(x, 1.0) ** (-p["c"])


register(ModelRecord(
    id="practice_power",
    name="Power Law of Practice",
    family="Learning and memory",
    level="intro",
    cogviz_id="practice_power",
    one_line="Performance time falls as a power function of practice, with large early gains and diminishing returns.",
    question_it_answers=(
        "How much faster do you become at a task after N practice trials, "
        "and how much improvement can you expect with further practice?"
    ),
    everyday_example=(
        "Learning to type: the first 10 hours of practice produce a dramatic improvement; "
        "going from 100 to 110 hours produces very little. "
        "A power function captures this negatively accelerating learning curve."
    ),
    params=[
        ParamSpec("a", "a", "Asymptote", 0, 2000, 300.0, 10.0, "ms",
                  "Fastest achievable time with unlimited practice.",
                  "The curve levels off higher — the minimum possible time is slower."),
        ParamSpec("b", "b", "Initial excess", 0, 5000, 1000.0, 20.0, "ms",
                  "How much slower than the asymptote performance starts.",
                  "The first trial is slower — there is more room for improvement."),
        ParamSpec("c", "c", "Learning rate", 0.01, 2, 0.5, 0.01, "",
                  "Higher = faster improvement per trial.",
                  "The curve drops more steeply — practice pays off faster early on."),
    ],
    simulate=_xy_simulate(
        _practice_eval, 1, 100,
        caption_fn=lambda p, ys: (
            f"On trial 1 the response time is {_practice_eval(1, p):.0f} ms; "
            f"after 100 trials it falls to {_practice_eval(100, p):.0f} ms, "
            f"approaching a floor of {p['a']:.0f} ms with extended practice."
        ),
    ),
    x_label="Practice trials",
    y_label="Response time (ms)",
    equation_steps=[
        EquationStep(
            r'b \cdot N^{-c}',
            'Improvement component: starts at b (N=1) and falls as N grows. c controls how fast it falls.',
        ),
        EquationStep(
            r'\mathrm{RT}(N) = a + b \cdot N^{-c}',
            'Response time: asymptote a plus the improvement component. As N → ∞, RT → a.',
        ),
        EquationStep(
            r'\log(\mathrm{RT} - a) = \log b - c \cdot \log N',
            'In log-log coordinates (after subtracting the asymptote) this is a straight line. Slope = −c; intercept = log b.',
        ),
    ],
    assumptions=[
        "Practice is on a consistent, uniform task.",
        "One power function describes the entire learning trajectory.",
        "No forgetting between sessions.",
    ],
    when_not_to_use=[
        "When there is an exponential better fit (compare by BIC; both are common).",
        "When there is a qualitative change in strategy mid-learning.",
        "For multi-session designs where inter-session forgetting is substantial.",
    ],
    check_yourself=[
        {
            "q": "With a = 300 ms, b = 1000 ms, c = 0.5, what is RT at trial 100?",
            "a": "RT = 300 + 1000 × 100^{−0.5} = 300 + 1000/10 = 400 ms.",
        },
        {
            "q": "By how much does RT change from trial 1 to trial 4?",
            "a": "RT(1) = a + b; RT(4) = a + b/4^c. The change depends on c.",
        },
        {
            "q": "What is the difference between the power law of practice and the power law of forgetting?",
            "a": "Practice: RT decreases with the number of practice trials (learning). Forgetting: recall decreases with the time since study (memory decay). Both follow power functions but in opposite directions.",
        },
    ],
    expert=(
        "**Log–log linearity.**  In log–log coordinates, RT − a = b·N^{−c} becomes a straight line with "
        "slope −c. Plotting (RT − a) vs N on log–log axes tests the power-law assumption.\n\n"
        "**Power vs exponential.**  Heathcote et al. (2000) argued the exponential provides a better "
        "individual-subject fit; the power law may arise from averaging exponentials with different rates "
        "across people. Use individual fits and compare with BIC."
    ),
    references=[
        {
            "authors": "Newell, A., & Rosenbloom, P. S.",
            "year": 1981,
            "title": "Mechanisms of skill acquisition and the law of practice",
            "journal": "In J. R. Anderson (Ed.), Cognitive skills and their acquisition",
            "url": "",
        },
        {
            "authors": "Heathcote, A., Brown, S., & Mewhort, D. J. K.",
            "year": 2000,
            "title": "The power law repealed: The case for an exponential law of practice",
            "journal": "Psychonomic Bulletin & Review",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Novice', "params": {'a': 300, 'b': 1500, 'c': 0.3}},
        {"label": 'Default', "params": {'a': 300, 'b': 1000, 'c': 0.5}},
        {"label": 'Expert', "params": {'a': 200, 'b': 500, 'c': 0.8}},
    ],
    prerequisites=[],
))


# ===========================================================================
# 16. Drift-Diffusion Model — accuracy
# ===========================================================================

def _ddm_acc_eval(x, p):
    return 1.0 / (1.0 + _safe_exp(-2.0 * p["A"] * p["k"] * x))


register(ModelRecord(
    id="ddm_accuracy",
    name="Drift-Diffusion Model — Accuracy",
    family="Drift-diffusion model",
    level="intermediate",
    cogviz_id="ddm_accuracy",
    one_line="Two-choice accuracy as a function of signal strength in the drift-diffusion framework.",
    question_it_answers=(
        "Given a decision process that accumulates noisy evidence until a threshold is crossed, "
        "how accurately does it perform at different signal strengths?"
    ),
    everyday_example=(
        "Imagine a ballot counter adding votes to two piles. The pile that reaches a certain "
        "count first wins. With a clear majority, it reaches the threshold quickly and reliably; "
        "with near-equal votes it's slow and unreliable."
    ),
    params=[
        ParamSpec("A", "A", "Bound", 0.1, 3.0, 0.8, 0.05, "",
                  "Distance from starting point to each decision boundary; higher = more cautious.",
                  "Accuracy rises — a higher threshold means more evidence is collected before deciding."),
        ParamSpec("k", "k", "Sensitivity", 0.1, 30.0, 10.0, 0.1, "",
                  "Drift rate per unit of signal strength.",
                  "Accuracy rises more steeply with signal strength."),
    ],
    simulate=_xy_simulate(
        _ddm_acc_eval, 0, 0.5,
        caption_fn=lambda p, ys: (
            f"At the strongest signal shown accuracy is {_ddm_acc_eval(0.5, p)*100:.0f}% correct; "
            f"increasing the bound from {p['A']:.2g} would raise accuracy but slow responding."
        ),
    ),
    x_label="Signal strength",
    y_label="P(correct)",
    equation_steps=[
        EquationStep(
            r'v = k \cdot x',
            'Drift rate v: proportional to signal strength x, scaled by sensitivity k.',
        ),
        EquationStep(
            r'P(\text{correct}) = \frac{1}{1 + e^{-2vA}}',
            'Accuracy: logistic function of the product v×A. At v = 0 (no signal), P = 0.5. As v×A grows, P → 1.',
        ),
    ],
    assumptions=[
        "Unbiased starting point (midway between bounds).",
        "No across-trial variability in drift rate, starting point, or non-decision time (Palmer et al., 2005).",
        "Drift rate is proportional to signal strength.",
        "Diffusion noise is normalised to 1.",
    ],
    when_not_to_use=[
        "When response-time distributions are needed (use the full DDM or EZ-diffusion).",
        "When there is response bias (use a shifted logistic with a bias parameter).",
        "When the equal-variance assumption is violated (empirical ROC slope ≠ 1).",
    ],
    check_yourself=[
        {
            "q": "At x = 0 (zero signal), what does the model predict?",
            "a": "P(correct) = 1/(1+e^0) = 0.5 — chance performance, as expected with no signal.",
        },
        {
            "q": "What is the effect of increasing A (the bound)?",
            "a": "Higher A increases the exponent 2Akx, making the logistic steeper around x = 0. The model is more accurate but (see the RT model) slower.",
        },
        {
            "q": "How does this model relate to signal detection theory?",
            "a": "2Akx is the log-odds of a correct response, not d'. However, in the equal-variance SDT framework the two are closely related: 2Akx corresponds to the log-odds form of the psychometric function.",
        },
    ],
    expert=(
        "**Palmer et al. (2005) approximation.**  "
        "The accuracy formula P = 1/(1+exp(−2Av)) holds exactly for the simplest DDM "
        "(no variability, unbiased). It is an approximation when drift variability is added.  "
        "Full DDM fitting (HDDM, EZ-diffusion) recovers drift rate, boundary, non-decision time, "
        "and optionally variability parameters.\n\n"
        "**SAT tradeoff.**  Accuracy and RT are linked: raising A increases accuracy but raises RT "
        "(see the DDM-RT model). The optimal A for a given loss function is a Bayesian decision problem."
    ),
    references=[
        {
            "authors": "Ratcliff, R.",
            "year": 1978,
            "title": "A theory of memory retrieval",
            "journal": "Psychological Review",
            "url": "",
        },
        {
            "authors": "Palmer, J., Huk, A. C., & Shadlen, M. N.",
            "year": 2005,
            "title": "The effect of stimulus strength on the speed and accuracy of a perceptual decision",
            "journal": "Journal of Vision",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Cautious (A=1.5)', "params": {'A': 1.5, 'k': 10}},
        {"label": 'Default', "params": {'A': 0.8, 'k': 10}},
        {"label": 'High sensitivity', "params": {'A': 0.8, 'k': 25}},
    ],
    prerequisites=["sdt_2afc"],
))


# ===========================================================================
# 17. Drift-Diffusion Model — mean RT
# ===========================================================================

def _ddm_rt_eval(x, p):
    A, k, tr = p["A"], p["k"], p["TR"]
    y = A * k * abs(x)
    if y < 1e-9:
        decision = A * A
    else:
        decision = (A / (k * abs(x))) * math.tanh(y)
    return decision + tr


register(ModelRecord(
    id="ddm_rt",
    name="Drift-Diffusion Model — Mean RT",
    family="Drift-diffusion model",
    level="intermediate",
    cogviz_id="ddm_rt",
    one_line="Mean response time falls with signal strength in the drift-diffusion model.",
    question_it_answers=(
        "For the same decision process that explains accuracy, what does it predict about "
        "how quickly responses are made?"
    ),
    everyday_example=(
        "Easy questions are answered quickly and correctly; hard ones take longer and are more "
        "error-prone. The DDM explains both effects with the same two parameters: "
        "how strong the evidence is, and how much evidence is needed before deciding."
    ),
    params=[
        ParamSpec("A", "A", "Bound", 0.1, 3.0, 0.8, 0.05, "",
                  "Distance from starting point to each decision boundary.",
                  "RT rises — more evidence is collected before deciding."),
        ParamSpec("k", "k", "Sensitivity", 0.1, 30.0, 10.0, 0.1, "",
                  "Drift rate per unit of signal strength.",
                  "RT falls more steeply — strong signals are processed quickly."),
        ParamSpec("TR", "T_R", "Non-decision time", 0, 1.0, 0.35, 0.01, "s",
                  "Time for sensory encoding and motor execution (not decision making).",
                  "The whole RT curve shifts up — all responses are slower."),
    ],
    simulate=_xy_simulate(
        _ddm_rt_eval, 0, 0.5,
        caption_fn=lambda p, ys: (
            f"At the strongest signal shown mean reaction time is {_ddm_rt_eval(0.5, p)*1000:.0f} ms; "
            f"the floor set by encoding and motor time alone is {p['TR']*1000:.0f} ms."
        ),
    ),
    x_label="Signal strength",
    y_label="Mean RT (s)",
    equation_steps=[
        EquationStep(
            r'T_R',
            'Non-decision time T_R: encoding + motor execution. This is the floor RT cannot go below, regardless of signal strength.',
        ),
        EquationStep(
            r'\frac{A}{kx} \tanh(Akx)',
            'Decision time: falls with signal strength (kx). At zero signal, it equals A² (random walk to either boundary).',
        ),
        EquationStep(
            r'\mathrm{RT} = \frac{A}{kx} \tanh(Akx) + T_R',
            'Full mean RT: decision time plus non-decision time.',
        ),
    ],
    assumptions=[
        "Unbiased starting point (same as the accuracy model).",
        "No across-trial variability (Palmer et al., 2005).",
        "Same A and k as the accuracy model — both curves must be fit simultaneously.",
    ],
    when_not_to_use=[
        "When only accuracy data are available (the accuracy model is sufficient).",
        "For RT distributions (use the full DDM).",
        "When there is a large start-point or drift variability (Ratcliff's full model).",
    ],
    check_yourself=[
        {
            "q": "At very high signal strength, what does RT approach?",
            "a": "RT → A/(kx) + T_R → T_R as x → ∞. At infinite signal, only non-decision time remains.",
        },
        {
            "q": "How do the accuracy and RT models constrain each other?",
            "a": "They share A and k. If you fit both curves simultaneously, you have two constraints on two parameters, making the model tightly identified.",
        },
        {
            "q": "What is the typical value of non-decision time in human choice tasks?",
            "a": "T_R is typically 200–400 ms in simple two-choice tasks (encoding + motor), leaving 100–300 ms for the decision process.",
        },
    ],
    expert=(
        "**EZ-diffusion method.**  Wagenmakers et al. (2007) provide closed-form equations that recover "
        "v (drift), a (boundary), and T_er (non-decision time) from mean RT, RT variance, and accuracy — "
        "no numerical optimisation needed.\n\n"
        "**Full HDDM.**  Wiecki et al. (2013) fit the full DDM with across-trial variability in drift, "
        "starting point, and T_R using hierarchical Bayesian inference (Python package HDDM)."
    ),
    references=[
        {
            "authors": "Ratcliff, R.",
            "year": 1978,
            "title": "A theory of memory retrieval",
            "journal": "Psychological Review",
            "url": "",
        },
        {
            "authors": "Wagenmakers, E.-J., van der Maas, H. L. J., & Grasman, R. P. P. P.",
            "year": 2007,
            "title": "An EZ-diffusion model for response time and accuracy",
            "journal": "Psychonomic Bulletin & Review",
            "url": "",
        },
    ],
    presets=[
        {"label": 'Cautious (A=1.5)', "params": {'A': 1.5, 'k': 10, 'TR': 0.35}},
        {"label": 'Default', "params": {'A': 0.8, 'k': 10, 'TR': 0.35}},
        {"label": 'Long non-decision', "params": {'A': 0.8, 'k': 10, 'TR': 0.6}},
    ],
    prerequisites=["ddm_accuracy"],
))
