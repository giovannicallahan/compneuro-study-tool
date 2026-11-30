"""Read-only extract from CogViz models.py (model catalogue and evaluators). Do not import; reference only."""
def _P(name, label, lo, hi, default, tip):
    return ParameterSpec(name=name, label=label, min_val=float(lo), max_val=float(hi),
                         default=float(default), tooltip=tip)


def _M(model_id, name, family, formula, description, process, measurements, predictions, why,
       assumptions, params, x_label, y_label, x_min, x_max, scales=("continuous", "unsure")):
    return ModelSpec(
        model_id=model_id, model_name=name, model_type="cognitive", family=family, formula=formula,
        description=description, behavioural_process=process, measurements_required=measurements,
        visualisable_predictions=predictions, why_fit_template=why, simulation_available=True,
        assumptions=list(assumptions), compatible_structures=["within", "between", "observational"],
        compatible_scales=list(scales), parameters=list(params),
        x_label=x_label, y_label=y_label, x_min=float(x_min), x_max=float(x_max))


_PROPORTION = ("continuous", "binary", "unsure")

MODEL_REGISTRY.extend([
    # --- Perception and psychophysics ------------------------------------
    _M("psychometric", "Psychometric Function", "Perception and psychophysics",
       "P(x) = γ + (1 − γ − λ) · Φ((x − α) / β)",
       "Probability of a correct or 'yes' response as stimulus intensity increases, rising from a "
       "guess rate to a ceiling set by lapses.",
       "Describes how detection or discrimination improves with stimulus strength. α is the threshold "
       "(the midpoint of the rising part), β the spread (smaller = steeper), γ the guess rate, and λ "
       "the lapse rate.",
       "Proportion correct (or 'yes') at several stimulus intensities, ideally spanning near-chance to "
       "near-ceiling performance.",
       "An S-shaped curve whose position (threshold) and steepness you can set for each condition.",
       "If {predictor} changes how easily people detect or discriminate a stimulus, the psychometric "
       "function predicts where {outcome} crosses threshold and how steeply it rises.",
       ["Responses at each intensity are independent.", "The underlying sensory function is a cumulative normal.",
        "Guess and lapse rates do not change with intensity."],
       [_P("alpha", "Threshold (α)", -50, 50, 5, "Stimulus intensity at the middle of the rising part of the curve."),
        _P("beta", "Spread (β)", 0.1, 20, 1.5, "Standard deviation of the underlying cumulative normal. Smaller = steeper."),
        _P("gamma", "Guess rate (γ)", 0, 0.5, 0.5, "Lower asymptote: 0.5 for two-alternative forced choice, near 0 for yes/no tasks."),
        _P("lapse", "Lapse rate (λ)", 0, 0.1, 0.02, "Proportion of errors at high intensity due to inattention.")],
       "stimulus intensity", "P(correct)", 0, 10, _PROPORTION),
    _M("sdt_2afc", "Signal Detection (two-alternative forced choice)", "Perception and psychophysics",
       "d′ = s · x;  P(correct) = Φ(d′ / √2)",
       "Proportion correct in a two-alternative forced-choice task as a function of signal strength, "
       "via sensitivity d′.",
       "Separates sensitivity from response bias. In two-alternative forced choice, bias drops out and "
       "accuracy depends only on d′, which here grows in proportion to signal strength.",
       "Accuracy on two-alternative trials at several signal strengths; for yes/no tasks, hit and "
       "false-alarm rates instead.",
       "How accuracy rises from 50% toward 100% as signal strength increases.",
       "If {predictor} changes how well people can tell signal from noise, signal detection theory "
       "predicts {outcome} through changes in sensitivity rather than bias.",
       ["Signal and noise evidence are normally distributed with equal variance.",
        "Sensitivity d′ is proportional to signal strength.", "No response bias between the two intervals."],
       [_P("s", "Sensitivity per unit (s)", 0.05, 5, 0.5, "d′ gained per unit of signal strength.")],
       "signal strength", "P(correct)", 0, 10, _PROPORTION),
    _M("weber_fechner", "Weber–Fechner Law", "Perception and psychophysics",
       "S = k · ln(x / x₀) for x ≥ x₀, otherwise 0",
       "Perceived magnitude grows with the logarithm of stimulus intensity above the absolute threshold.",
       "Follows from Weber's observation that just-noticeable differences are a constant fraction of "
       "intensity: each doubling adds the same amount to sensation.",
       "Magnitude ratings or discrimination thresholds at several stimulus intensities.",
       "A curve that rises steeply near threshold and then flattens.",
       "If {outcome} is a judged magnitude of {predictor}, Fechner's law predicts diminishing increases "
       "at higher intensities.",
       ["Just-noticeable differences are proportional to intensity (Weber's law).",
        "Sensation is zero at the absolute threshold."],
       [_P("k", "Scale (k)", 0.1, 50, 10, "Sensation units per natural-log unit of intensity."),
        _P("x0", "Absolute threshold (x₀)", 0.1, 50, 1, "Lowest intensity that produces any sensation.")],
       "stimulus intensity", "perceived magnitude", 0, 100),
    _M("stevens_power", "Stevens' Power Law", "Perception and psychophysics",
       "ψ = k · xⁿ",
       "Perceived magnitude is a power function of stimulus intensity, with an exponent that depends on "
       "the sensory continuum.",
       "Direct magnitude estimation shows compressive exponents for some senses (brightness ≈ 0.33, "
       "loudness ≈ 0.67) and expansive ones for others (electric shock ≈ 3.5).",
       "Magnitude estimates (numbers assigned to intensities) across a wide stimulus range.",
       "A compressive (n < 1), linear (n = 1), or expansive (n > 1) curve.",
       "If participants estimate the magnitude of {predictor}, the power law predicts how {outcome} "
       "scales with intensity.",
       ["Magnitude estimates are proportional to sensation.", "One exponent describes the whole range."],
       [_P("k", "Scale (k)", 0.01, 10, 1, "Overall scale of the judgements."),
        _P("n", "Exponent (n)", 0.1, 3.5, 0.67, "Below 1 compresses, above 1 expands. Loudness is about 0.67.")],
       "stimulus intensity", "perceived magnitude", 0, 10),

    # --- Decision and choice ---------------------------------------------
    _M("softmax_choice", "Softmax (Luce) Choice Rule", "Decision and choice",
       "P(choose A) = 1 / (1 + exp(−(x − b) / τ)),  x = V_A − V_B",
       "Probability of choosing option A as its value advantage over option B grows.",
       "Choice is probabilistic: larger value differences make the better option more likely, and the "
       "temperature τ sets how deterministic choices are.",
       "Binary choices between options whose value difference you vary or can estimate.",
       "An S-shaped choice curve centred on the indifference point b.",
       "If {predictor} changes the value difference between options, the softmax rule predicts how "
       "often participants choose the better one.",
       ["Choices depend only on the value difference.", "Independence from irrelevant alternatives (Luce's choice axiom)."],
       [_P("tau", "Temperature (τ)", 0.05, 20, 1, "Higher = noisier, closer-to-random choices."),
        _P("b", "Indifference point (b)", -10, 10, 0, "Value difference at which both options are equally likely.")],
       "value difference (A − B)", "P(choose A)", -10, 10, _PROPORTION),
    _M("hyperbolic_discount", "Hyperbolic Delay Discounting", "Decision and choice",
       "V = A / (1 + k · D)",
       "Subjective value of a reward falls hyperbolically with the delay until it is received.",
       "Value drops steeply over short delays and more slowly over long ones, which predicts preference "
       "reversals as both options draw nearer.",
       "Choices between smaller-sooner and larger-later rewards, or indifference points at several delays.",
       "How quickly a reward loses value with delay, for different discount rates k.",
       "If {predictor} involves waiting for a reward, hyperbolic discounting predicts how {outcome} "
       "(subjective value) declines with delay.",
       ["Discounting depends only on delay, not on reward size.", "One discount rate per person or condition."],
       [_P("A", "Reward amount (A)", 0, 1000, 100, "Value of the reward if received now."),
        _P("k", "Discount rate (k)", 0.001, 2, 0.05, "Higher = steeper loss of value with delay (impulsivity).")],
       "delay", "subjective value", 0, 100),
    _M("exponential_discount", "Exponential Delay Discounting", "Decision and choice",
       "V = A · exp(−k · D)",
       "Subjective value of a reward falls by a constant proportion per unit of delay.",
       "The normative economic model: time-consistent preferences, so no preference reversals. Useful as a "
       "comparison curve for hyperbolic discounting.",
       "Same as hyperbolic discounting: choices or indifference points across delays.",
       "A constant-rate decline in value; compare it with the hyperbolic curve.",
       "Exponential discounting gives a time-consistent prediction of how {outcome} falls with delay.",
       ["Constant discount rate per unit time.", "Preferences do not reverse as delays shrink."],
       [_P("A", "Reward amount (A)", 0, 1000, 100, "Value of the reward if received now."),
        _P("k", "Discount rate (k)", 0.001, 2, 0.05, "Proportional loss of value per unit delay.")],
       "delay", "subjective value", 0, 100),
    _M("prospect_value", "Prospect Theory Value Function", "Decision and choice",
       "v(x) = x^α for gains;  v(x) = −λ · (−x)^β for losses",
       "Subjective value of gains and losses relative to a reference point.",
       "Concave for gains, convex for losses, and steeper for losses than gains (loss aversion λ).",
       "Choices among gambles or certain outcomes involving gains and losses.",
       "The kinked value curve; adjust curvature and loss aversion.",
       "If {predictor} frames outcomes as gains or losses, prospect theory predicts asymmetric {outcome}.",
       ["Outcomes are coded relative to a reference point.", "Probability weighting is not modelled here."],
       [_P("alpha", "Gain curvature (α)", 0.1, 1, 0.88, "Below 1 = diminishing sensitivity to larger gains. Estimated ≈ 0.88."),
        _P("beta", "Loss curvature (β)", 0.1, 1, 0.88, "Below 1 = diminishing sensitivity to larger losses. Estimated ≈ 0.88."),
        _P("lam", "Loss aversion (λ)", 1, 5, 2.25, "How much more losses weigh than equal gains. Estimated ≈ 2.25.")],
       "outcome relative to reference point", "subjective value", -100, 100, ("continuous", "ordinal", "unsure")),

    # --- Response time, movement, and effort -----------------------------
    _M("hick_hyman", "Hick–Hyman Law", "Response time and effort",
       "RT = a + b · log₂(n + 1)",
       "Choice reaction time increases with the logarithm of the number of equally likely alternatives.",
       "Each doubling of the alternatives adds a constant amount of decision time, consistent with RT "
       "tracking the information (bits) conveyed by the stimulus.",
       "Mean reaction time at several set sizes (number of possible stimuli and responses).",
       "How reaction time grows as alternatives are added.",
       "If {predictor} changes how many alternatives participants choose among, the Hick–Hyman law "
       "predicts a logarithmic rise in {outcome}.",
       ["Alternatives are equally likely.", "Stimulus–response mapping is consistent within a block."],
       [_P("a", "Base time (a, ms)", 0, 1000, 200, "Reaction time not attributable to choice."),
        _P("b", "Time per bit (b, ms)", 0, 500, 150, "Additional time for each bit of stimulus information.")],
       "number of alternatives", "reaction time (ms)", 1, 10),
    _M("fitts_law", "Fitts' Law", "Response time and effort",
       "MT = a + b · log₂(D / W + 1)",
       "Movement time to reach a target grows with the logarithm of distance over target width.",
       "Aimed movements trade speed for precision: farther or smaller targets demand more corrective "
       "control, at a roughly constant information rate.",
       "Movement time to targets at several distances (and optionally widths), e.g., mouse or reaching movements.",
       "How movement time increases with target distance for a given target width.",
       "If {predictor} changes how far or how precisely participants must move, Fitts' law predicts "
       "the resulting {outcome}.",
       ["Movements are rapid and aimed.", "Index of difficulty uses the Shannon formulation (MacKenzie, 1992)."],
       [_P("a", "Intercept (a, ms)", 0, 1000, 100, "Movement time not explained by difficulty."),
        _P("b", "Slope (b, ms/bit)", 0, 500, 150, "Additional time per bit of difficulty."),
        _P("W", "Target width (W)", 0.1, 100, 2, "Target width, in the same units as distance.")],
       "distance to target", "movement time (ms)", 0, 50),
    _M("speed_accuracy", "Speed–Accuracy Tradeoff Function", "Response time and effort",
       "d′(t) = λ · (1 − exp(−β · (t − δ))) for t > δ, otherwise 0",
       "Accuracy (d′) as a function of the processing time allowed before responding.",
       "Accuracy is at chance until information first becomes available (δ), then rises at rate β toward "
       "an asymptote λ.",
       "Accuracy under several response deadlines or response-signal delays.",
       "When accuracy starts to rise, how fast, and where it levels off.",
       "If {predictor} changes how much time participants have, the speed–accuracy function predicts "
       "{outcome} at each deadline.",
       ["Responses are made at the imposed deadline.", "Accuracy is measured as d′."],
       [_P("lam", "Asymptotic accuracy (λ, d′)", 0, 5, 3, "Accuracy with unlimited time."),
        _P("beta", "Rate (β, per s)", 0.1, 20, 3, "How quickly accuracy approaches the asymptote."),
        _P("delta", "Intercept (δ, s)", 0, 1, 0.3, "Time at which accuracy first rises above chance.")],
       "processing time (s)", "accuracy (d′)", 0, 3),
    _M("effort_discount", "Effort Discounting (parabolic)", "Response time and effort",
       "SV = R − k · E²",
       "Subjective value of a reward falls with the square of the effort required to obtain it.",
       "Small amounts of effort cost little, but costs accelerate as effort increases. Reported for "
       "physical effort; cognitive effort costs can be measured with a similar choice procedure "
       "(Westbrook et al., 2013).",
       "Choices between low-effort/smaller and high-effort/larger rewards, or indifference points across effort levels.",
       "How fast a reward loses value as required effort rises; negative values mean it is not worth the effort.",
       "If {predictor} raises cognitive or physical demand, effort discounting predicts how {outcome} "
       "(willingness or subjective value) declines.",
       ["Effort cost is quadratic in effort level.", "Effort is expressed in comparable units (e.g., % of maximum force)."],
       [_P("R", "Reward value (R)", 0, 1000, 100, "Value of the reward with no effort."),
        _P("k", "Effort sensitivity (k)", 0, 10, 1, "Higher = effort reduces value faster.")],
       "effort level", "subjective value", 0, 10, ("continuous", "ordinal", "unsure")),

    # --- Learning and memory ---------------------------------------------
    _M("rescorla_wagner", "Rescorla–Wagner Learning", "Learning and memory",
       "Vₙ = λ · (1 − (1 − αβ)ⁿ)",
       "Associative strength after n reinforced trials, updated in proportion to the prediction error.",
       "Learning is driven by surprise: each trial changes associative strength by a fraction of the "
       "difference between the outcome (λ) and current expectation.",
       "Responding (e.g., conditioned responses, choice of the rewarded cue) across learning trials.",
       "A negatively accelerated learning curve; adjust learning rate and asymptote.",
       "If {outcome} reflects learning from feedback across trials, the Rescorla–Wagner rule predicts "
       "a negatively accelerated rise.",
       ["Every trial is reinforced (acquisition only).", "A single cue; no cue competition modelled here."],
       [_P("lam", "Asymptote (λ)", 0, 100, 100, "Maximum associative strength the outcome supports."),
        _P("ab", "Learning rate (αβ)", 0.01, 1, 0.2, "Fraction of the prediction error learned per trial.")],
       "trial", "associative strength", 0, 30),
    _M("ebbinghaus_savings", "Ebbinghaus Savings Function", "Learning and memory",
       "b = 100 · k / ((log₁₀ t)^c + k),  t in minutes (t ≥ 1)",
       "Percentage of original learning time saved when relearning, as a function of time since learning.",
       "Ebbinghaus's own fitted formula for his relearning (savings) data, with k = 1.84 and c = 1.25.",
       "Time to relearn material to criterion after several retention intervals, compared with original learning time.",
       "Savings falling rapidly over the first hours and slowly over days.",
       "If {outcome} is how much faster participants relearn after a delay, the savings function "
       "predicts its decline over time.",
       ["Retention is measured by savings in relearning.", "Time is in minutes since original learning."],
       [_P("k", "Scale (k)", 0.1, 10, 1.84, "Ebbinghaus's estimate: 1.84."),
        _P("c", "Exponent (c)", 0.5, 3, 1.25, "Ebbinghaus's estimate: 1.25.")],
       "minutes since learning", "savings (%)", 1, 44640),
    _M("practice_power", "Power Law of Practice", "Learning and memory",
       "RT(N) = a + b · N^(−c)",
       "Performance time decreases as a power function of the amount of practice.",
       "Improvement is fast early and slows with practice, approaching an asymptote a.",
       "Response or completion time across many practice trials or sessions.",
       "How quickly performance time drops with practice and where it levels off.",
       "If {outcome} is a speed measure that improves with practice, the power law of practice "
       "predicts its decline.",
       ["Practice is on a consistent task.", "Improvement follows one power function."],
       [_P("a", "Asymptote (a, ms)", 0, 2000, 300, "Fastest time reachable with unlimited practice."),
        _P("b", "Initial excess (b, ms)", 0, 5000, 1000, "How much slower than the asymptote performance starts."),
        _P("c", "Learning rate (c)", 0.01, 2, 0.5, "Higher = faster improvement.")],
       "practice trials", "response time (ms)", 1, 100),

    # --- Sequential sampling: drift-diffusion ----------------------------
    _M("ddm_accuracy", "Drift-Diffusion Model — accuracy", "Drift-diffusion model",
       "P(correct) = 1 / (1 + exp(−2 · A · k · x))",
       "Accuracy of two-choice decisions as stimulus strength increases, from the diffusion model with "
       "drift proportional to strength.",
       "Noisy evidence accumulates until it reaches one of two bounds. Drift rate (k × strength) sets the "
       "average direction; bound height A sets how much evidence is needed.",
       "Accuracy and response time for two-choice decisions at several stimulus strengths (e.g., motion coherence).",
       "Accuracy rising from 50% with stimulus strength; higher bounds give higher accuracy.",
       "If {predictor} changes how strong or clear the evidence is, the diffusion model predicts "
       "{outcome} accuracy; pair it with the response-time curve.",
       ["Unbiased starting point; no across-trial variability (Palmer et al., 2005).",
        "Drift rate is proportional to stimulus strength.", "Diffusion noise fixed at 1."],
       [_P("A", "Bound (A)", 0.1, 3, 0.8, "Distance from start to each decision bound. Higher = more cautious."),
        _P("k", "Sensitivity (k)", 0.1, 30, 10, "Drift rate per unit stimulus strength.")],
       "stimulus strength", "P(correct)", 0, 0.5, _PROPORTION),
    _M("ddm_rt", "Drift-Diffusion Model — mean RT", "Drift-diffusion model",
       "RT = (A / (k·x)) · tanh(A · k · x) + T_R",
       "Mean response time of two-choice decisions as stimulus strength increases.",
       "Weaker evidence takes longer to reach a bound; non-decision time T_R covers encoding and motor "
       "response.",
       "Mean response time for two-choice decisions at several stimulus strengths.",
       "Response time falling as evidence strengthens; higher bounds slow responses.",
       "If {predictor} changes evidence strength, the diffusion model predicts slower {outcome} for weaker evidence.",
       ["Unbiased starting point; no across-trial variability (Palmer et al., 2005).",
        "Same bound and sensitivity as the accuracy curve.", "Time in seconds."],
       [_P("A", "Bound (A)", 0.1, 3, 0.8, "Distance from start to each decision bound."),
        _P("k", "Sensitivity (k)", 0.1, 30, 10, "Drift rate per unit stimulus strength."),
        _P("TR", "Non-decision time (T_R, s)", 0, 1, 0.35, "Time for encoding and responding.")],
       "stimulus strength", "mean RT (s)", 0, 0.5),
])

# Families for the existing four models
for _m in MODEL_REGISTRY[:4]:
    _m.family = "Learning and memory" if _m.model_id != "linear" else "Statistical"
    if _m.model_id in ("exp_decay", "power_law"):
        _m.x_label, _m.y_label = "time since learning", "recall (%)"


_REGISTRY_BY_ID: dict[str, ModelSpec] = {m.model_id: m for m in MODEL_REGISTRY}


# ---------------------------------------------------------------------------
# Compatibility filter
# ---------------------------------------------------------------------------

def _safe_exp(z: float) -> float:
    return math.exp(max(-700.0, min(700.0, z)))


def _phi(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _ddm_rt(x, p):
    A, k, tr = p["A"], p["k"], p["TR"]
    y = A * k * abs(x)
    decision = A * A if y < 1e-9 else (A / (k * abs(x))) * math.tanh(y)
    return decision + tr


_EVALUATORS = {
    "psychometric": lambda x, p: p["gamma"] + (1 - p["gamma"] - p["lapse"]) * _phi((x - p["alpha"]) / p["beta"]),
    "sdt_2afc": lambda x, p: _phi(p["s"] * x / math.sqrt(2.0)),
    "weber_fechner": lambda x, p: p["k"] * math.log(x / p["x0"]) if x >= p["x0"] else 0.0,
    "stevens_power": lambda x, p: p["k"] * (max(x, 0.0) ** p["n"]),
    "softmax_choice": lambda x, p: 1.0 / (1.0 + _safe_exp(-(x - p["b"]) / p["tau"])),
    "hyperbolic_discount": lambda x, p: p["A"] / (1.0 + p["k"] * max(x, 0.0)),
    "exponential_discount": lambda x, p: p["A"] * _safe_exp(-p["k"] * max(x, 0.0)),
    "prospect_value": lambda x, p: (x ** p["alpha"]) if x >= 0 else -p["lam"] * ((-x) ** p["beta"]),
    "hick_hyman": lambda x, p: p["a"] + p["b"] * math.log2(max(x, 0.0) + 1.0),
    "fitts_law": lambda x, p: p["a"] + p["b"] * math.log2(max(x, 0.0) / p["W"] + 1.0),
    "speed_accuracy": lambda x, p: p["lam"] * (1.0 - _safe_exp(-p["beta"] * (x - p["delta"]))) if x > p["delta"] else 0.0,
    "effort_discount": lambda x, p: p["R"] - p["k"] * max(x, 0.0) ** 2,
    "rescorla_wagner": lambda x, p: p["lam"] * (1.0 - (1.0 - p["ab"]) ** max(x, 0.0)),
    "ebbinghaus_savings": lambda x, p: 100.0 * p["k"] / (math.log10(max(x, 1.0)) ** p["c"] + p["k"]),
    "practice_power": lambda x, p: p["a"] + p["b"] * max(x, 1.0) ** (-p["c"]),
    "ddm_accuracy": lambda x, p: 1.0 / (1.0 + _safe_exp(-2.0 * p["A"] * p["k"] * x)),
    "ddm_rt": _ddm_rt,
}


def x_axis_range(model_id: str, params: dict[str, float]) -> tuple[float, float]:
    """Default x range for a model's prediction chart."""
    spec = _REGISTRY_BY_ID.get(model_id)
    if spec is None:
        return 0.0, 10.0
    if model_id == "logistic_growth":
        x0 = params.get("x0", 5.0)
        # Start at zero for ordinary (positive) midpoints; follow negative midpoints.
        return (max(0.0, x0 - 8) if x0 >= 0 else x0 - 8), x0 + 8
    if model_id == "psychometric":
        a, b = params.get("alpha", 5.0), params.get("beta", 1.5)
        span = max(4 * b, 3.0)
        return a - span, a + span
    return spec.x_min, spec.x_max


def get_model(model_id: str) -> ModelSpec | None:
    """Return the ModelSpec for a given model_id, or None."""
