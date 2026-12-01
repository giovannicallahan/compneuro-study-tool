"""
models/batch2_models.py - Batch 2 of new models.

1. cue_combination  Bayesian optimal combination of a visual and a haptic cue
2. ddm_simulation   Drift-diffusion model simulated trial by trial
3. kuramoto         Kuramoto model of coupled oscillators (mean-field form)
4. hidden_markov    Two-state hidden Markov model with the forward (filtering) algorithm

Each record carries its own how-to guide inline.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtri

from models.registry import EquationStep, ModelRecord, ParamSpec, register


def _pct(x: float) -> str:
    return f"{100.0 * x:.0f}%"


# ===========================================================================
# 1. Bayesian cue combination (vision and touch)
# ===========================================================================

_CUE_X = np.linspace(10.0, 100.0, 1801)   # object size axis, mm (step 0.05 mm)


def _gauss(x, mu: float, sd: float):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))


def _cue_combine(xv: float, xh: float, sv: float, sh: float):
    """Reliability-weighted average of two Gaussian cues (flat prior)."""
    rv, rh = 1.0 / (sv * sv), 1.0 / (sh * sh)
    wv = rv / (rv + rh)
    est = wv * xv + (1.0 - wv) * xh
    sd = math.sqrt(1.0 / (rv + rh))
    return est, wv, sd


def _cue_sim(params):
    xv = float(params["x_v"])
    xh = float(params["x_h"])
    sv = float(params["sd_v"])
    sh = float(params["sd_h"])
    est, wv, sd = _cue_combine(xv, xh, sv, sh)
    x = _CUE_X
    y_v = _gauss(x, xv, sv)
    y_h = _gauss(x, xh, sh)
    y_c = _gauss(x, est, sd)
    traces = [
        {"name": f"Vision alone (centre {xv:.1f} mm, SD {sv:.1f})", "x": x, "y": y_v},
        {"name": f"Touch alone (centre {xh:.1f} mm, SD {sh:.1f})", "x": x, "y": y_h},
        {"name": f"Combined (centre {est:.1f} mm, SD {sd:.2f})", "x": x, "y": y_c},
    ]
    caption = (
        f"The combined estimate is {est:.1f} mm. Vision gets a weight of {wv:.3f} and touch "
        f"{1.0 - wv:.3f}, because each cue is weighted by its reliability (one over its variance). "
        f"The combined SD is {sd:.3f} mm, smaller than vision alone ({sv:.1f} mm) and touch "
        f"alone ({sh:.1f} mm)."
    )
    return {"x": x, "y": y_c, "traces": traces, "caption": caption}


register(ModelRecord(
    id="cue_combination",
    name="Bayesian Cue Combination",
    family="Bayesian models",
    level="intro",
    cogviz_id=None,
    one_line=(
        "Two noisy senses report the same thing; the best combined estimate is an average "
        "that gives more weight to the more reliable sense."
    ),
    question_it_answers=(
        "When sight and touch disagree about the size of an object, how should the brain "
        "combine them, and how much better is the combined guess than either sense alone?"
    ),
    everyday_example=(
        "You pick up a box in a dim room. Your eyes say it is about 52 mm wide, your fingers "
        "say about 58 mm. In good light you would trust your eyes more; in the dark you would "
        "lean on your fingers. Either way, using both gives a steadier guess than using one."
    ),
    params=[
        ParamSpec(
            "x_v", "x_V", "Visual estimate", 40.0, 70.0, 52.0, 0.5, "mm",
            "The size that vision reports on this trial: the centre of the visual likelihood curve.",
            "The visual curve moves right and the combined estimate follows it, by the weight on "
            "vision times the change (0.8 mm per mm at the default noise levels).",
            "The visual curve moves left and the combined estimate follows it, by the weight on "
            "vision times the change.",
        ),
        ParamSpec(
            "x_h", "x_H", "Haptic estimate", 40.0, 70.0, 58.0, 0.5, "mm",
            "The size that touch (haptic sense) reports on this trial: the centre of the touch "
            "likelihood curve.",
            "The touch curve moves right and the combined estimate follows it, by the weight on "
            "touch times the change (0.2 mm per mm at the default noise levels).",
            "The touch curve moves left and the combined estimate follows it, by the weight on "
            "touch times the change.",
        ),
        ParamSpec(
            "sd_v", "σ_V", "Visual noise (SD)", 0.5, 10.0, 2.0, 0.5, "mm",
            "How much the visual estimate scatters from trial to trial: the standard deviation "
            "(SD) of the visual likelihood. Small means vision is reliable.",
            "The visual curve gets wider and lower, the weight on vision falls, the combined "
            "estimate moves toward the haptic estimate, and the combined SD grows (but stays "
            "below both single-cue SDs).",
            "The visual curve gets narrower and taller, the weight on vision rises, the combined "
            "estimate moves toward the visual estimate, and the combined SD shrinks.",
        ),
        ParamSpec(
            "sd_h", "σ_H", "Haptic noise (SD)", 0.5, 10.0, 4.0, 0.5, "mm",
            "How much the touch estimate scatters from trial to trial: the standard deviation "
            "of the touch likelihood. Small means touch is reliable.",
            "The touch curve gets wider and lower, the weight on vision rises, the combined "
            "estimate moves toward the visual estimate, and the combined SD grows (but stays "
            "below both single-cue SDs).",
            "The touch curve gets narrower and taller, the weight on touch rises, the combined "
            "estimate moves toward the haptic estimate, and the combined SD shrinks.",
        ),
    ],
    simulate=_cue_sim,
    x_label="Object size (mm)",
    y_label="Likelihood (probability density per mm)",
    equation_steps=[
        EquationStep(
            r"x_V \sim \mathcal{N}(s, \sigma_V^2), \quad x_H \sim \mathcal{N}(s, \sigma_H^2)",
            "The object has a true size s. Vision reports x_V and touch reports x_H. Each report "
            "is the true size plus noise drawn from a bell-shaped (normal) distribution, with "
            "standard deviation sigma_V for vision and sigma_H for touch.",
        ),
        EquationStep(
            r"w_V = \frac{1/\sigma_V^2}{1/\sigma_V^2 + 1/\sigma_H^2}, \quad w_H = 1 - w_V",
            "Each cue's reliability is one over its variance (the SD squared). The weight w_V on "
            "vision is its share of the total reliability; touch gets the rest, w_H.",
        ),
        EquationStep(
            r"\hat{s} = w_V\, x_V + w_H\, x_H",
            "The combined estimate s-hat is the weighted average of the two reports. It always "
            "lies between them, closer to the more reliable one.",
        ),
        EquationStep(
            r"\sigma_{VH}^2 = \frac{\sigma_V^2\, \sigma_H^2}{\sigma_V^2 + \sigma_H^2} \le \min(\sigma_V^2, \sigma_H^2)",
            "The combined variance sigma_VH squared is smaller than either single-cue variance, "
            "so the combined estimate scatters less than either sense alone. With equal noise it "
            "is half the single-cue variance.",
        ),
    ],
    assumptions=[
        "Both senses measure the same object, so their errors come from noise, not from a real difference.",
        "Each sense's noise is normal (bell-shaped), unbiased, and independent of the other sense's noise.",
        "There is no prior preference for some sizes over others (a flat prior), so the combined estimate depends only on the two cues.",
        "The observer knows how reliable each sense is on this trial.",
    ],
    when_not_to_use=[
        "When the two cues may come from different objects or events (a large conflict); a causal inference model, which also decides whether to combine at all, is needed.",
        "When one cue is biased, not just noisy; weighting by reliability alone then gives a biased estimate.",
        "When there is a strong prior, for example a known typical size; use full Bayesian inference with the prior included.",
    ],
    check_yourself=[
        {
            "q": "Vision has an SD of 2 mm and touch an SD of 4 mm. What weight does vision get?",
            "a": "Reliabilities are 1/4 and 1/16. Vision's share is (1/4) / (1/4 + 1/16) = 0.8, "
                 "so vision gets 0.8 and touch 0.2.",
        },
        {
            "q": "Both senses have an SD of 3 mm. What is the SD of the combined estimate?",
            "a": "The combined variance is (9 x 9) / (9 + 9) = 4.5, so the SD is about 2.12 mm: "
                 "the single-cue SD divided by the square root of 2.",
        },
        {
            "q": "Can the combined estimate lie outside the range between the two cues?",
            "a": "No. It is a weighted average with positive weights that add up to 1, so it "
                 "always lies between the visual and the haptic estimate.",
        },
    ],
    expert=(
        "**Derivation.**  With a flat prior, the posterior over s is proportional to the product "
        "of the two Gaussian likelihoods. A product of Gaussians is Gaussian, with precision equal "
        "to the sum of the precisions and mean equal to the precision-weighted average. This is "
        "the maximum-likelihood estimate; it is also the minimum-variance unbiased linear "
        "combination of the two cues.\n\n"
        "**Testing it.**  Measure each cue alone with a two-interval discrimination task: the "
        "just-noticeable difference gives sigma_V and sigma_H. These predict the weights and the "
        "bimodal threshold with no free parameters. Then present small conflicts between the cues "
        "and fit the point of subjective equality to estimate the empirical weights (Ernst & "
        "Banks, 2002). Compare both predictions with the data; the variance reduction is the "
        "stronger test, since weights alone can match by chance.\n\n"
        "**Identifiability.**  Weights depend only on the ratio sigma_V / sigma_H, so a common "
        "scaling of both noises leaves the weights unchanged. That is why the single-cue "
        "thresholds must be measured separately. Shifting the weights by degrading one cue (for "
        "example, blurring the visual display) is the key manipulation.\n\n"
        "**Variants.**  Adding a Gaussian prior (a third cue with its own mean and reliability); "
        "correlated cue noise; robust combination, where a cue in large conflict is down-weighted "
        "or vetoed; and Bayesian causal inference, which weighs whether the cues share a cause."
    ),
    references=[
        {"authors": "Ernst, M. O., & Banks, M. S.", "year": 2002,
         "title": "Humans integrate visual and haptic information in a statistically optimal fashion",
         "journal": "Nature, 415, 429-433", "url": ""},
        {"authors": "Alais, D., & Burr, D.", "year": 2004,
         "title": "The ventriloquist effect results from near-optimal bimodal integration",
         "journal": "Current Biology, 14, 257-262", "url": ""},
        {"authors": "Landy, M. S., Maloney, L. T., Johnston, E. B., & Young, M.", "year": 1995,
         "title": "Measurement and modeling of depth cue combination: In defense of weak fusion",
         "journal": "Vision Research, 35, 389-412", "url": ""},
    ],
    presets=[
        {"label": "Vision more reliable", "params": {"x_v": 52.0, "x_h": 58.0, "sd_v": 2.0, "sd_h": 4.0}},
        {"label": "Equally reliable", "params": {"x_v": 52.0, "x_h": 58.0, "sd_v": 3.0, "sd_h": 3.0}},
        {"label": "Blurred vision", "params": {"x_v": 52.0, "x_h": 58.0, "sd_v": 8.0, "sd_h": 4.0}},
    ],
    prerequisites=["gaussian_inference"],
    guide={
        "what_for": (
            "You use this model when two senses (or two cues within one sense) give separate, noisy "
            "estimates of the same thing. It predicts how much each cue should count, and how much "
            "more precise the combined judgement should be. Comparing those predictions with "
            "people's judgements tests whether they combine cues in the statistically best way."
        ),
        "read_chart": (
            "The x axis is object size in millimetres. Each curve is a likelihood: how well each "
            "possible size fits what one sense reported. Its centre is that sense's estimate and "
            "its width is that sense's noise. The third curve is the combined estimate. A narrow, "
            "tall curve means a precise estimate. The caption gives the combined estimate, the "
            "weight on vision and the combined SD."
        ),
        "try_this": [
            "Click Vision more reliable, then Equally reliable, then Blurred vision. The weight on "
            "vision goes from 0.80 to 0.50 to 0.20, and the combined estimate moves from 53.2 mm "
            "to 55.0 mm to 56.8 mm, toward whichever sense is more reliable.",
            "Click Equally reliable. Both senses have an SD of 3 mm, and the combined SD is 2.12 mm. "
            "Two equal cues cut the SD by a factor of the square root of 2.",
            "Click Vision more reliable and drag Haptic estimate from 58 to 68 mm. The touch curve "
            "moves 10 mm, but the combined estimate only moves 2 mm (from 53.2 to 55.2 mm), "
            "because touch has a weight of 0.2.",
        ],
        "in_a_study": (
            "First measure each cue alone, for example with a two-interval size discrimination task "
            "for vision only and for touch only, to get each sense's SD. Use these to predict the "
            "weights and the combined SD. Then test with both senses together, adding small "
            "conflicts between the cues, and compare the measured weights and threshold with the "
            "predictions. Repeat at several noise levels (for example, by blurring the display)."
        ),
        "common_mistake": (
            "Checking only that the combined estimate lies between the two cues. Many simple rules "
            "do that. The specific prediction of optimal combination is the reduction in variance: "
            "the combined judgement should be more precise than the better single cue, by the "
            "amount the formula gives. A second mistake is to take the noise levels from the "
            "combined condition instead of measuring each cue alone."
        ),
    },
))


# ===========================================================================
# 2. Drift-diffusion model simulated trial by trial
# ===========================================================================

_DDM_TRIALS = 5000
_DDM_DT = 0.001      # simulation step, s
_DDM_BLOCK = 250     # steps simulated at once for the trials still running
_DDM_SEED = 2024
_DDM_BINS = 50


def _ddm_run(v: float, a: float):
    """Simulate decision times and choices for an unbiased Wiener process.

    Evidence starts at a/2, drifts at v per second with noise SD 1 per square root of a
    second, and stops at 0 (error) or a (correct). Each step also checks, with the exact
    Brownian-bridge probability, whether the path touched a bound between two time points,
    so the 1 ms grid does not let paths slip past a bound unseen.
    """
    rng = np.random.default_rng(_DDM_SEED)
    dt = _DDM_DT
    sq = math.sqrt(dt)
    k = 2.0 / dt
    pos = np.full(_DDM_TRIALS, a / 2.0)
    active = np.arange(_DDM_TRIALS)
    dtime = np.empty(_DDM_TRIALS)
    upper = np.zeros(_DDM_TRIALS, dtype=bool)
    t0 = 0
    while active.size:
        m = active.size
        inc = rng.standard_normal((m, _DDM_BLOCK))
        inc *= sq
        inc += v * dt
        path = np.cumsum(inc, axis=1)
        path += pos[active, None]
        prev = np.empty_like(path)
        prev[:, 0] = pos[active]
        prev[:, 1:] = path[:, :-1]
        e = rng.standard_exponential((m, _DDM_BLOCK))
        # Bridge: P(touch bound between samples) = exp(-2 d0 d1 / dt), d = distance to bound.
        hit_up = (path >= a) | ((a - path) * (a - prev) * k < e)
        hit_lo = (path <= 0.0) | (path * prev * k < e)
        hit = hit_up | hit_lo
        done_row = hit.any(axis=1)
        first = np.argmax(hit, axis=1)
        rows = np.flatnonzero(done_row)
        f = first[rows]
        ids = active[rows]
        dtime[ids] = (t0 + f + 0.5) * dt
        fu = hit_up[rows, f]
        fl = hit_lo[rows, f]
        upper[ids] = np.where(fu & fl, path[rows, f] > a / 2.0, fu)
        pos[active] = path[:, -1]
        active = active[~done_row]
        t0 += _DDM_BLOCK
    return dtime, upper


def _ddm_theory(v: float, a: float) -> tuple[float, float]:
    """Closed-form accuracy and mean decision time (s) for the unbiased model, noise SD 1."""
    if abs(v) < 1e-12:
        return 0.5, a * a / 4.0
    return 1.0 / (1.0 + math.exp(-v * a)), a / (2.0 * v) * math.tanh(v * a / 2.0)


def _ddm_sim(params):
    v = float(params["v"])
    a = float(params["a"])
    ter = float(params["ter"])
    dtime, upper = _ddm_run(v, a)
    rt = 1000.0 * (dtime + ter)        # ms
    ter_ms = 1000.0 * ter
    hi = 1000.0 * float(np.quantile(dtime, 0.995))
    bw = hi / _DDM_BINS
    edges = ter_ms + bw * np.arange(_DDM_BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    scale = 100.0 / _DDM_TRIALS * (10.0 / bw)   # percent of all trials per 10 ms
    h_cor = np.histogram(rt[upper], bins=edges)[0] * scale
    h_err = np.histogram(rt[~upper], bins=edges)[0] * scale
    x = np.concatenate(([0.0, ter_ms], centres))
    y_cor = np.concatenate(([0.0, 0.0], h_cor))
    y_err = np.concatenate(([0.0, 0.0], h_err))

    n_err = int((~upper).sum())
    acc = float(upper.mean())
    acc_th, mdt_th = _ddm_theory(v, a)
    mean_th = 1000.0 * (mdt_th + ter)
    traces = [
        {"name": "Correct responses", "x": x, "y": y_cor},
        {"name": "Error responses", "x": x, "y": y_err},
    ]
    caption = (
        f"Of {_DDM_TRIALS} simulated trials, {100 * acc:.1f}% are correct; the closed-form "
        f"accuracy for this model is {100 * acc_th:.1f}%. "
    )
    if n_err == 0:
        caption += (
            f"There are no errors at all. Mean RT for correct responses is "
            f"{rt[upper].mean():.0f} ms (closed form {mean_th:.0f} ms)."
        )
    else:
        cor_txt = f"{rt[upper].mean():.0f} ms" if upper.any() else "not defined"
        caption += (
            f"Mean RT is {cor_txt} for correct responses and {rt[~upper].mean():.0f} ms for "
            f"the {n_err} errors. In this model both are {mean_th:.0f} ms in theory, so any gap "
            f"between them is sampling noise."
        )
    return {"x": x, "y": y_cor, "traces": traces, "caption": caption}


register(ModelRecord(
    id="ddm_simulation",
    name="Drift-Diffusion Model (Trial-by-Trial Simulation)",
    family="Drift-diffusion model",
    level="intermediate",
    cogviz_id=None,
    one_line=(
        "Noisy evidence drifts between two bounds until it hits one; simulating many trials gives "
        "the full response-time distributions for correct and error responses."
    ),
    question_it_answers=(
        "If a decision is made by adding up noisy evidence until it reaches one of two limits, "
        "what do the response times of correct and wrong answers look like?"
    ),
    everyday_example=(
        "You watch a crowd of dots and must say whether they drift left or right. Each moment "
        "gives a little evidence, sometimes misleading. You keep a running tally and answer once "
        "it is far enough one way. Usually the tally ends on the right side; sometimes noise "
        "pushes it to the wrong side first, and you make an error."
    ),
    params=[
        ParamSpec(
            "v", "v", "Drift rate", 0.0, 4.0, 1.5, 0.1, "per s",
            "The average speed at which evidence moves toward the correct bound. It reflects how "
            "easy the stimulus is. Noise is fixed at SD 1 per square root of a second.",
            "Accuracy rises, both distributions move left and get narrower, and the error curve "
            "shrinks toward zero. A single small step can be hidden by sampling noise (about 1 "
            "point of accuracy in 5000 trials).",
            "Accuracy falls toward 50%, both distributions move right and spread out, and the "
            "error curve grows; at 0 it is about the same size as the correct curve. A single "
            "small step can be hidden by sampling noise.",
        ),
        ParamSpec(
            "a", "a", "Bound separation", 0.5, 3.0, 1.5, 0.05, "",
            "The distance between the two bounds, in the same units as the evidence. Evidence "
            "starts halfway between them. A wide separation means a cautious decision maker.",
            "Responses get slower and more spread out. With a drift rate above 0, accuracy rises; "
            "at a drift rate of 0 it stays near 50%. A single small step can be hidden by "
            "sampling noise.",
            "Responses get faster and the distributions narrower. With a drift rate above 0, "
            "accuracy falls toward 50%. A single small step can be hidden by sampling noise.",
        ),
        ParamSpec(
            "ter", "T_er", "Non-decision time", 0.1, 0.6, 0.3, 0.01, "s",
            "Time spent on things other than deciding: seeing the stimulus and making the "
            "movement. It is added to every trial.",
            "Both distributions slide right by the same amount without changing shape. Accuracy "
            "does not change.",
            "Both distributions slide left by the same amount without changing shape. Accuracy "
            "does not change.",
        ),
    ],
    simulate=_ddm_sim,
    x_label="Response time (ms)",
    y_label="Share of all trials per 10 ms (%)",
    equation_steps=[
        EquationStep(
            r"X(0) = \tfrac{a}{2}",
            "The evidence total X starts halfway between two bounds, at 0 and at a (the bound "
            "separation). Starting in the middle means no bias toward either answer.",
        ),
        EquationStep(
            r"dX = v\, dt + s\, dW",
            "In each small time step dt, evidence moves by the drift rate v times dt, plus random "
            "noise. dW is a tiny normal random step (a Wiener process); s, the noise size, is "
            "fixed at 1 here.",
        ),
        EquationStep(
            r"X(t) \ge a \Rightarrow \text{correct}, \qquad X(t) \le 0 \Rightarrow \text{error}",
            "The trial ends the first time X reaches a bound. The upper bound is the correct "
            "answer and the lower one the error. The time this takes is the decision time.",
        ),
        EquationStep(
            r"\mathrm{RT} = \text{decision time} + T_{er}",
            "The response time (RT) adds the non-decision time T_er, for seeing and moving.",
        ),
        EquationStep(
            r"P(\text{correct}) = \frac{1}{1 + e^{-v a / s^2}}, \quad E[\text{decision time}] = \frac{a}{2v} \tanh\!\left(\frac{v a}{2 s^2}\right)",
            "For this unbiased model there are exact formulas for accuracy and mean decision "
            "time (tanh is the hyperbolic tangent). At a drift rate of 0 the mean-time formula "
            "divides by zero; its limit is a squared over 4 s squared (a^2 / 4s^2). The caption compares the simulation with "
            "the accuracy formula. In this model correct and error responses have the same "
            "time distribution.",
        ),
    ],
    assumptions=[
        "Evidence starts exactly halfway between the bounds on every trial (no bias).",
        "Drift rate, bound separation and non-decision time are the same on every trial; there is no trial-to-trial variability in them.",
        "Noise is normal and has a fixed size (SD 1 per square root of a second), which sets the scale of the other parameters.",
        "Every trial ends with a response; there is no time limit.",
    ],
    when_not_to_use=[
        "When errors are clearly slower or faster than correct responses; this simple model makes them equal, and you need trial-to-trial variability in drift rate (slow errors) or start point (fast errors).",
        "When people are biased toward one answer; add a start-point parameter.",
        "When there are more than two choices; use a race or accumulator model with one accumulator per option.",
    ],
    check_yourself=[
        {
            "q": "With Drift rate at 0, what accuracy does the model give, whatever the bound separation?",
            "a": "50%. Evidence has no average direction and starts in the middle, so it is equally "
                 "likely to hit either bound first.",
        },
        {
            "q": "Drift rate is 1.5 and bound separation 1.5. What does the closed-form formula give for accuracy?",
            "a": "1 / (1 + e^(-1.5 x 1.5)) = 1 / (1 + e^(-2.25)), about 0.905, so 90.5% correct. "
                 "The 5000 simulated trials give 91.6%, about one point away, which is sampling noise.",
        },
        {
            "q": "Why do the correct and error curves have the same shape in this model?",
            "a": "With an unbiased start and no trial-to-trial variability, the time to reach "
                 "either bound has the same distribution; only how often each bound is reached "
                 "differs. So the error curve is the correct curve scaled down.",
        },
    ],
    expert=(
        "**Derivation.**  For a Wiener process with drift v, noise s, absorbing bounds at 0 and a "
        "and start z, the probability of reaching the upper bound is "
        "(1 - exp(-2vz/s^2)) / (1 - exp(-2va/s^2)); with z = a/2 this is 1 / (1 + exp(-va/s^2)). "
        "The first-passage time densities are infinite series (Ratcliff, 1978; Navarro & Fuss, "
        "2009). With z = a/2 the two conditional densities are identical. Bogacz et al. (2006) "
        "give the mean decision time used here.\n\n"
        "**Numerics on this page.**  5000 trials with a fixed seed, step 1 ms, noise s = 1. Each "
        "step also checks the Brownian-bridge chance that the path touched a bound between two "
        "samples; without this, a 1 ms grid lets paths cross unseen and inflates accuracy. This "
        "chance is exact for each bound on its own, but one random draw serves both bounds, a "
        "touch of both in one step is settled by where the path ends, and the hit time is set to "
        "the middle of the step. So the method is a bridge-corrected approximation with small "
        "discretisation error on top of sampling error. "
        "On a grid over the slider range, simulated accuracy is within 2 percentage points of the "
        "closed form (0.4 on average) and mean decision time within 4%, as expected from "
        "sampling error alone; with 100,000 trials the gaps shrink to about 0.2 points.\n\n"
        "**Fitting and parameter recovery.**  Fit drift, bound and non-decision time by maximum "
        "likelihood using the series density, by matching RT quantiles of correct and error "
        "responses, or in closed form from mean RT, RT variance and accuracy (EZ-diffusion; "
        "Wagenmakers et al., 2007). Hierarchical Bayesian fitting (for example the HDDM package) "
        "helps with few trials. Accuracy alone fixes only the product va; RTs are needed to "
        "separate v and a. Because s sets the scale, papers using s = 0.1 report parameters ten "
        "times smaller. Check parameter recovery on simulated data before interpreting fits.\n\n"
        "**Variants.**  A start-point parameter for bias; trial-to-trial variability in drift, "
        "start point and non-decision time (the full Ratcliff model); collapsing bounds; and "
        "leaky or racing accumulators."
    ),
    references=[
        {"authors": "Ratcliff, R.", "year": 1978,
         "title": "A theory of memory retrieval",
         "journal": "Psychological Review, 85, 59-108", "url": ""},
        {"authors": "Ratcliff, R., & McKoon, G.", "year": 2008,
         "title": "The diffusion decision model: Theory and data for two-choice decision tasks",
         "journal": "Neural Computation, 20, 873-922", "url": ""},
        {"authors": "Bogacz, R., Brown, E., Moehlis, J., Holmes, P., & Cohen, J. D.", "year": 2006,
         "title": "The physics of optimal decision making: A formal analysis of models of "
                  "performance in two-alternative forced-choice tasks",
         "journal": "Psychological Review, 113, 700-765", "url": ""},
        {"authors": "Navarro, D. J., & Fuss, I. G.", "year": 2009,
         "title": "Fast and accurate calculations for first-passage times in Wiener diffusion models",
         "journal": "Journal of Mathematical Psychology, 53, 222-230", "url": ""},
        {"authors": "Wagenmakers, E.-J., van der Maas, H. L. J., & Grasman, R. P. P. P.", "year": 2007,
         "title": "An EZ-diffusion model for response time and accuracy",
         "journal": "Psychonomic Bulletin & Review, 14, 3-22", "url": ""},
    ],
    presets=[
        {"label": "Easy decision", "params": {"v": 3.0, "a": 1.5, "ter": 0.3}},
        {"label": "Hard decision", "params": {"v": 0.5, "a": 1.5, "ter": 0.3}},
        {"label": "Cautious (wide bounds)", "params": {"v": 1.5, "a": 2.5, "ter": 0.3}},
    ],
    prerequisites=["ddm_accuracy", "ddm_rt"],
    guide={
        "what_for": (
            "You use this model to explain accuracy and the whole spread of response times in a "
            "two-choice task with one process. Simulating it trial by trial shows where the long "
            "right tail of response times comes from, and what the model predicts for error "
            "responses, which the mean-RT and accuracy formulas alone do not show."
        ),
        "read_chart": (
            "The x axis is response time in milliseconds. The two lines are histograms of 5000 "
            "simulated trials: one for correct responses and one for errors, drawn as a separate "
            "line. The height is the share of all trials per 10 ms, so the area under each line is "
            "that response's share of trials and the error line is small when errors are rare. "
            "Nothing happens before the non-decision time."
        ),
        "try_this": [
            "Click Easy decision, then Hard decision. Accuracy drops from about 99% to about 69%, "
            "the error line grows, and both curves stretch to the right: mean RT goes from about "
            "540 ms to about 840 ms.",
            "Click Cautious (wide bounds). Compared with the default settings, accuracy rises from "
            "about 92% to 98%, but mean RT rises from about 700 ms to about 1100 ms. This is the "
            "speed-accuracy trade-off.",
            "Drag Non-decision time from 0.3 to 0.5 s. Both curves slide 200 ms to the right with "
            "no change in shape, and accuracy stays exactly the same.",
        ],
        "in_a_study": (
            "You need a two-choice task with many trials per condition (ideally a few hundred) "
            "and both accuracy and response time recorded on every trial, for errors too. Fit drift "
            "rate, bound separation and non-decision time per participant and condition, and check "
            "that the model reproduces the RT quantiles of correct and error responses. A typical "
            "test: a speed instruction should change the bound, a harder stimulus the drift rate."
        ),
        "common_mistake": (
            "Analysing accuracy and mean RT separately and reading a change in one as a change in "
            "ability. A shift in caution (bound separation) changes both in opposite directions. "
            "Another mistake is ignoring error RTs: this simple model predicts errors as fast as "
            "correct responses, and real data often disagree, which calls for trial-to-trial "
            "variability."
        ),
    },
))


# ===========================================================================
# 3. Kuramoto model of coupled oscillators
# ===========================================================================

_KUR_T = 100.0
_KUR_DT = 0.05       # RK4 step
_KUR_SEED = 7
_KUR_LATE = 0.6      # the "late" window is the last 40% of the run
_KC_FACTOR = math.sqrt(8.0 / math.pi)   # K_c = 2 / (pi g(0)) = sqrt(8/pi) * sigma for a Gaussian


def _kur_run(K: float, sigma: float, n: int):
    rng = np.random.default_rng(_KUR_SEED)
    th = rng.uniform(0.0, 2.0 * math.pi, n)
    # Natural frequencies placed evenly through a Gaussian (its quantiles), mean 0, SD sigma.
    om = sigma * ndtri((np.arange(n) + 0.5) / n)
    steps = int(round(_KUR_T / _KUR_DT))
    dt = _KUR_DT

    def rate(phase):
        c, s = np.cos(phase), np.sin(phase)
        # K r sin(psi - theta) = K (Y cos theta - X sin theta), X, Y = mean cos, mean sin
        return om + K * (s.mean() * c - c.mean() * s)

    r = np.empty(steps + 1)
    r[0] = math.hypot(np.cos(th).mean(), np.sin(th).mean())
    late_step = int(round(_KUR_LATE * steps))
    th_late = th.copy()
    for k in range(steps):
        k1 = rate(th)
        k2 = rate(th + 0.5 * dt * k1)
        k3 = rate(th + 0.5 * dt * k2)
        k4 = rate(th + dt * k3)
        th = th + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        r[k + 1] = math.hypot(np.cos(th).mean(), np.sin(th).mean())
        if k + 1 == late_step:
            th_late = th.copy()
    span = _KUR_T - late_step * dt
    w_eff = (th - th_late) / span
    locked = np.abs(w_eff - np.median(w_eff)) < 0.01 * sigma
    t = np.linspace(0.0, _KUR_T, steps + 1)
    return t, r, float(locked.mean()), float(r[late_step:].mean())


def _kur_sim(params):
    K = float(params["K"])
    sigma = float(params["sigma"])
    n = max(2, int(round(float(params["n"]))))
    t, r, locked, r_late = _kur_run(K, sigma, n)
    kc = _KC_FACTOR * sigma
    random_level = 1.0 / math.sqrt(n)
    if K <= 0.0 or r_late < 1.5 * random_level + 0.05:
        state = "the population looks incoherent in this run"
    elif r_late >= 0.9:
        state = "the population looks synchronised in this run"
    else:
        state = "the population looks partly synchronised in this run"
    if K <= 0.0:
        lock_txt = (
            "With no coupling nothing pulls the oscillators together, so none is locked; r only "
            "shows chance alignment."
        )
    else:
        lock_txt = (
            f"{_pct(locked)} of the {n} oscillators run within 0.01 SD of a common frequency "
            f"over that window."
        )
    side = "above" if K > kc else ("below" if K < kc else "equal to")
    caption = (
        f"Over the last 40% of the run, r averages {r_late:.2f} (the chance level for {n} "
        f"oscillators is about {random_level:.2f}), so {state}. {lock_txt} The natural "
        f"frequencies follow a bell-shaped (Gaussian) distribution with SD {sigma:.2f}. For a very "
        f"large population, synchrony begins at the critical coupling sqrt(8/pi) x SD, about "
        f"1.60 x SD, here {kc:.2f}; this coupling ({K:.1f}) is {side} it. Small populations and a "
        f"finite run blur this switch."
    )
    return {"x": t, "y": r, "traces": [{"name": "Order parameter r (synchrony)", "x": t, "y": r}],
            "caption": caption}


register(ModelRecord(
    id="kuramoto",
    name="Kuramoto Model of Coupled Oscillators",
    family="Dynamical systems",
    level="intermediate",
    cogviz_id=None,
    one_line=(
        "Many oscillators, each with its own natural rhythm, pull on each other's timing; above "
        "a critical coupling strength they fall into step."
    ),
    question_it_answers=(
        "When many things that each have their own rhythm influence each other, how strong must "
        "that influence be before they start to move in step?"
    ),
    everyday_example=(
        "After a concert the audience claps, each person at their own pace. People hear the "
        "claps around them and nudge their own timing toward it. If the nudging is weak, the "
        "clapping stays a jumble. If it is strong enough, the hall suddenly claps in one rhythm."
    ),
    params=[
        ParamSpec(
            "K", "K", "Coupling strength", 0.0, 5.0, 2.0, 0.1, "per time unit",
            "How strongly each oscillator is pulled toward the average rhythm of the group.",
            "Below the critical coupling (1.60 times the frequency spread) r stays near its small "
            "random level, wobbling by a few hundredths either way; above it, more oscillators "
            "lock together and r settles higher.",
            "Above the critical coupling, fewer oscillators stay locked and r settles lower. Below "
            "it the population is incoherent and r stays near its small random level, wobbling by a "
            "few hundredths either way (in small populations the switch is blurred).",
        ),
        ParamSpec(
            "sigma", "σ", "Frequency spread (SD)", 0.1, 2.0, 1.0, 0.05, "per time unit",
            "How different the oscillators' own natural rhythms are: the standard deviation of "
            "their natural frequencies (in radians per time unit) around the mean.",
            "The critical coupling rises (it is 1.60 times this SD), so at a fixed coupling fewer "
            "oscillators lock and r settles lower. With coupling at 0 r stays at its random level, "
            "and with very few oscillators r can wobble by a few hundredths.",
            "The critical coupling falls, so at a fixed coupling more oscillators lock and r "
            "settles higher. With coupling at 0 r stays at its random level, and with very few "
            "oscillators r can wobble by a few hundredths.",
        ),
        ParamSpec(
            "n", "N", "Number of oscillators", 10.0, 500.0, 200.0, 10.0, "",
            "How many oscillators are in the population.",
            "The r line gets smoother, and the random level of r in an incoherent population "
            "falls (it is about 1 divided by the square root of the number, 0.07 for 200).",
            "The r line gets jumpier, and even an incoherent population shows a higher random "
            "level of r (about 0.3 for 10 oscillators), so small groups can look partly in step by chance.",
        ),
    ],
    simulate=_kur_sim,
    x_label="Time (model units)",
    y_label="Order parameter r (0 = no synchrony, 1 = full synchrony)",
    equation_steps=[
        EquationStep(
            r"\frac{d\theta_i}{dt} = \omega_i",
            "Each oscillator i has a phase theta_i, its position around a circle (like the hand "
            "of a clock). On its own it goes round at its natural frequency omega_i. The natural "
            "frequencies differ from one oscillator to the next.",
        ),
        EquationStep(
            r"\frac{d\theta_i}{dt} = \omega_i + \frac{K}{N} \sum_{j=1}^{N} \sin(\theta_j - \theta_i)",
            "Add coupling. Every oscillator j pulls oscillator i toward its own phase, with "
            "strength K (the coupling strength) shared over all N oscillators. The sine is "
            "positive when j is ahead, so i speeds up, and negative when j is behind.",
        ),
        EquationStep(
            r"r \cos\psi = \frac{1}{N} \sum_{j} \cos\theta_j, \quad r \sin\psi = \frac{1}{N} \sum_{j} \sin\theta_j",
            "Treat each phase as a point on a circle and average the points. The average has a "
            "length r (the order parameter) and an angle psi (the group's average phase). r is 1 "
            "when all phases are equal and near 0 when they are scattered.",
        ),
        EquationStep(
            r"\frac{d\theta_i}{dt} = \omega_i + K r \sin(\psi - \theta_i)",
            "The same model in mean-field form: each oscillator is pulled only toward the group's "
            "average phase psi, with strength K times r. More synchrony gives a stronger pull, "
            "which gives more synchrony.",
        ),
        EquationStep(
            r"K_c = \frac{2}{\pi g(0)} = \sqrt{\frac{8}{\pi}}\, \sigma \approx 1.60\, \sigma",
            "For a very large population, synchrony starts at the critical coupling K_c. g(0) is "
            "the height of the frequency distribution at its centre. For a bell-shaped (Gaussian) "
            "distribution with SD sigma this gives about 1.60 times sigma.",
        ),
    ],
    assumptions=[
        "Every oscillator is coupled equally to every other one (all-to-all, mean-field coupling).",
        "Natural frequencies follow a Gaussian distribution; on this page they are placed evenly through it, so only the start phases are random (fixed seed).",
        "There is no noise; each oscillator's rhythm changes only through the coupling.",
        "Coupling depends only on the sine of the phase difference.",
    ],
    when_not_to_use=[
        "When coupling depends on distance or a network structure; use a network Kuramoto model with a coupling matrix.",
        "When the oscillators' amplitude matters, not only their timing; use a model with amplitude, such as coupled Stuart-Landau oscillators.",
        "When signals take time to travel between oscillators; add delays, which can change the critical coupling.",
    ],
    check_yourself=[
        {
            "q": "The frequency spread (SD) is 1.5. Roughly what coupling is needed for a large population to start synchronising?",
            "a": "About 1.60 x 1.5 = 2.4. Below that the population stays incoherent; above it a "
                 "growing group of oscillators locks together.",
        },
        {
            "q": "With Coupling strength at 0, why is r not exactly 0?",
            "a": "With a finite number of oscillators, the scattered phases do not cancel exactly. "
                 "r wanders around a small level of about 1 divided by the square root of the number "
                 "of oscillators.",
        },
        {
            "q": "In the partly synchronised state, which oscillators lock first?",
            "a": "Those whose natural frequencies are closest to the average. An oscillator locks "
                 "when its natural frequency differs from the average by less than K times r; the "
                 "fast and slow outliers keep drifting.",
        },
    ],
    expert=(
        "**Derivation.**  Multiplying the order parameter definition by exp(-i theta_i) turns the "
        "all-to-all sum into the mean-field form. In the stationary partly locked state, "
        "oscillators with |omega_i| <= K r sit at sin(theta_i - psi) = omega_i / (K r) and the "
        "rest drift. Self-consistency gives r = K r times the integral of cos^2(theta) "
        "g(K r sin theta) over [-pi/2, pi/2]; letting r tend to 0 gives K_c = 2 / (pi g(0)) "
        "(Kuramoto, 1984; Strogatz, 2000). For a Gaussian with SD sigma, g(0) = 1 / (sigma "
        "sqrt(2 pi)), so K_c = sqrt(8/pi) sigma, about 1.60 sigma. For a Lorentzian of half-width "
        "gamma, K_c = 2 gamma and r = sqrt(1 - K_c/K) exactly.\n\n"
        "**Numerics on this page.**  Fourth-order Runge-Kutta, step 0.05, 100 time units. "
        "Frequencies are the Gaussian quantiles, start phases uniform with a fixed seed. The "
        "caption's label comes from the mean r over the last 40% of the run: incoherent below "
        "1.5 / sqrt(N) + 0.05 (or whenever K = 0), synchronised at 0.9 or more, partly "
        "synchronised in between. It also reports the share of oscillators whose average "
        "frequency over that window is within 0.01 SD of the median; this finite-window test is "
        "a guide, not proof of locking. With 200 or 500 oscillators and SD 1 the label switches "
        "from incoherent to partly synchronised at K = 1.6, matching K_c = 1.60 for a very large "
        "population.\n\n"
        "**Fitting and identifiability.**  In neuroscience the model is used to interpret phase "
        "synchrony in recordings rather than fitted directly. Only the ratio K / sigma matters "
        "for whether a population synchronises; rescaling time changes both together. Finite "
        "populations blur the transition by about 1 / sqrt(N), so a small measured r does not "
        "prove there is no coupling.\n\n"
        "**Variants.**  Noise (which raises K_c), phase lags (Sakaguchi-Kuramoto), network and "
        "distance-dependent coupling, delays, and the Ott-Antonsen reduction, which gives exact "
        "low-dimensional equations for r with Lorentzian frequencies."
    ),
    references=[
        {"authors": "Kuramoto, Y.", "year": 1984,
         "title": "Chemical Oscillations, Waves, and Turbulence",
         "journal": "Berlin: Springer", "url": ""},
        {"authors": "Strogatz, S. H.", "year": 2000,
         "title": "From Kuramoto to Crawford: Exploring the onset of synchronization in "
                  "populations of coupled oscillators",
         "journal": "Physica D, 143, 1-20", "url": ""},
        {"authors": "Acebrón, J. A., Bonilla, L. L., Pérez Vicente, C. J., Ritort, F., & Spigler, R.",
         "year": 2005,
         "title": "The Kuramoto model: A simple paradigm for synchronization phenomena",
         "journal": "Reviews of Modern Physics, 77, 137-185", "url": ""},
    ],
    presets=[
        {"label": "Incoherent", "params": {"K": 1.0, "sigma": 1.0, "n": 200.0}},
        {"label": "Partly synchronised", "params": {"K": 2.0, "sigma": 1.0, "n": 200.0}},
        {"label": "Synchronised", "params": {"K": 4.0, "sigma": 1.0, "n": 200.0}},
    ],
    prerequisites=[],
    guide={
        "what_for": (
            "You use this model to understand how a population of rhythmic units, such as neurons "
            "firing in a rhythm, fireflies or clapping hands, can fall into step through mutual "
            "influence. It shows that synchrony switches on at a critical coupling strength that "
            "depends on how different the units' natural rhythms are."
        ),
        "read_chart": (
            "The x axis is time in model units. The y axis is the order parameter r: 0 means the "
            "phases are scattered around the circle, 1 means all oscillators are in perfect step. "
            "The run starts from random phases, so r begins low. Watch whether it stays low, "
            "rises part way, or climbs close to 1. The caption compares r with its chance level and "
            "gives the share of oscillators running at a common frequency."
        ),
        "try_this": [
            "Click Incoherent, then Partly synchronised, then Synchronised. The coupling goes from "
            "1 to 2 to 4 while the critical value is 1.60. r stays near 0.07, then settles near "
            "0.7, then near 0.96.",
            "Click Partly synchronised and drag Frequency spread (SD) from 1 up to 1.5. The "
            "critical coupling rises to 2.39, above the coupling of 2, and the population "
            "becomes incoherent.",
            "Click Incoherent and drag Number of oscillators down to 10. r now wanders around "
            "0.3 instead of staying near 0.07, even though the population is still incoherent.",
        ],
        "in_a_study": (
            "The model is used to interpret synchrony in data, for example phase locking between "
            "brain regions in EEG or between neurons in a recording. You measure phases (often from "
            "a band-pass filter and the Hilbert transform), compute r or a phase-locking value, and "
            "compare conditions. The model predicts a sharp rise in synchrony when coupling passes "
            "the critical value, relative to the spread of natural frequencies."
        ),
        "common_mistake": (
            "Treating a small nonzero r as evidence of coupling. With a finite number of "
            "oscillators, r never reaches 0 even with no coupling; its random level is about 1 over "
            "the square root of the number of units. Compare r with what shuffled or uncoupled data "
            "give before calling it synchrony."
        ),
    },
))


# ===========================================================================
# 4. Two-state hidden Markov model with forward filtering
# ===========================================================================

_HMM_T = 200       # steps per run (the chart shows run 1)
_HMM_RUNS = 400    # runs used for the average share correct
_HMM_SEED = 11


def _hmm_run(p_stay: float, sd: float):
    rng = np.random.default_rng(_HMM_SEED)
    u = rng.random((_HMM_RUNS, _HMM_T))
    eps = rng.standard_normal((_HMM_RUNS, _HMM_T))
    s = np.empty((_HMM_RUNS, _HMM_T), dtype=int)
    s[:, 0] = (u[:, 0] >= 0.5)
    for t in range(1, _HMM_T):
        s[:, t] = np.where(u[:, t] < p_stay, s[:, t - 1], 1 - s[:, t - 1])
    y = (2 * s - 1) + sd * eps        # mean -1 in state 0, +1 in state 1
    llr = 2.0 * y / (sd * sd)         # log P(y | state 1) - log P(y | state 0)
    post = np.empty((_HMM_RUNS, _HMM_T))
    b = np.full(_HMM_RUNS, 0.5)
    for t in range(_HMM_T):
        prior = b * p_stay + (1.0 - b) * (1.0 - p_stay) if t else b
        logit = np.log(prior) - np.log1p(-prior) + llr[:, t]
        b = 1.0 / (1.0 + np.exp(-np.clip(logit, -700.0, 700.0)))
        b = np.clip(b, 1e-12, 1.0 - 1e-12)
        post[:, t] = b
    return s, y, post


def _hmm_sim(params):
    p_stay = float(params["p_stay"])
    sd = float(params["noise"])
    s, y, post = _hmm_run(p_stay, sd)
    correct = (post > 0.5) == (s == 1)
    naive = (y > 0.0) == (s == 1)
    share_run = float(correct[0].mean())
    share_all = float(correct.mean())
    share_naive = float(naive.mean())
    switches = int((s[0, 1:] != s[0, :-1]).sum())
    t = np.arange(1, _HMM_T + 1)
    traces = [
        {"name": "True hidden state (0 or 1)", "x": t, "y": s[0].astype(float)},
        {"name": "Filtered probability of state 1", "x": t, "y": post[0]},
    ]
    caption = (
        f"In the run shown (with {switches} switches), the most probable state equals the true "
        f"state on {_pct(share_run)} of the {_HMM_T} time steps. Over {_HMM_RUNS} runs like it the "
        f"share is {_pct(share_all)}, against {_pct(share_naive)} from judging each observation "
        f"on its own."
    )
    return {"x": t, "y": post[0], "traces": traces, "caption": caption}


register(ModelRecord(
    id="hidden_markov",
    name="Hidden Markov Model (Two States, Forward Filtering)",
    family="Bayesian models",
    level="intermediate",
    cogviz_id=None,
    one_line=(
        "A hidden state flips now and then; from noisy observations the forward algorithm keeps "
        "track of how likely each state is at every moment."
    ),
    question_it_answers=(
        "If the world switches between two hidden situations and you only get noisy clues, how "
        "should you combine what you believed a moment ago with the clue you see now?"
    ),
    everyday_example=(
        "A friend's mood is either good or bad, and it tends to last. You cannot see the mood "
        "directly, only their replies, which are a noisy clue. One short reply does not prove a "
        "bad mood, but several in a row probably do. You update your guess with each reply, "
        "keeping in mind that moods tend to stick."
    ),
    params=[
        ParamSpec(
            "p_stay", "p", "Chance of staying in a state", 0.5, 0.99, 0.95, 0.01, "",
            "The chance that the hidden state on the next step is the same as now. 0.95 means a "
            "switch on about 1 step in 20; 0.5 means the state is a fresh coin flip every step.",
            "The hidden state switches less often, so the filter can lean more on what it believed "
            "a step before: its line gets steadier, and overall the share correct pulls further "
            "ahead of judging each observation alone. It does so by small, uneven steps: the same "
            "random numbers are reused, so raising the value only deletes some switches from the "
            "hidden sequence, and which switches go changes the result unevenly.",
            "The hidden state switches more often, so the past is a weaker guide: the filter's line "
            "jumps more with each observation and its lead over judging each observation alone "
            "shrinks overall; at 0.5 the lead is gone.",
        ),
        ParamSpec(
            "noise", "σ", "Observation noise (SD)", 0.2, 3.0, 1.0, 0.05, "",
            "How noisy each observation is: the standard deviation of the bell-shaped noise around "
            "the state's mean (-1 for state 0, +1 for state 1).",
            "Observations overlap more, so the filtered probability stays further from 0 and 1, "
            "lags more after each switch, and the average share correct over 400 runs falls.",
            "Observations become clearer, so the filtered probability moves close to 0 or 1 and "
            "follows the switches quickly; the average share correct over 400 runs rises toward 100%.",
        ),
    ],
    simulate=_hmm_sim,
    x_label="Time step",
    y_label="Hidden state (0 or 1) or probability of state 1",
    equation_steps=[
        EquationStep(
            r"P(s_t = s_{t-1}) = p",
            "The hidden state s is 0 or 1. On each time step t it stays the same with chance p "
            "(the chance of staying) and switches with chance 1 - p. This is a Markov chain: "
            "only the current state matters for the next one.",
        ),
        EquationStep(
            r"y_t \sim \mathcal{N}(\mu_{s_t}, \sigma^2), \quad \mu_0 = -1,\ \mu_1 = +1",
            "We never see s directly. Each step gives an observation y, drawn from a bell-shaped "
            "(normal) distribution around -1 in state 0 or +1 in state 1, with noise SD sigma.",
        ),
        EquationStep(
            r"\pi_t = p\, b_{t-1} + (1 - p)(1 - b_{t-1})",
            "Predict. b_{t-1} is the filtered probability of state 1 after the last step. Before "
            "seeing the new observation, the chance of state 1 (pi_t) allows for a possible switch.",
        ),
        EquationStep(
            r"b_t = \frac{\pi_t\, L_1(y_t)}{\pi_t\, L_1(y_t) + (1 - \pi_t)\, L_0(y_t)}",
            "Update with Bayes' rule. L_1 and L_0 are the likelihoods: how probable the observation "
            "is under state 1 and under state 0. The result b_t is the filtered probability of "
            "state 1. Repeating predict and update over time is the forward algorithm.",
        ),
        EquationStep(
            r"\hat{s}_t = 1 \text{ if } b_t > 0.5, \text{ else } 0",
            "The most probable state is the one with filtered probability above one half. The "
            "caption counts how often this matches the true state.",
        ),
    ],
    assumptions=[
        "There are exactly two hidden states, and the chance of switching is the same in both directions and at every step.",
        "Observations are independent given the hidden state, with normal noise of the same size in both states.",
        "The observer knows the true chance of staying and the noise level; nothing is learned on this page.",
        "Filtering uses only past and present observations, not future ones; the first step starts from 50/50.",
    ],
    when_not_to_use=[
        "When you can wait until all the data are in; smoothing (the forward-backward algorithm) uses future observations too and is more accurate.",
        "When the switching rate itself changes over time; use a model that also tracks volatility.",
        "When the hidden quantity changes gradually rather than jumping between a few states; use a Kalman filter.",
    ],
    check_yourself=[
        {
            "q": "With Chance of staying in a state at 0.5, why does the filter do no better than judging each observation alone?",
            "a": "At 0.5 the next state is a coin flip whatever happened before, so the predicted "
                 "probability is always 0.5. The filter then relies only on the current observation, "
                 "exactly like judging it alone.",
        },
        {
            "q": "The filtered probability of state 1 is 0.9 and the chance of staying is 0.95. What is the predicted probability before the next observation?",
            "a": "0.95 x 0.9 + 0.05 x 0.1 = 0.86. Prediction pulls the belief slightly toward 50/50 "
                 "because a switch might have happened.",
        },
        {
            "q": "Right after the true state switches, why does the filtered probability lag behind?",
            "a": "The filter's prediction still favours the old state, because switches are rare. "
                 "It takes one or more observations pointing the other way to overturn it; the "
                 "noisier the observations, the longer this takes.",
        },
    ],
    expert=(
        "**Derivation.**  The forward variable alpha_t(s) = P(y_1..y_t, s_t = s) obeys "
        "alpha_t(s) = P(y_t | s) times the sum over s' of alpha_{t-1}(s') A(s', s), with A the "
        "transition matrix. Normalising alpha_t gives the filtered probability. With two states "
        "it is easiest in log-odds: the predicted log-odds plus the log-likelihood ratio, which "
        "for Gaussian observations at -1 and +1 is 2 y_t / sigma^2. Working in log-odds avoids "
        "numerical underflow.\n\n"
        "**Numerics on this page.**  200 steps per run with a fixed seed; the chart shows run 1, "
        "and the average share uses 400 runs (80,000 steps). The same random numbers are reused "
        "at every slider setting, so changing the noise changes only the noise size, and the "
        "average share correct falls steadily as noise rises.\n\n"
        "**Fitting and identifiability.**  When the parameters are unknown, the forward "
        "algorithm gives the likelihood of the whole sequence, which can be maximised directly or "
        "with the Baum-Welch (expectation-maximisation) algorithm. The state labels can be "
        "swapped without changing the likelihood (label switching), so fix an order, such as "
        "mu_0 < mu_1. With noisy observations and frequent switches, the switch rate and the "
        "noise trade off; check parameter recovery on simulated data.\n\n"
        "**Variants.**  Forward-backward smoothing; Viterbi decoding of the single most probable "
        "path; more states; asymmetric switching; models of human change detection with an "
        "unknown or changing hazard rate; and the Kalman filter for continuous hidden states."
    ),
    references=[
        {"authors": "Rabiner, L. R.", "year": 1989,
         "title": "A tutorial on hidden Markov models and selected applications in speech recognition",
         "journal": "Proceedings of the IEEE, 77, 257-286", "url": ""},
        {"authors": "Bishop, C. M.", "year": 2006,
         "title": "Pattern Recognition and Machine Learning",
         "journal": "New York: Springer", "url": ""},
    ],
    presets=[
        {"label": "Sticky states, clear signal", "params": {"p_stay": 0.95, "noise": 0.5}},
        {"label": "Sticky states, noisy signal", "params": {"p_stay": 0.95, "noise": 1.5}},
        {"label": "Fast switching", "params": {"p_stay": 0.6, "noise": 1.0}},
    ],
    prerequisites=["belief_updating"],
    guide={
        "what_for": (
            "You use this model when something hidden switches between a few situations and you "
            "only get noisy clues about it, for example which of two rules is in force in a "
            "reversal-learning task. The forward algorithm is the best way to track the hidden "
            "state as clues arrive, so it is a benchmark for how people should update beliefs."
        ),
        "read_chart": (
            "The x axis is the time step. One line is the true hidden state, which jumps between 0 "
            "and 1. The other is the filtered probability that the state is 1, worked out from the "
            "observations so far. When the filter is doing well, its line sits near the true "
            "state and crosses one half soon after each switch. The caption gives the share of "
            "steps where the filter's best guess is right."
        ),
        "try_this": [
            "Click Sticky states, clear signal, then Sticky states, noisy signal. The share correct "
            "over 400 runs falls from 99% to 87%, and the filtered line hovers further from 0 and 1 "
            "and lags after each switch.",
            "Click Sticky states, noisy signal and compare the two shares in the caption: the "
            "filter gets 87% right, while judging each observation alone gets 75%. Remembering "
            "that states are sticky is worth about 12 points.",
            "Click Fast switching. The state now switches on about 4 steps in 10, so the past "
            "helps little: the filter and judging each observation alone both get 84%. Drag "
            "Chance of staying in a state up to 0.95 and the filter climbs to 93% while judging "
            "alone stays at 84%.",
        ],
        "in_a_study": (
            "You need a task where a hidden state switches over time and participants see noisy "
            "evidence and report what they think the state is, for example probabilistic reversal "
            "learning. Run the forward algorithm on each participant's own observations to get "
            "the ideal belief on every trial, then compare it with their choices or confidence. "
            "Fitting a subjective switch rate per participant shows whether they over- or "
            "under-expect change."
        ),
        "common_mistake": (
            "Using the forward-backward (smoothed) probabilities as a model of what a participant "
            "believed at the time. Smoothing uses observations that come later, which the "
            "participant had not seen. A second mistake is giving the model the true switch rate "
            "when people may assume a different one; fit it instead."
        ),
    },
))
