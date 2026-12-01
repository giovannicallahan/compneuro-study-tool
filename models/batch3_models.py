"""
models/batch3_models.py - Batch 3 of new models.

1. lba         Linear Ballistic Accumulator (analytic densities, checked by simulation)
2. wm_mixture  Mixture model of visual working memory for continuous report
3. izhikevich  Izhikevich simple spiking neuron
4. lca         Leaky Competing Accumulator, simulated trial by trial

Each record carries its own how-to guide inline.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, i1e, ndtr

from models.registry import EquationStep, ModelRecord, ParamSpec, register


def _pct(x: float, nd: int = 1) -> str:
    return f"{100.0 * x:.{nd}f}%"


# ===========================================================================
# 1. Linear Ballistic Accumulator
# ===========================================================================

_LBA_S = 0.5           # SD of the drift rates across trials (fixed; sets the scale)
_LBA_DEADLINE = 5.0    # s; slower trials count as no response
_LBA_GRID = 8000       # time points for the analytic densities
_LBA_TRIALS = 20000    # seeded Monte Carlo check
_LBA_SEED = 2008
_SQ2PI = math.sqrt(2.0 * math.pi)


def _npdf(z):
    return np.exp(-0.5 * z * z) / _SQ2PI


def _lba_pdf(t, v: float, b: float, A: float, s: float = _LBA_S):
    """Finishing-time density of one accumulator (Brown & Heathcote, 2008)."""
    z1 = (b - A - t * v) / (t * s)
    z2 = (b - t * v) / (t * s)
    return (-v * ndtr(z1) + s * _npdf(z1) + v * ndtr(z2) - s * _npdf(z2)) / A


def _lba_cdf(t, v: float, b: float, A: float, s: float = _LBA_S):
    """Probability that one accumulator has finished by time t."""
    z1 = (b - A - t * v) / (t * s)
    z2 = (b - t * v) / (t * s)
    return (1.0 + (b - A - t * v) / A * ndtr(z1) - (b - t * v) / A * ndtr(z2)
            + t * s / A * _npdf(z1) - t * s / A * _npdf(z2))


def _lba_analytic(vc: float, ve: float, b: float, A: float, t0: float):
    """Defective densities of correct and error decision times, up to the deadline."""
    t = np.linspace(0.0, _LBA_DEADLINE - t0, _LBA_GRID + 1)
    t[0] = 1e-9
    gc = np.maximum(_lba_pdf(t, vc, b, A) * (1.0 - _lba_cdf(t, ve, b, A)), 0.0)
    ge = np.maximum(_lba_pdf(t, ve, b, A) * (1.0 - _lba_cdf(t, vc, b, A)), 0.0)
    pc = float(np.trapz(gc, t))
    pe = float(np.trapz(ge, t))
    mc = t0 + float(np.trapz(t * gc, t)) / pc if pc > 0 else float("nan")
    me = t0 + float(np.trapz(t * ge, t)) / pe if pe > 0 else float("nan")
    return t, gc, ge, pc, pe, mc, me


def _lba_mc(vc: float, ve: float, b: float, A: float, t0: float):
    """Seeded simulation: returns RT (s) and masks of correct and error responses."""
    rng = np.random.default_rng(_LBA_SEED)
    k = rng.uniform(0.0, A, (_LBA_TRIALS, 2))
    d = rng.normal(0.0, _LBA_S, (_LBA_TRIALS, 2)) + np.array([vc, ve])
    T = np.full((_LBA_TRIALS, 2), np.inf)
    pos = d > 0
    T[pos] = (b - k[pos]) / d[pos]
    win = np.argmin(T, axis=1)
    rt = T.min(axis=1) + t0
    ok = rt <= _LBA_DEADLINE
    return rt, ok & (win == 0), ok & (win == 1)


def _lba_sim(params):
    vc = float(params["v_c"])
    ve = float(params["v_e"])
    b = float(params["b"])
    A = float(params["A"])
    t0 = float(params["t0"])
    t, gc, ge, pc, pe, mc, me = _lba_analytic(vc, ve, b, A, t0)

    # Plot up to the time by which 99.5% of the responses have happened.
    tot = gc + ge
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (tot[1:] + tot[:-1]) * np.diff(t))))
    if cum[-1] > 0:
        i_hi = int(np.searchsorted(cum, 0.995 * cum[-1]))
    else:
        i_hi = len(t) - 1
    i_hi = min(len(t) - 1, max(i_hi, 50))
    idx = np.unique(np.linspace(0, i_hi, 400).astype(int))
    x_ms = 1000.0 * (t0 + t[idx])
    x = np.concatenate(([0.0, 1000.0 * t0], x_ms))
    # A density per second equals the share of all trials per 10 ms, in percent.
    y_cor = np.concatenate(([0.0, 0.0], gc[idx]))
    y_err = np.concatenate(([0.0, 0.0], ge[idx]))
    traces = [
        {"name": f"Correct responses (probability {pc:.3f} within 5 s)", "x": x, "y": y_cor},
        {"name": f"Error responses (probability {pe:.3f} within 5 s)", "x": x, "y": y_err},
    ]

    resp = pc + pe
    acc = pc / resp if resp > 0 else float("nan")
    caption = f"{_pct(acc)} of responses are correct. "
    if pc < 0.0005:
        caption += (
            f"Correct responses happen on fewer than 1 in 2000 trials, so their mean RT is not "
            f"reported. Mean RT for errors is {1000 * me:.0f} ms. "
        )
    elif pe < 0.0005:
        caption += (
            f"Mean RT for correct responses is {1000 * mc:.0f} ms. Errors happen on fewer than "
            f"1 in 2000 trials, so their mean RT is not reported. "
        )
    else:
        diff = 1000.0 * (me - mc)
        if diff > 5:
            rel = "errors are slower than correct responses"
        elif diff < -5:
            rel = "errors are faster than correct responses"
        else:
            rel = "errors and correct responses take about as long"
        caption += (
            f"Mean RT is {1000 * mc:.0f} ms for correct responses and {1000 * me:.0f} ms for "
            f"errors, so {rel}. "
        )
    miss = 1.0 - resp
    if miss >= 0.001:
        caption += (
            f"On {_pct(miss)} of trials no accumulator reaches threshold within "
            f"{_LBA_DEADLINE:.0f} s (for example both drift rates are drawn below zero); these "
            f"count as no response and are not in the curves. "
        )
    rt, cor, err = _lba_mc(vc, ve, b, A, t0)
    n_c, n_e = int(cor.sum()), int(err.sum())
    caption += f"A seeded simulation of {_LBA_TRIALS} trials gives "
    if n_c + n_e == 0:
        caption += "no responses at all."
    else:
        caption += f"{_pct(n_c / (n_c + n_e))} correct"
        if n_c > 0:
            caption += f", correct mean RT {1000 * rt[cor].mean():.0f} ms"
        if n_e > 0:
            caption += f", error mean RT {1000 * rt[err].mean():.0f} ms ({n_e} errors)"
        else:
            caption += ", and no errors"
        caption += "."
    return {"x": x, "y": y_cor, "traces": traces, "caption": caption}


register(ModelRecord(
    id="lba",
    name="Linear Ballistic Accumulator",
    family="Response time and effort",
    level="advanced",
    cogviz_id=None,
    one_line=(
        "Two evidence counters race in straight lines to a threshold; the first to arrive gives "
        "the answer. All the randomness comes from where each counter starts and how fast it "
        "rises on that trial."
    ),
    question_it_answers=(
        "Can a race between two noise-free counters, which differ only from trial to trial, "
        "explain how accurate people are and how long both their correct and wrong answers take?"
    ),
    everyday_example=(
        "Two runners race to a finish line. Before each race, each runner gets a random head "
        "start and a random running speed for that race, but once the race starts each runs at "
        "a steady pace. Usually the better runner wins. Sometimes the other one gets a big head "
        "start or a lucky fast day and wins instead: that is an error."
    ),
    params=[
        ParamSpec(
            "v_c", "v_c", "Correct drift rate", 1.0, 5.0, 2.5, 0.1, "per s",
            "The average speed of the counter for the correct answer, in threshold units per "
            "second. On each trial its actual speed is drawn from a normal distribution with this "
            "mean and SD 0.5.",
            "Accuracy rises, and correct and error responses both get faster, because the race "
            "ends sooner.",
            "Accuracy falls (below 50% once it drops under Error drift rate), and correct and "
            "error responses both get slower.",
        ),
        ParamSpec(
            "v_e", "v_e", "Error drift rate", 0.0, 4.0, 1.5, 0.1, "per s",
            "The average speed of the counter for the wrong answer. On each trial its actual speed "
            "is drawn from a normal distribution with this mean and SD 0.5.",
            "Accuracy falls, the error curve grows, and both correct and error responses get "
            "faster, because the competing counter ends some races early.",
            "Accuracy rises, the error curve shrinks, and both correct and error responses get "
            "slower.",
        ),
        ParamSpec(
            "b", "b", "Threshold", 1.0, 3.0, 1.5, 0.05, "",
            "How far the counters must travel to give a response. A high threshold means a "
            "cautious decision maker.",
            "Counters have further to travel, so mean RTs rise and the bulk of both curves moves "
            "right and usually spreads out; when many slow trials hit the 5 s limit, the observed "
            "spread of error RTs can narrow instead. When Correct drift rate is above Error drift "
            "rate, accuracy rises.",
            "Counters have less far to travel, so mean RTs fall and the bulk of both curves moves "
            "left; the curves usually get narrower, though when fewer slow trials hit the 5 s "
            "limit the observed spread can grow. When Correct drift rate is above Error drift "
            "rate, accuracy falls.",
        ),
        ParamSpec(
            "A", "A", "Start-point range", 0.1, 1.0, 0.5, 0.05, "",
            "Each counter starts at a random point between 0 and A, drawn fresh on every trial. "
            "A is never above the threshold here.",
            "Responses get faster, because counters start closer to the threshold on average. When "
            "Correct drift rate is above Error drift rate, accuracy falls.",
            "Responses get slower, because counters start further from the threshold on average. "
            "When Correct drift rate is above Error drift rate, accuracy rises.",
        ),
        ParamSpec(
            "t0", "t_0", "Non-decision time", 0.1, 0.6, 0.3, 0.01, "s",
            "Time spent on things other than deciding: seeing the stimulus and making the "
            "movement. It is added to every trial.",
            "Both curves slide right by the same amount. The 5 s limit applies to the total RT, "
            "so slightly more slow trials are cut off; this can trim the right tail and change "
            "accuracy a little (usually not visibly).",
            "Both curves slide left by the same amount. The 5 s limit applies to the total RT, "
            "so slightly fewer slow trials are cut off; this can lengthen the right tail and "
            "change accuracy a little (usually not visibly).",
        ),
    ],
    simulate=_lba_sim,
    x_label="Response time (ms)",
    y_label="Share of all trials per 10 ms (%)",
    equation_steps=[
        EquationStep(
            r"k_i \sim \mathcal{U}[0, A]",
            "There is one counter (accumulator) per answer, labelled i. On each trial, counter i "
            "starts at a point k_i drawn evenly (uniformly) between 0 and the start-point range A.",
        ),
        EquationStep(
            r"d_i \sim \mathcal{N}(v_i, s^2)",
            "On each trial, counter i also gets a speed d_i (its drift rate on that trial), drawn "
            "from a normal distribution with mean v_i and standard deviation s. Here v_c is the "
            "mean for the correct answer, v_e for the error, and s is fixed at 0.5.",
        ),
        EquationStep(
            r"T_i = \frac{b - k_i}{d_i}",
            "The counter rises in a straight line with no noise during the trial, so the time "
            "T_i it needs to reach the threshold b is the distance left divided by its speed. A "
            "counter with a negative speed never arrives.",
        ),
        EquationStep(
            r"\mathrm{RT} = t_0 + \min(T_c, T_e)",
            "The first counter to arrive decides the answer. The response time (RT) adds the "
            "non-decision time t_0. If neither arrives within 5 s, the trial counts as no "
            "response.",
        ),
        EquationStep(
            r"f_i(t) = \frac{1}{A}\left[-v_i \Phi\!\left(\tfrac{b-A-t v_i}{t s}\right) + s\, \phi\!\left(\tfrac{b-A-t v_i}{t s}\right) + v_i \Phi\!\left(\tfrac{b-t v_i}{t s}\right) - s\, \phi\!\left(\tfrac{b-t v_i}{t s}\right)\right]",
            "Brown and Heathcote (2008) worked out the exact density f_i(t) of one counter's "
            "finishing time t. Phi is the normal cumulative distribution and phi the normal "
            "density. Its cumulative form, F_i(t), gives the chance the counter has finished by t.",
        ),
        EquationStep(
            r"g_c(t) = f_c(t)\,\bigl[1 - F_e(t)\bigr], \qquad g_e(t) = f_e(t)\,\bigl[1 - F_c(t)\bigr]",
            "A correct response at time t needs the correct counter to finish at t and the error "
            "counter not to have finished yet. These are defective densities: the area under g_c "
            "is the probability of a correct response, not 1. The chart draws g_c and g_e.",
        ),
    ],
    assumptions=[
        "There is no noise within a trial: each counter rises in a straight line.",
        "Start points are uniform between 0 and A and independent for the two counters.",
        "Drift rates are normal across trials, independent for the two counters, with a fixed SD (0.5 here), which sets the scale of the other parameters.",
        "Non-decision time is the same on every trial, and trials slower than 5 s count as no response.",
    ],
    when_not_to_use=[
        "When you care about how evidence builds up within a trial (for example, changing evidence); the LBA has no within-trial dynamics.",
        "When responses can be withheld on purpose or are made under a deadline the model does not include; add a stop process or deadline explicitly.",
        "When one shared evidence signal for both answers is a better account; compare with the drift-diffusion model rather than assume either.",
    ],
    check_yourself=[
        {
            "q": "Set Correct drift rate equal to Error drift rate. What accuracy does the model give?",
            "a": "Exactly 50%. The two counters are then identical, so each is equally likely to "
                 "win. At 2.5 and 2.5 the caption shows 50.0%.",
        },
        {
            "q": "There is no noise during a trial. Where do errors come from?",
            "a": "From trial-to-trial variability. On some trials the error counter is given a "
                 "faster speed than the correct counter, or a start point much closer to the "
                 "threshold, so it arrives first.",
        },
        {
            "q": "With Fast errors (start range reaches threshold), why are errors faster than correct responses?",
            "a": "When A equals b, a counter can start almost at the threshold. The error counter "
                 "mostly wins on such trials, when its head start is large, and those races are "
                 "short. Errors average 490 ms against 526 ms for correct responses.",
        },
    ],
    expert=(
        "**Derivation.**  For one counter, T = (b - k)/d with k uniform on [0, A] and d normal "
        "(v, s^2). Conditioning on k and integrating over d gives the finishing-time distribution; "
        "integrating over k then gives the closed-form F_i(t) and f_i(t) (Brown & Heathcote, 2008). "
        "These are themselves defective, because d < 0 has probability Phi(-v/s) and such a "
        "counter never finishes. The race density for answer i is f_i(t) times the survivor "
        "functions of the other counters.\n\n"
        "**Numerics on this page.**  The curves are the analytic defective densities, integrated "
        "on an 8000-point grid up to a 5 s deadline for accuracy and mean RT. The caption also "
        "reports a seeded simulation of 20,000 trials of the same race. The simulation has its "
        "own sampling error, so it differs from the formula by small amounts; on a grid over "
        "the slider ranges the differences were consistent with sampling error, and mean RTs "
        "of a response type are only reliable when there are a few hundred such responses.\n\n"
        "**Fitting and parameter recovery.**  Fit by maximum likelihood with the defective "
        "densities, one per response (Donkin et al., 2009), or with hierarchical Bayesian "
        "methods. One parameter must be fixed to set the scale: here the drift SD s, elsewhere "
        "the sum of the two mean drifts. Many fits estimate B = b - A rather than b, so that the "
        "threshold can never fall below the start range. A and t_0 both shape the fastest "
        "responses, so they can trade off in a fit. Simulate data from known parameters and "
        "refit (parameter recovery) before interpreting differences.\n\n"
        "**Variants.**  One counter per option for more than two choices; different SDs for "
        "correct and error drifts; drift rates restricted to positive values; and variability in "
        "non-decision time. The earlier ballistic accumulator (Brown & Heathcote, 2005) also had "
        "leak and competition between counters; the LBA keeps only the linear race."
    ),
    references=[
        {"authors": "Brown, S. D., & Heathcote, A.", "year": 2008,
         "title": "The simplest complete model of choice response time: Linear ballistic accumulation",
         "journal": "Cognitive Psychology, 57, 153-178", "url": ""},
        {"authors": "Brown, S., & Heathcote, A.", "year": 2005,
         "title": "A ballistic model of choice response time",
         "journal": "Psychological Review", "url": ""},
        {"authors": "Donkin, C., Averell, L., Brown, S., & Heathcote, A.", "year": 2009,
         "title": "Getting more from accuracy and response time data: Methods for fitting the "
                  "linear ballistic accumulator",
         "journal": "Behavior Research Methods", "url": ""},
    ],
    presets=[
        {"label": "Fast errors (start range reaches threshold)",
         "params": {"v_c": 2.0, "v_e": 1.0, "b": 1.0, "A": 1.0, "t0": 0.3}},
        {"label": "Slow errors (high threshold, narrow start range)",
         "params": {"v_c": 2.0, "v_e": 1.0, "b": 2.5, "A": 0.2, "t0": 0.3}},
        {"label": "Easy decision",
         "params": {"v_c": 4.0, "v_e": 1.0, "b": 1.5, "A": 0.5, "t0": 0.3}},
    ],
    prerequisites=["later_model", "ddm_simulation"],
    guide={
        "what_for": (
            "You use this model to explain accuracy and the full spread of response times, for "
            "correct and error answers, with a race between simple counters. It has an exact "
            "formula for the response-time distributions, so it is quick to fit, and it extends "
            "easily to more than two choices."
        ),
        "read_chart": (
            "The x axis is response time in milliseconds. The two curves are the exact response "
            "time densities for correct and error responses. They are defective: each is scaled "
            "so that its area up to the 5 s limit equals the probability of that response (given "
            "in the legend). The plot stops where 99.5% of responses have happened, so the "
            "visible area is slightly smaller. Height is the share of all trials per 10 ms. "
            "Nothing happens before the non-decision time. The caption compares the formula "
            "with a seeded simulation."
        ),
        "try_this": [
            "Click Fast errors (start range reaches threshold), then Slow errors (high threshold, "
            "narrow start range). In the first, errors average 490 ms and correct responses 526 "
            "ms; in the second, errors average about 1830 ms and correct responses about 1536 ms.",
            "Click Easy decision. The error curve almost vanishes: errors happen on fewer than 1 "
            "in 2000 trials, and correct responses average about 618 ms.",
            "Click Reset, then drag Non-decision time from 0.3 to 0.5 s. Both curves slide 200 ms "
            "to the right (correct mean 802 ms becomes 1002 ms) and accuracy stays at 89.9%.",
        ],
        "in_a_study": (
            "You need a choice task with a few hundred trials per condition, recording the answer "
            "and RT on every trial, errors included. Fit drift rates per condition and the "
            "threshold per instruction (for example, speed versus accuracy emphasis), then check "
            "that the model reproduces the RT quantiles of correct and error responses. Compare "
            "the fit with a drift-diffusion model fitted to the same data."
        ),
        "common_mistake": (
            "Reading the drift rates on an absolute scale. They only mean something relative to "
            "the fixed drift SD, so papers that fix a different scaling report different numbers "
            "for the same data. A second mistake is comparing correct and error RT curves by "
            "height: the error curve is small because errors are rare, not because errors are "
            "fast or slow; compare their means or quantiles instead."
        ),
    },
))


# ===========================================================================
# 2. Mixture model of visual working memory
# ===========================================================================

_WM_X = np.linspace(-180.0, 180.0, 721)   # response error, degrees (step 0.5)


def _wm_kappa(sd_deg: float) -> float:
    """Concentration kappa whose circular SD, sqrt(-2 ln(I1/I0)), equals sd_deg."""
    s = math.radians(sd_deg)
    target = math.exp(-0.5 * s * s)
    return brentq(lambda k: i1e(k) / i0e(k) - target, 1e-8, 1e6, xtol=1e-12)


def _wm_vonmises_deg(x_deg, kappa: float):
    """Von Mises density centred on 0, per degree."""
    th = np.radians(x_deg)
    return np.exp(kappa * (np.cos(th) - 1.0)) / (2.0 * math.pi * i0e(kappa)) * (math.pi / 180.0)


def _wm_sim(params):
    g = float(params["g"])
    sd = float(params["sd"])
    kappa = _wm_kappa(sd)
    floor = g / 360.0
    dens = (1.0 - g) * _wm_vonmises_deg(_WM_X, kappa) + floor
    y = 100.0 * dens                       # percent of responses per degree
    y_floor = np.full_like(_WM_X, 100.0 * floor)
    traces = [
        {"name": "All responses (memory plus guesses)", "x": _WM_X, "y": y},
        {"name": f"Guessing floor (guess rate {g:.2f})", "x": _WM_X, "y": y_floor},
    ]
    if g >= 1.0:
        caption = (
            "With a guess rate of 1, the item is never in memory: every response is a guess, so "
            f"errors are spread evenly at {100 * floor:.3f}% per degree and the memory SD has no "
            "effect."
        )
    else:
        caption = (
            f"The item was in memory on {_pct(1.0 - g, 0)} of trials (guess rate {_pct(g, 0)}). "
            f"Responses from memory scatter around the target with a circular SD of {sd:.0f} "
            f"degrees (concentration kappa = {kappa:.2f}). Guesses add a flat floor of "
            f"{100 * floor:.3f}% per degree, and the curve peaks at {y.max():.2f}% per degree at "
            f"zero error."
        )
    return {"x": _WM_X, "y": y, "traces": traces, "caption": caption}


register(ModelRecord(
    id="wm_mixture",
    name="Mixture Model of Visual Working Memory",
    family="Learning and memory",
    level="intermediate",
    cogviz_id=None,
    one_line=(
        "When you report a remembered colour, each answer is either a noisy memory of the item "
        "or a pure guess; the spread of errors shows how often you guess and how precise your "
        "memory is."
    ),
    question_it_answers=(
        "When people make errors recalling a colour, is it because their memory is blurry, or "
        "because on some trials they have no memory of the item at all?"
    ),
    everyday_example=(
        "You glance at a parked car and later pick its colour on a colour wheel. If you "
        "remembered it, you land close, but not exactly on it. If you never stored it, you pick "
        "anywhere on the wheel. Over many trials, the close answers form a hump and the guesses "
        "form a flat floor."
    ),
    params=[
        ParamSpec(
            "g", "g", "Guess rate", 0.0, 1.0, 0.2, 0.01, "",
            "The probability that the item was not in memory on a trial, so the response is a "
            "random guess anywhere on the 360-degree wheel.",
            "The flat guessing floor rises and the central hump shrinks, because fewer responses "
            "come from memory.",
            "The flat guessing floor drops and the central hump grows, because more responses "
            "come from memory.",
        ),
        ParamSpec(
            "sd", "σ", "Memory SD", 5.0, 90.0, 20.0, 1.0, "deg",
            "How widely memory-based responses scatter around the true colour: the circular "
            "standard deviation of the von Mises distribution, in degrees. Small means precise.",
            "The central hump gets wider and lower; the guessing floor does not change. At a "
            "guess rate of 1 the curve is flat and this slider has no visible effect.",
            "The central hump gets narrower and taller; the guessing floor does not change. At a "
            "guess rate of 1 the curve is flat and this slider has no visible effect.",
        ),
    ],
    simulate=_wm_sim,
    x_label="Response error (degrees)",
    y_label="Share of responses per degree (%)",
    equation_steps=[
        EquationStep(
            r"\varepsilon = \hat{\theta} - \theta",
            "On each trial the person sees a colour at angle theta on a colour wheel and later "
            "reports theta-hat. The response error epsilon is the difference, wrapped to lie "
            "between -180 and 180 degrees.",
        ),
        EquationStep(
            r"p_{\text{guess}}(\varepsilon) = \frac{1}{2\pi}",
            "If the item is not in memory, the response is a guess: every error is equally "
            "likely, a flat (uniform) density of 1 over 2 pi radians, or 1/360 per degree.",
        ),
        EquationStep(
            r"p_{\text{mem}}(\varepsilon) = \frac{e^{\kappa \cos \varepsilon}}{2\pi I_0(\kappa)}",
            "If the item is in memory, errors follow a von Mises distribution, the circular "
            "version of the bell curve. Kappa is its concentration (large kappa means a narrow "
            "peak) and I_0 is a standard function (the modified Bessel function of order 0) that "
            "makes the area equal 1.",
        ),
        EquationStep(
            r"p(\varepsilon) = (1 - g)\, p_{\text{mem}}(\varepsilon) + g\, \frac{1}{2\pi}",
            "The full model mixes the two: with probability 1 - g the response comes from "
            "memory, with probability g (the guess rate) it is a guess.",
        ),
        EquationStep(
            r"\sigma = \sqrt{-2 \ln\!\left(\frac{I_1(\kappa)}{I_0(\kappa)}\right)}",
            "The Memory SD slider is the circular standard deviation sigma (converted to degrees). "
            "I_1 is the modified Bessel function of order 1. The page solves this equation for "
            "kappa. For a narrow peak, sigma is close to 1 over the square root of kappa.",
        ),
    ],
    assumptions=[
        "On each trial the item is either fully in memory or not at all; there is no partial storage.",
        "Memory errors are centred on the true colour (no bias) and follow a von Mises shape.",
        "Guesses are spread evenly around the whole wheel.",
        "The guess rate and precision are the same on every trial of a condition.",
        "Responses never come from the wrong item in the display (no swap errors).",
    ],
    when_not_to_use=[
        "When people sometimes report another item in the display by mistake; use the three-component model with swap errors (Bays et al., 2009).",
        "When precision itself may vary from trial to trial; a variable-precision model can produce the same error histogram without any guesses (van den Berg et al., 2012).",
        "When you have only a few dozen trials per condition; guess rate and SD cannot be separated reliably.",
    ],
    check_yourself=[
        {
            "q": "With a guess rate of 0.2, how high is the flat guessing floor?",
            "a": "0.2 / 360 = 0.00056 per degree, which the chart shows as 0.056% per degree.",
        },
        {
            "q": "What does the chart look like at a guess rate of 1?",
            "a": "A flat line at 1/360 = 0.278% per degree. Every response is a guess, so the "
                 "memory SD has no effect.",
        },
        {
            "q": "Memory SD is 20 degrees. What concentration kappa does the page use?",
            "a": "About 8.74. The circular SD of 20 degrees is 0.349 radians; solving "
                 "sigma = sqrt(-2 ln(I_1/I_0)) gives kappa = 8.74, close to 1 / 0.349^2 = 8.2.",
        },
    ],
    expert=(
        "**Derivation.**  The error density is a two-component mixture: (1 - g) VM(0, kappa) + "
        "g / 2 pi. The mean resultant length of the von Mises is R = I_1(kappa) / I_0(kappa); the "
        "circular SD is sqrt(-2 ln R). This page uses that definition for the Memory SD slider. "
        "Other papers convert kappa to an SD in other ways (for example 1 / sqrt(kappa)), so "
        "compare reported SDs with care.\n\n"
        "**Fitting.**  Fit g and kappa by maximum likelihood on the response errors of each "
        "participant and condition, with the expectation-maximisation algorithm or a direct "
        "numerical optimiser. Ready-made code exists in several toolboxes. Bayesian fitting with "
        "a hierarchical model helps when trials are few.\n\n"
        "**Identifiability and parameter recovery.**  When the memory SD is large, the von Mises "
        "hump is wide and looks like the flat floor, so g and the SD trade off. Recovery gets "
        "worse as the SD grows and as the number of trials falls. Always simulate data from known parameters and refit before interpreting a "
        "difference in g or SD.\n\n"
        "**Variants.**  Adding swap errors to non-target items (Bays et al., 2009); variable "
        "precision across trials (van den Berg et al., 2012); and slot-plus-averaging models. "
        "Zhang and Luck (2008) found that, as the number of items grew beyond about three, the "
        "guess rate rose while the SD stayed nearly constant, which they read as evidence for a "
        "small number of fixed-resolution memory slots."
    ),
    references=[
        {"authors": "Zhang, W., & Luck, S. J.", "year": 2008,
         "title": "Discrete fixed-resolution representations in visual working memory",
         "journal": "Nature, 453, 233-235", "url": ""},
        {"authors": "Bays, P. M., Catalao, R. F. G., & Husain, M.", "year": 2009,
         "title": "The precision of visual working memory is set by allocation of a shared resource",
         "journal": "Journal of Vision", "url": ""},
        {"authors": "van den Berg, R., Shin, H., Chou, W.-C., George, R., & Ma, W. J.", "year": 2012,
         "title": "Variability in encoding precision accounts for visual short-term memory limitations",
         "journal": "Proceedings of the National Academy of Sciences of the USA", "url": ""},
    ],
    presets=[
        {"label": "Mostly remembered", "params": {"g": 0.05, "sd": 18.0}},
        {"label": "Half guesses", "params": {"g": 0.5, "sd": 20.0}},
        {"label": "Remembered but imprecise", "params": {"g": 0.05, "sd": 45.0}},
    ],
    prerequisites=[],
    guide={
        "what_for": (
            "You use this model with continuous-report (colour wheel) memory tasks. It splits "
            "errors into two sources: how often the item was not stored at all (the guess rate) "
            "and how precise the stored memory was (the SD). A change in memory load or attention "
            "can then be traced to one, the other, or both."
        ),
        "read_chart": (
            "The x axis is the response error in degrees: 0 means a perfect answer, and plus or "
            "minus 180 means the opposite side of the wheel. The first curve is the predicted "
            "share of responses per degree. The flat second line is the guessing floor: the part "
            "that comes from guesses. The hump above the floor comes from memory. The caption "
            "gives the share of trials in memory and the SD."
        ),
        "try_this": [
            "Click Mostly remembered, then Half guesses. The peak drops from 2.15% to 1.15% per "
            "degree and the guessing floor rises from 0.014% to 0.139% per degree, yet the hump "
            "keeps almost the same width.",
            "Click Remembered but imprecise. The floor stays as low as in Mostly remembered, but "
            "the hump is wide and low (peak 0.93% per degree): errors are large because memory is "
            "blurry, not because of guessing.",
            "Drag Guess rate all the way to 1. The curve becomes a flat line at 0.278% per degree, "
            "and moving Memory SD no longer changes anything.",
        ],
        "in_a_study": (
            "Show a few coloured items, remove them, then cue one location and ask for its colour "
            "on a continuous wheel. Record the angle of the response on every trial. Use a few "
            "hundred trials per condition (for example per set size) and fit the guess rate and "
            "SD per participant. A typical test: does a higher load change the guess rate, the "
            "SD, or both?"
        ),
        "common_mistake": (
            "Treating the guess rate as a direct count of large errors. A wide memory hump also "
            "produces large errors, so the two must be fitted together, and they trade off when "
            "the SD is large. A second mistake is ignoring swap errors: reports of other items "
            "in the display look like guesses to this model and inflate the guess rate."
        ),
    },
))


# ===========================================================================
# 3. Izhikevich simple spiking neuron
# ===========================================================================

_IZ_T = 500.0       # ms
_IZ_ON = 50.0       # current switched on at this time, ms
_IZ_DT = 0.05       # Euler step, ms
_IZ_PLOT_EVERY = 5  # plot one point per 0.25 ms, keeping spike peaks


def _iz_run(I: float, a: float, b: float, c: float, d: float, dt: float = _IZ_DT):
    n = int(round(_IZ_T / dt))
    on = int(round(_IZ_ON / dt))
    v = -65.0
    u = b * v
    vs = np.empty(n + 1)
    vs[0] = v
    spikes = []
    for i in range(n):
        drive = I if i >= on else 0.0
        dv = 0.04 * v * v + 5.0 * v + 140.0 - u + drive
        u += dt * a * (b * v - u)
        v += dt * dv
        if v >= 30.0:
            vs[i + 1] = 30.0
            v = c
            u += d
            spikes.append((i + 1) * dt)
        else:
            vs[i + 1] = v
    return np.array(spikes), vs


_IZ_SPLIT = 3.0   # short and long gaps must differ by at least this factor


def _iz_groups(spikes):
    """Split the gaps between spikes into short and long ones, if there is a clear split.

    The gaps are sorted and the largest ratio between neighbouring sorted gaps is found.
    Only if that ratio is at least _IZ_SPLIT are the gaps below it called short; otherwise
    no gap is short (a smooth range of gaps, as in adaptation, is not a burst). Spikes
    joined by short gaps form a group.
    """
    isi = np.diff(spikes)
    srt = np.sort(isi)
    short = np.zeros(isi.size, dtype=bool)
    ratio = 1.0
    if isi.size >= 2:
        ratios = srt[1:] / srt[:-1]
        j = int(np.argmax(ratios))
        ratio = float(ratios[j])
        if ratio >= _IZ_SPLIT:
            short = isi <= srt[j]
    groups = [1]
    for sh in short:
        if sh:
            groups[-1] += 1
        else:
            groups.append(1)
    return isi, short, groups, ratio


def _iz_sim(params):
    I = float(params["I"])
    a = float(params["a"])
    b = float(params["b"])
    c = float(params["c"])
    d = float(params["d"])
    spikes, vs = _iz_run(I, a, b, c, d)
    n = (len(vs) - 1) // _IZ_PLOT_EVERY
    blocks = vs[1:1 + n * _IZ_PLOT_EVERY].reshape(n, _IZ_PLOT_EVERY)
    y = np.concatenate(([vs[0]], np.where(blocks.max(axis=1) >= 30.0, 30.0, blocks[:, 0])))
    x = np.arange(n + 1) * _IZ_DT * _IZ_PLOT_EVERY
    traces = [{"name": "Membrane potential v", "x": x, "y": y}]

    s = spikes[spikes > _IZ_ON]
    dur = (_IZ_T - _IZ_ON) / 1000.0
    k = len(s)
    caption = (
        f"There {'is' if k == 1 else 'are'} {k} spike{'' if k == 1 else 's'} in the "
        f"{_IZ_T - _IZ_ON:.0f} ms with the current on, a mean rate of {k / dur:.1f} spikes per "
        f"second. "
    )
    if k == 0:
        caption += "With these settings v never reaches the 30 mV peak."
    elif k < 3:
        caption += "That is too few spikes to tell single spikes from bursts."
    else:
        isi, short, groups, ratio = _iz_groups(s)
        multi = [gs for gs in groups if gs >= 2]
        if not multi:
            caption += (
                f"The gaps between spikes run from {isi.min():.1f} to {isi.max():.1f} ms "
                f"(first gap {isi[0]:.1f} ms, last {isi[-1]:.1f} ms) with no clear split into "
                f"short and long gaps, so no bursts are detected: spikes come singly."
            )
        else:
            split = (
                f"The gaps between spikes split clearly into short ones ({isi[short].min():.1f} "
                f"to {isi[short].max():.1f} ms) and long ones ({isi[~short].min():.1f} to "
                f"{isi[~short].max():.1f} ms); the shortest long gap is {ratio:.1f} times the "
                f"longest short one. "
            )
            if len(multi) >= 2:
                caption += split + (
                    f"Spikes joined by short gaps form {len(multi)} bursts of {min(multi)} to "
                    f"{max(multi)} spikes: the neuron fires in repeated bursts."
                )
            elif groups[0] >= 2:
                caption += split + (
                    f"Only the first {groups[0]} spikes are joined by short gaps: one burst at "
                    f"the start, then single spikes."
                )
            else:
                caption += split + (
                    f"One group of {multi[0]} spikes is joined by short gaps; the other spikes "
                    f"come singly."
                )
    return {"x": x, "y": y, "traces": traces, "caption": caption}


register(ModelRecord(
    id="izhikevich",
    name="Izhikevich Spiking Neuron",
    family="Dynamical systems",
    level="intermediate",
    cogviz_id=None,
    one_line=(
        "Two simple equations and a reset rule that, with four numbers changed, reproduce the "
        "main firing patterns of real cortical neurons: steady spiking, fast spiking and bursts."
    ),
    question_it_answers=(
        "How can one cheap model neuron fire single spikes, fast trains or bursts, depending "
        "only on a few settings?"
    ),
    everyday_example=(
        "Think of a kettle with a lid that pops when the pressure gets high. Each pop also "
        "props the lid a little tighter for a while, so the next pop takes longer. Change how "
        "fast the lid loosens and how much it tightens, and the kettle can pop steadily, rapidly, "
        "or in quick little clusters."
    ),
    params=[
        ParamSpec(
            "I", "I", "Injected current", 0.0, 20.0, 10.0, 0.5, "",
            "The steady current pushed into the neuron from 50 ms on, in the model's own units: "
            "it adds directly to the rate of change of v, so 1 unit pushes v up by 1 mV per ms.",
            "The number of spikes stays the same or rises; once the neuron fires, it fires "
            "faster.",
            "The number of spikes stays the same or falls; below a certain current (between 2 and "
            "4 with the default settings) there are no spikes.",
        ),
        ParamSpec(
            "a", "a", "Recovery speed (a)", 0.01, 0.2, 0.02, 0.01, "per ms",
            "How fast the recovery variable u relaxes back after each spike. Small a means slow "
            "recovery, so the effect of each spike lasts longer.",
            "u approaches b times v faster. Its effect on firing depends on the other settings: "
            "with the defaults the spike count rises, but at some settings (for example with c "
            "high and d at 0) a larger a can silence a neuron that fired fast.",
            "u approaches b times v more slowly. Its effect on firing depends on the other "
            "settings: with the defaults the spike count falls, but at some settings a smaller a "
            "can turn a silent neuron into a fast-firing one.",
        ),
        ParamSpec(
            "b", "b", "Recovery sensitivity (b)", 0.1, 0.25, 0.2, 0.01, "",
            "How strongly the recovery variable u follows the voltage v below threshold. It "
            "shapes how easily the neuron starts firing.",
            "The number of spikes stays the same or rises.",
            "The number of spikes stays the same or falls; with the other sliders at their "
            "defaults, the neuron fires only once at the bottom of the range.",
        ),
        ParamSpec(
            "c", "c", "Reset voltage (c)", -70.0, -45.0, -65.0, 1.0, "mV",
            "The voltage v jumps back to right after a spike.",
            "v restarts closer to the firing level after each spike, so spikes usually come "
            "sooner; near the top of the range, with d above 0, they often group into bursts.",
            "v restarts further below the firing level after each spike, so spikes usually come "
            "later, and repeated bursts tend to give way to single spikes.",
        ),
        ParamSpec(
            "d", "d", "Recovery jump (d)", 0.0, 10.0, 8.0, 0.5, "",
            "How much the recovery variable u jumps up at every spike. A large jump holds the "
            "neuron back for longer (adaptation).",
            "Each spike holds the neuron back more, so the spike count usually falls; at some "
            "settings it can rise slightly instead.",
            "Each spike holds the neuron back less, so the spike count usually rises; at some "
            "settings it can fall slightly instead.",
        ),
    ],
    simulate=_iz_sim,
    x_label="Time (ms)",
    y_label="Membrane potential v (mV)",
    equation_steps=[
        EquationStep(
            r"\frac{dv}{dt} = 0.04 v^2 + 5 v + 140 - u + I",
            "v is the membrane potential in millivolts and t is time in milliseconds. The "
            "squared term makes v run away upward once it passes a tipping point, which is the "
            "upstroke of a spike. u is the recovery variable, which pulls v down, and I is the "
            "injected current.",
        ),
        EquationStep(
            r"\frac{du}{dt} = a\,(b v - u)",
            "The recovery variable u slowly moves toward b times v. a sets how fast it moves "
            "(the recovery speed) and b how strongly it follows v.",
        ),
        EquationStep(
            r"\text{if } v \ge 30\ \text{mV}: \quad v \leftarrow c, \quad u \leftarrow u + d",
            "When v reaches the 30 mV peak, a spike is recorded, v is reset to c and u jumps up "
            "by d. The reset and the jump decide whether spikes come singly or in bursts.",
        ),
        EquationStep(
            r"v(0) = -65\ \text{mV}, \quad u(0) = b\, v(0)",
            "The run starts at -65 mV. The current I is off for the first 50 ms and on from 50 ms "
            "to 500 ms. The page integrates with Euler steps of 0.05 ms.",
        ),
    ],
    assumptions=[
        "The neuron is a single point; there are no dendrites or spatial structure.",
        "The spike shape is not modelled: v is cut at 30 mV and reset at once.",
        "The input is a constant current step with no noise.",
        "The numbers 0.04, 5 and 140 were fitted so that v is in mV and t in ms for a typical cortical neuron.",
    ],
    when_not_to_use=[
        "When you need to link firing to specific ion channels or drugs; use a conductance-based model such as Hodgkin-Huxley.",
        "When exact spike timing near threshold matters; the result depends on the step size and on the cut at 30 mV.",
        "When you need a model whose parameters you can measure directly in a recording; a, b, c and d are fitted, not measured.",
    ],
    check_yourself=[
        {
            "q": "Starting from Regular spiking, what happens when you lower Recovery jump (d) from 8 to 2?",
            "a": "The spike count rises from 11 to 26. Each spike now holds the neuron back "
                 "less, so it fires again sooner; the gaps still lengthen from 3.8 to about 19 ms "
                 "as u builds up (adaptation), with no clear burst.",
        },
        {
            "q": "Regular spiking gives 11 spikes in the 450 ms with current on. What is the rate?",
            "a": "11 / 0.45 s = 24.4 spikes per second.",
        },
        {
            "q": "Chattering differs from Regular spiking only in c and d. Why does it fire in bursts?",
            "a": "Its reset voltage is high (-50 mV) and its recovery jump small (2), so after a "
                 "spike v starts close to the firing level and u barely holds it back. Spikes "
                 "follow each other within 1.5 to 5 ms until u has built up, then there is a "
                 "pause of about 46 ms while u decays.",
        },
    ],
    expert=(
        "**Derivation.**  The model reduces a conductance-based neuron near its resting state to "
        "two variables: a fast voltage with a quadratic (saddle-node) nonlinearity, and a slow "
        "linear recovery variable. The quadratic term is the normal form of a neuron that starts "
        "firing through a saddle-node bifurcation; the after-spike reset replaces the downstroke. "
        "The coefficients 0.04, 5 and 140 put v in mV and t in ms (Izhikevich, 2003).\n\n"
        "**Numerics on this page.**  Euler integration with a 0.05 ms step over 500 ms. Spike "
        "counts and burst patterns for all three presets are the same with a 0.025 ms step, and "
        "gaps between spikes differ by under 0.2 ms. Much larger steps, as in some published "
        "code, can shift spike times. Bursts are detected, not assumed: the gaps between spikes are sorted, and "
        "a burst is reported only if they split into short and long gaps, with the shortest long "
        "gap at least 3 times the longest short one. A smooth lengthening of gaps (adaptation) "
        "is therefore not called a burst.\n\n"
        "**Fitting.**  The four parameters are usually chosen to match the firing pattern of a "
        "cell type, or fitted to recorded voltage traces or spike times by minimising a spike "
        "timing distance. Different combinations can give the same pattern, so a, b, c and d are "
        "not uniquely identifiable from spike times alone; constrain them with responses to "
        "several current steps.\n\n"
        "**Variants.**  Other published settings give low-threshold spiking, thalamo-cortical, "
        "resonator and other cell types (Izhikevich, 2003, 2004). Replacing the quadratic term "
        "with an exponential one gives the adaptive exponential integrate-and-fire model. The model "
        "is popular for large network simulations because each neuron is cheap to update."
    ),
    references=[
        {"authors": "Izhikevich, E. M.", "year": 2003,
         "title": "Simple model of spiking neurons",
         "journal": "IEEE Transactions on Neural Networks, 14, 1569-1572", "url": ""},
        {"authors": "Izhikevich, E. M.", "year": 2004,
         "title": "Which model to use for cortical spiking neurons?",
         "journal": "IEEE Transactions on Neural Networks, 15, 1063-1070", "url": ""},
        {"authors": "Izhikevich, E. M.", "year": 2007,
         "title": "Dynamical systems in neuroscience: The geometry of excitability and bursting",
         "journal": "MIT Press (book)", "url": ""},
    ],
    presets=[
        {"label": "Regular spiking", "params": {"I": 10.0, "a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0}},
        {"label": "Chattering (repeated bursts)", "params": {"I": 10.0, "a": 0.02, "b": 0.2, "c": -50.0, "d": 2.0}},
        {"label": "Fast spiking", "params": {"I": 10.0, "a": 0.1, "b": 0.2, "c": -65.0, "d": 2.0}},
    ],
    prerequisites=["lif_neuron"],
    guide={
        "what_for": (
            "You use this model when you need spiking neurons that behave like real cortical cell "
            "types but are cheap enough to simulate by the thousand. It shows how a few settings "
            "of reset and recovery turn the same equations into single spikes, fast trains or "
            "bursts."
        ),
        "read_chart": (
            "The x axis is time in milliseconds and the y axis is the membrane potential v in "
            "millivolts. The current is off for the first 50 ms and on from 50 ms. Each tall "
            "spike reaches the 30 mV peak and drops to the reset voltage c. The caption counts "
            "the spikes, gives the rate, and says whether they come singly or in bursts, "
            "detected from the gaps between spikes."
        ),
        "try_this": [
            "Click Regular spiking, then Chattering (repeated bursts), then Fast spiking. The "
            "count goes from 11 single spikes, to 42 spikes in 8 bursts, to 61 single spikes "
            "(about 136 per second).",
            "Click Regular spiking and drag Injected current down to 4, then to 2. At 4 there are "
            "only 4 spikes, about 140 ms apart; at 2 there are none.",
            "Click Regular spiking and drag Recovery jump (d) from 8 down to 2. The count rises "
            "from 11 to 26, and the gaps lengthen from 3.8 to about 19 ms: adaptation, not "
            "bursts.",
        ],
        "in_a_study": (
            "Record a neuron's response to a few current steps of different sizes and note the "
            "pattern: single spikes with slowing, bursts, or fast unslowing trains. Choose or fit "
            "a, b, c and d so the model matches the spike times at every step size, then use "
            "these neurons in a network model to ask how cell types shape network activity."
        ),
        "common_mistake": (
            "Treating the spike shape or the 30 mV peak as data. The peak is a cut-off, not a "
            "prediction, so only spike times are meaningful. A second mistake is copying a "
            "parameter set without its step size and current: the same a, b, c and d can give a "
            "different pattern at a different current or with large Euler steps."
        ),
    },
))


# ===========================================================================
# 4. Leaky Competing Accumulator
# ===========================================================================

_LCA_TRIALS = 4000
_LCA_DT = 0.01        # s
_LCA_TMAX = 5.0       # s; trials not decided by then count as no decision
_LCA_SIGMA = 0.3      # noise SD per square root of a second
_LCA_MEAN_IN = 1.0    # average input to the two units, per s
_LCA_SEED = 2001
_LCA_BINS = 40


def _lca_run(dI: float, k: float, beta: float, z: float):
    rng = np.random.default_rng(_LCA_SEED)
    n = int(round(_LCA_TMAX / _LCA_DT))
    inp = np.array([_LCA_MEAN_IN + dI / 2.0, _LCA_MEAN_IN - dI / 2.0])
    N = _LCA_TRIALS
    x = np.zeros((N, 2))
    rt = np.full(N, np.nan)
    choice = np.zeros(N, dtype=int)
    act = np.arange(N)
    sq = _LCA_SIGMA * math.sqrt(_LCA_DT)
    for i in range(n):
        # Same noise for trial j at step i whatever the settings (smooth slider changes).
        noise = rng.standard_normal((N, 2))
        if act.size == 0:
            break
        xa = x[act]
        xa = xa + (inp - k * xa - beta * xa[:, ::-1]) * _LCA_DT + sq * noise[act]
        np.maximum(xa, 0.0, out=xa)
        x[act] = xa
        hit = (xa >= z).any(axis=1)
        if hit.any():
            ids = act[hit]
            rt[ids] = (i + 1) * _LCA_DT
            choice[ids] = np.argmax(xa[hit], axis=1)
            act = act[~hit]
    return rt, choice


def _lca_sim(params):
    dI = float(params["dI"])
    k = float(params["k"])
    beta = float(params["beta"])
    z = float(params["z"])
    rt, choice = _lca_run(dI, k, beta, z)
    done = ~np.isnan(rt)
    n_done = int(done.sum())
    cor = done & (choice == 0)
    err = done & (choice == 1)
    rt_ms = 1000.0 * rt

    if n_done > 0:
        hi = float(np.quantile(rt_ms[done], 0.995))
    else:
        hi = 1000.0 * _LCA_TMAX
    hi = max(hi, 50.0)
    bw = hi / _LCA_BINS
    edges = bw * np.arange(_LCA_BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    scale = 100.0 / _LCA_TRIALS * (10.0 / bw)   # percent of all trials per 10 ms
    h_cor = np.histogram(rt_ms[cor], bins=edges)[0] * scale
    h_err = np.histogram(rt_ms[err], bins=edges)[0] * scale
    x = np.concatenate(([0.0], centres))
    y_cor = np.concatenate(([0.0], h_cor))
    y_err = np.concatenate(([0.0], h_err))
    lab_c = "Unit 1 wins (larger input: correct)" if dI > 0 else "Unit 1 wins"
    lab_e = "Unit 2 wins (smaller input: error)" if dI > 0 else "Unit 2 wins"
    traces = [
        {"name": lab_c, "x": x, "y": y_cor},
        {"name": lab_e, "x": x, "y": y_err},
    ]

    miss = 1.0 - n_done / _LCA_TRIALS
    caption = f"Of {_LCA_TRIALS} simulated trials, {_pct(1.0 - miss)} reach threshold within {_LCA_TMAX:.0f} s. "
    if n_done == 0:
        caption += (
            "No trial reaches threshold: leak and inhibition hold both units below it, so there "
            "is no accuracy or decision time to report."
        )
    else:
        acc = cor.sum() / n_done
        if dI > 0:
            caption += f"Of these, {_pct(acc)} choose the unit with the larger input (correct). "
        else:
            caption += (
                f"The inputs are equal, so neither choice is correct; unit 1 wins {_pct(acc)} of "
                f"these. "
            )
        name_c, name_e = ("correct choices", "errors") if dI > 0 else ("unit 1", "unit 2")
        parts = []
        if cor.any():
            parts.append(f"{rt_ms[cor].mean():.0f} ms for {name_c}")
        if err.any():
            parts.append(f"{rt_ms[err].mean():.0f} ms for {name_e}")
        caption += (
            f"Mean decision time is {rt_ms[done].mean():.0f} ms overall: {' and '.join(parts)}."
        )
        if not err.any():
            caption += f" There are no {name_e if dI > 0 else 'wins for unit 2'}."
        elif not cor.any():
            caption += f" There are no {name_c if dI > 0 else 'wins for unit 1'}."
        if n_done < 100:
            caption += (
                f" Only {n_done} trials finished, so these numbers are very uncertain."
            )
        if miss >= 0.001:
            caption += " Trials that run out of time are not in the curves or the averages."
    return {"x": x, "y": y_cor, "traces": traces, "caption": caption}


register(ModelRecord(
    id="lca",
    name="Leaky Competing Accumulator",
    family="Drift-diffusion model",
    level="advanced",
    cogviz_id=None,
    one_line=(
        "Two noisy units collect evidence for two answers; each slowly forgets (leak) and "
        "pushes the other down (inhibition), and the first to reach threshold wins."
    ),
    question_it_answers=(
        "If evidence for each answer is held in a separate unit of neurons that leaks and "
        "competes with the other, how do accuracy and decision time depend on the balance of "
        "leak and competition?"
    ),
    everyday_example=(
        "Two friends shout suggestions for a restaurant. Each one gets louder as more reasons "
        "come to mind, slowly loses steam if nothing new comes up, and talks over the other. "
        "Whoever gets loud enough first decides. A small early lead can grow when they talk over "
        "each other, or fade when they lose steam."
    ),
    params=[
        ParamSpec(
            "dI", "Δρ", "Input difference", 0.0, 1.0, 0.4, 0.05, "per s",
            "How much stronger the input to unit 1 (the correct answer) is than the input to "
            "unit 2. The two inputs are 1 + difference/2 and 1 - difference/2 per second.",
            "Accuracy rises. Mean decision time usually falls a little; when many trials run out "
            "of time it can rise instead. A single small step can be hidden by sampling noise.",
            "Accuracy falls toward 50%, reached at 0. Mean decision time usually rises a little. "
            "A single small step can be hidden by sampling noise.",
        ),
        ParamSpec(
            "k", "k", "Leak", 0.0, 3.0, 1.0, 0.1, "per s",
            "How fast each unit loses activation on its own. With leak, evidence from long ago "
            "counts for less than recent evidence.",
            "Activations build up more slowly, so decisions usually take longer and with high "
            "leak some trials never reach threshold. As long as most trials still finish, "
            "accuracy usually rises, because the slower race averages over more evidence. The "
            "mean covers only finished trials, so it can fall when slow trials stop finishing.",
            "Activations build up faster, so decisions usually come sooner and accuracy usually "
            "falls a little. The mean covers only finished trials, so it can rise when more slow "
            "trials now finish within 5 s.",
        ),
        ParamSpec(
            "beta", "β", "Inhibition", 0.0, 3.0, 1.0, 0.1, "per s",
            "How strongly each unit pushes the other one down, in proportion to its own "
            "activation.",
            "The units compete harder. While inhibition is not far above the leak, decisions "
            "usually get slower and more accurate. Well above the leak, an early lead from noise "
            "gets locked in, so more inhibition can lower accuracy and speed decisions up.",
            "The units compete less. While inhibition is not far above the leak, decisions "
            "usually get faster and less accurate. Well above the leak, lowering it can do the "
            "reverse, because early noise is locked in less.",
        ),
        ParamSpec(
            "z", "z", "Threshold", 0.2, 1.0, 0.5, 0.05, "",
            "The activation a unit must reach for its answer to be chosen. A high threshold "
            "means a cautious decision maker.",
            "The simulated activations do not depend on the threshold, so on each trial a higher "
            "threshold is reached no earlier, and more trials run out of time. Usually mean "
            "decision time and accuracy both rise. The reported numbers cover only finished "
            "trials, so the mean can fall when many trials stop finishing, and accuracy can dip "
            "slightly when the inputs are almost equal.",
            "The simulated activations do not depend on the threshold, so on each trial a lower "
            "threshold is reached no later, and fewer trials run out of time. Usually mean "
            "decision time and accuracy both fall. The reported numbers cover only finished "
            "trials, so the mean can rise when more slow trials now finish, and accuracy can "
            "rise slightly when the inputs are almost equal.",
        ),
    ],
    simulate=_lca_sim,
    x_label="Decision time (ms)",
    y_label="Share of all trials per 10 ms (%)",
    equation_steps=[
        EquationStep(
            r"dx_1 = \rho_1\, dt",
            "Unit 1 has an activation x_1, which starts at 0. In each small time step dt it "
            "grows by its input rho_1 times dt. Unit 2 does the same with its own input rho_2.",
        ),
        EquationStep(
            r"dx_1 = (\rho_1 - k\, x_1)\, dt",
            "Leak: the unit also loses a share k of its activation per second. Without other "
            "forces it would settle at rho_1 / k.",
        ),
        EquationStep(
            r"dx_1 = (\rho_1 - k\, x_1 - \beta\, x_2)\, dt + \sigma\, dW_1",
            "Inhibition: the other unit pushes x_1 down by beta times its own activation x_2. "
            "Noise is added as a tiny normal random step dW_1, scaled by sigma, fixed at 0.3 here.",
        ),
        EquationStep(
            r"x_i \leftarrow \max(0, x_i)",
            "Activations cannot go below zero, like firing rates. Unit 2 follows the same rule "
            "with the roles swapped.",
        ),
        EquationStep(
            r"x_i \ge z \Rightarrow \text{choose } i, \qquad \rho_{1,2} = 1 \pm \tfrac{\Delta\rho}{2}",
            "The first unit to reach the threshold z gives the answer, at that decision time. The "
            "inputs are 1 plus or minus half the input difference, so unit 1 is the correct "
            "answer. Trials not decided within 5 s count as no decision.",
        ),
        EquationStep(
            r"d(x_1 - x_2) = \bigl[\Delta\rho - (k - \beta)(x_1 - x_2)\bigr]\, dt + \text{noise}",
            "While both units are above 0, their difference changes like this. With leak equal "
            "to inhibition, the difference is a pure drift-diffusion process; with more leak "
            "it is pulled back to a fixed level, and with more inhibition it runs away from 0.",
        ),
    ],
    assumptions=[
        "Each answer has its own unit, and both start at 0 on every trial.",
        "Inputs are constant during a trial; the only randomness is the noise within the trial.",
        "Leak, inhibition and threshold are the same for both units and on every trial.",
        "Time is simulated in 10 ms steps; noise SD (0.3) and average input (1 per second) are fixed and set the scale.",
        "There is no non-decision time; the chart shows decision time only.",
    ],
    when_not_to_use=[
        "When you need fast exact fitting; the model has no closed-form RT distribution and must be simulated.",
        "When leak and inhibition must be estimated separately from ordinary two-choice data; they are hard to tell apart (see Go deeper).",
        "When evidence is not held over time at all (each sample decides on its own); a simpler signal detection model is enough.",
    ],
    check_yourself=[
        {
            "q": "Set Input difference to 0. What accuracy do you expect?",
            "a": "About 50%: neither unit gets more input, so each wins about half the time. The "
                 "page shows unit 1 winning 49.6% at the default leak, inhibition and threshold.",
        },
        {
            "q": "What happens to the difference x_1 - x_2 when leak equals inhibition?",
            "a": "While both units are above 0, the (k - beta) term vanishes, so the difference "
                 "drifts at the input difference plus noise: a drift-diffusion process. This is "
                 "why the LCA with balanced leak and inhibition behaves much like the DDM.",
        },
        {
            "q": "Why is Leak stronger than inhibition (k = 3, beta = 1) so slow?",
            "a": "Strong leak pulls each unit toward a level near or below the threshold, so it "
                 "takes lucky runs of noise to cross. Mean decision time is about 1.6 s and 2.7% "
                 "of trials run out of time, against 0.56 s at the default settings.",
        },
    ],
    expert=(
        "**Derivation.**  Usher and McClelland (2001) wrote dx_i = [rho_i - k x_i - beta sum_j "
        "x_j] dt / tau + xi_i sqrt(dt / tau), with activations kept non-negative. This page sets "
        "tau = 1 s. For two units in the linear range, the difference y = x_1 - x_2 is an "
        "Ornstein-Uhlenbeck process with drift rate Delta-rho and a decay rate of k - beta. With "
        "k = beta it is pure diffusion, and when both are large the sum x_1 + x_2 settles fast, "
        "so a threshold on one unit acts like a threshold on the difference: the model then "
        "approximates the DDM (Bogacz et al., 2006). With k > beta early evidence fades "
        "(recency); with beta > k early evidence is amplified (primacy).\n\n"
        "**Numerics on this page.**  4000 trials, Euler-Maruyama steps of 10 ms, noise SD 0.3, "
        "average input 1, a 5 s limit, and a fixed seed. Each trial gets the same noise "
        "whatever the slider settings, so changes in the chart come from the parameters, not "
        "from new random numbers. The sampling SD of accuracy is about sqrt(p(1 - p) / n), where n "
        "is the number of finished trials: under 0.8 percentage points when all 4000 finish, "
        "but much larger when few trials finish.\n\n"
        "**Fitting and parameter recovery.**  There is no closed-form likelihood, so the model "
        "is fitted by simulation: matching RT quantiles of correct and error responses, or "
        "with approximate likelihood methods. In two-choice tasks with constant evidence, the "
        "data constrain mainly k - beta, and leak and inhibition are hard to recover "
        "separately. Designs where evidence changes during the trial (for example a pulse early "
        "or late) separate them better. Check parameter recovery on simulated data first.\n\n"
        "**Variants.**  More than two units for multi-choice tasks; inhibition from all other "
        "units or from their sum; a nonlinear output function; and models where the input "
        "itself varies over time, used to test primacy and recency directly."
    ),
    references=[
        {"authors": "Usher, M., & McClelland, J. L.", "year": 2001,
         "title": "The time course of perceptual choice: The leaky, competing accumulator model",
         "journal": "Psychological Review, 108, 550-592", "url": ""},
        {"authors": "Bogacz, R., Brown, E., Moehlis, J., Holmes, P., & Cohen, J. D.", "year": 2006,
         "title": "The physics of optimal decision making: A formal analysis of models of "
                  "performance in two-alternative forced-choice tasks",
         "journal": "Psychological Review, 113, 700-765", "url": ""},
        {"authors": "Miletić, S., Turner, B. M., Forstmann, B. U., & van Maanen, L.", "year": 2017,
         "title": "Parameter recovery for the Leaky Competing Accumulator model",
         "journal": "Journal of Mathematical Psychology", "url": ""},
    ],
    presets=[
        {"label": "Balanced (leak = inhibition)", "params": {"dI": 0.4, "k": 2.0, "beta": 2.0, "z": 0.5}},
        {"label": "Leak stronger than inhibition", "params": {"dI": 0.4, "k": 3.0, "beta": 1.0, "z": 0.5}},
        {"label": "Inhibition stronger than leak", "params": {"dI": 0.4, "k": 1.0, "beta": 3.0, "z": 0.5}},
    ],
    prerequisites=["ddm_simulation"],
    guide={
        "what_for": (
            "You use this model when you want a decision process that looks like neural "
            "populations: separate units for each answer that leak and inhibit each other. It "
            "links the drift-diffusion model to neural activity and predicts how the order of "
            "evidence matters (early versus late), which the plain DDM does not."
        ),
        "read_chart": (
            "The chart shows response-time distributions, not activations: the x axis is "
            "decision time in milliseconds (no non-decision time is added). The two lines are "
            "histograms of 4000 simulated trials, one for trials won by unit 1 (correct) and one "
            "for unit 2 (errors). Height is the share of all trials per 10 ms, so the area under "
            "each line is that answer's share of trials, apart from the slowest 0.5% of finished "
            "trials, which lie beyond the right edge. The caption's numbers use every finished "
            "trial."
        ),
        "try_this": [
            "Click Balanced (leak = inhibition), then Leak stronger than inhibition, then "
            "Inhibition stronger than leak. Accuracy is about 88%, 89% and 83%, and mean decision "
            "time about 1.05 s, 1.60 s and 0.73 s. Inhibition-dominant decisions are fastest but "
            "lock in early noise.",
            "Click Reset and drag Input difference to 0. Unit 1 now wins about 50% of trials; at "
            "1.0 it wins about 97%.",
            "Click Reset and drag Threshold from 0.5 to 0.8. Accuracy rises from 78% to about 92% "
            "and mean decision time from about 0.56 s to about 1.47 s: the speed-accuracy "
            "trade-off.",
        ],
        "in_a_study": (
            "Use a two-choice task with many trials per condition and record choice and RT. To "
            "separate leak from inhibition, vary when the evidence arrives within a trial (for "
            "example a brief pulse early or late) and test whether early or late evidence has "
            "more effect on choices. Fit by simulation and compare with a DDM fitted to the same "
            "data."
        ),
        "common_mistake": (
            "Reading a fitted leak or inhibition value on its own. With constant evidence the "
            "data mostly fix their difference, so many pairs fit equally well. A second mistake is "
            "ignoring trials that never reach threshold: with strong leak or a high threshold, "
            "some trials run out of time, and the averages describe only the trials that finish."
        ),
    },
))
