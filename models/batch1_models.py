"""
models/batch1_models.py - Batch 1 of new models.

1. sdt_yes_no       Signal detection theory, yes/no task (ROC curve)
2. q_learning       Q-learning with softmax choice on a two-option task
3. fitzhugh_nagumo  FitzHugh-Nagumo neuron
4. later_model      Carpenter's LATER model of reaction time

Each record carries its own how-to guide inline.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr, ndtri

from models.registry import EquationStep, ModelRecord, ParamSpec, register


def _pct(x: float) -> str:
    return f"{100.0 * x:.0f}%"


# ===========================================================================
# 1. Signal detection theory, yes/no task
# ===========================================================================

def _sdt_rates(dprime: float, c: float) -> tuple[float, float]:
    """Hit rate and false-alarm rate for equal-variance Gaussian SDT."""
    hit = float(ndtr(dprime / 2.0 - c))
    fa = float(ndtr(-dprime / 2.0 - c))
    return hit, fa


def _sdt_sim(params):
    d = float(params["dprime"])
    c = float(params["c"])
    z = np.linspace(-6.0, 6.0, 241)
    fa_curve = np.concatenate(([0.0], ndtr(z), [1.0]))
    hit_curve = np.concatenate(([0.0], ndtr(z + d), [1.0]))
    hit, fa = _sdt_rates(d, c)
    pc = 0.5 * (hit + (1.0 - fa))
    best = float(ndtr(d / 2.0))

    # Operating point: a cross-hair from both axes plus a small diamond.
    r = 0.02
    nan = float("nan")
    px = [fa, fa, 0.0, nan, fa - r, fa, fa + r, fa, fa - r]
    py = [0.0, hit, hit, nan, hit, hit + r, hit, hit - r, hit]

    traces = [
        {"name": f"ROC curve (d-prime {d:.2f})", "x": fa_curve, "y": hit_curve},
        {"name": "Chance (d-prime 0)", "x": np.array([0.0, 1.0]), "y": np.array([0.0, 1.0])},
        {"name": "Current criterion", "x": np.array(px), "y": np.array(py)},
    ]
    if abs(c) < 1e-9:
        bias = "The criterion sits exactly halfway between the two bells, so there is no bias."
    elif c > 0:
        bias = "The criterion is above the midpoint, so the observer is cautious about saying yes."
    else:
        bias = "The criterion is below the midpoint, so the observer is quick to say yes."
    caption = (
        f"At this criterion the hit rate is {_pct(hit)} and the false-alarm rate is {_pct(fa)}. "
        f"With equal numbers of signal and noise trials the observer is correct on {_pct(pc)} of trials; "
        f"the best possible at this d-prime is {_pct(best)}, reached with the criterion at 0. {bias}"
    )
    return {"x": fa_curve, "y": hit_curve, "traces": traces, "caption": caption}


register(ModelRecord(
    id="sdt_yes_no",
    name="Signal Detection Theory (Yes/No Task)",
    family="Perception and psychophysics",
    level="intro",
    cogviz_id=None,
    one_line=(
        "Separates how well a person can tell signal from noise (sensitivity) "
        "from how willing they are to say yes (criterion)."
    ),
    question_it_answers=(
        "When someone says yes, I saw it, is that because they can really see it, "
        "or because they are simply quick to say yes?"
    ),
    everyday_example=(
        "A doctor looks at a scan and must say whether a tumour is there. A careful doctor "
        "misses some tumours but rarely raises a false alarm. An eager doctor finds more "
        "tumours but also calls many healthy scans ill. Both doctors can have the same skill "
        "at reading scans and differ only in how ready they are to say yes."
    ),
    params=[
        ParamSpec(
            "dprime", "d'", "Sensitivity (d-prime)", 0.0, 4.0, 1.5, 0.05, "",
            "How far apart the signal and noise bells are, measured in widths of a bell "
            "(standard deviations). Zero means the observer cannot tell them apart at all.",
            "The ROC curve bows further toward the top-left corner, the hit rate rises and the "
            "false-alarm rate falls at the same criterion, and proportion correct goes up.",
            "The ROC curve flattens toward the chance diagonal; at 0 it lies on the diagonal and "
            "the observer is right on only 50% of trials whatever the criterion.",
        ),
        ParamSpec(
            "c", "c", "Criterion (bias)", -2.0, 2.0, 0.0, 0.05, "",
            "Where the observer puts the cut-off for saying yes, measured from the point halfway "
            "between the two bells. Positive means cautious, negative means eager.",
            "The observer says yes less often: hit rate and false-alarm rate both fall, so the "
            "operating point slides down and left along the same ROC curve.",
            "The observer says yes more often: hit rate and false-alarm rate both rise, so the "
            "operating point slides up and right along the same ROC curve.",
        ),
    ],
    simulate=_sdt_sim,
    x_label="False-alarm rate (share of noise trials answered yes, 0 to 1)",
    y_label="Hit rate (share of signal trials answered yes, 0 to 1)",
    equation_steps=[
        EquationStep(
            r"x_{\text{noise}} \sim \mathcal{N}(0, 1), \quad x_{\text{signal}} \sim \mathcal{N}(d', 1)",
            "On each trial the observer gets one internal number x, the strength of evidence. "
            "On noise trials x comes from a bell-shaped (normal) distribution centred on 0 with "
            "width 1. On signal trials it comes from an identical bell moved right by d-prime.",
        ),
        EquationStep(
            r"\text{say yes if } x > \tfrac{d'}{2} + c",
            "The observer says yes whenever x is above a cut-off. The criterion c is how far "
            "that cut-off sits from the midpoint d'/2 between the two bells.",
        ),
        EquationStep(
            r"H = \Phi\!\left(\tfrac{d'}{2} - c\right), \quad F = \Phi\!\left(-\tfrac{d'}{2} - c\right)",
            "The hit rate H is the share of the signal bell above the cut-off, and the "
            "false-alarm rate F is the share of the noise bell above it. Phi is the standard "
            "normal cumulative distribution: the share of a bell lying below a point.",
        ),
        EquationStep(
            r"d' = z(H) - z(F), \quad c = -\tfrac{1}{2}\left[z(H) + z(F)\right]",
            "Run backwards to estimate both numbers from data. z is the inverse of Phi: it "
            "turns a proportion into a position in bell widths.",
        ),
        EquationStep(
            r"\text{ROC: } (F, H) = \big(\Phi(-k),\ \Phi(d' - k)\big) \text{ for every cut-off } k",
            "Sliding the cut-off k from very strict to very lax traces the receiver operating "
            "characteristic (ROC) curve. Every point on one curve has the same d-prime.",
        ),
        EquationStep(
            r"P(\text{correct}) = \tfrac{1}{2}\left[H + (1 - F)\right]",
            "With equal numbers of signal and noise trials, proportion correct is the average of "
            "the hit rate and the correct-rejection rate. It is highest when c = 0.",
        ),
    ],
    assumptions=[
        "Evidence on noise and signal trials follows normal distributions with equal widths.",
        "The observer compares a single evidence value with one fixed criterion on every trial.",
        "Sensitivity and criterion stay the same across the block of trials being analysed.",
    ],
    when_not_to_use=[
        "When the ROC curve measured with confidence ratings is not symmetric; the signal "
        "distribution is then often wider than the noise one, and an unequal-variance model is needed.",
        "For forced-choice tasks (pick which of two intervals had the signal); they need the "
        "forced-choice formula, not the yes/no one.",
        "When hit or false-alarm rates are exactly 0 or 1, since z is then infinite; apply a "
        "correction (such as adding 0.5 to each cell) first.",
    ],
    check_yourself=[
        {
            "q": "Two observers both have a hit rate of 80%. One has a false-alarm rate of 10%, "
                 "the other 40%. Who is more sensitive?",
            "a": "The first. d-prime = z(0.80) - z(0.10) = 0.84 + 1.28 = 2.12 for the first and "
                 "0.84 + 0.25 = 1.09 for the second. Same hits, fewer false alarms, so more sensitive.",
        },
        {
            "q": "If you move only the Criterion (bias) slider, which way does the current point move?",
            "a": "Along the same ROC curve. The criterion changes how often the observer says yes, "
                 "not how well signal and noise are separated, so d-prime and the curve stay fixed.",
        },
        {
            "q": "With d-prime = 0, what is proportion correct?",
            "a": "50% at any criterion. The hit rate equals the false-alarm rate, so the point "
                 "sits on the chance diagonal and (H + 1 - F)/2 = 1/2.",
        },
    ],
    expert=(
        "**Derivation.**  With noise evidence N(0, 1), signal evidence N(d', 1) and the yes "
        "region x > k, H = 1 - Phi(k - d') and F = 1 - Phi(k). Writing k = d'/2 + c gives the "
        "forms above. The z-transformed ROC, z(H) = d' + z(F), is a straight line of slope 1; "
        "this is the main test of the equal-variance assumption.\n\n"
        "**Fitting.**  For one condition, d' and c follow in closed form from one hit and one "
        "false-alarm rate (Stanislaw & Todorov, 1999). Rates of 0 or 1 need a correction, "
        "such as the log-linear rule (add 0.5 to every cell). With confidence ratings, fit the "
        "whole ROC by maximum likelihood; with many participants, a hierarchical probit model "
        "is better than averaging d' values.\n\n"
        "**Identifiability.**  One (H, F) pair identifies exactly d' and c in the equal-variance "
        "model, with no spare information to test the model. In the unequal-variance model, two "
        "distinct ROC points fix the slope and intercept of the z-ROC line; a third point is "
        "needed to test whether that line is straight. Extra points usually come from confidence ratings. Other bias "
        "measures exist (beta, the likelihood ratio at the criterion; c'), and they are not "
        "interchangeable when d' differs between conditions.\n\n"
        "**Variants.**  Unequal-variance SDT (z-ROC slope = noise SD / signal SD), "
        "high-threshold and dual-process models of recognition memory, and multidimensional "
        "general recognition theory."
    ),
    references=[
        {"authors": "Green, D. M., & Swets, J. A.", "year": 1966,
         "title": "Signal Detection Theory and Psychophysics",
         "journal": "New York: Wiley", "url": ""},
        {"authors": "Macmillan, N. A., & Creelman, C. D.", "year": 2005,
         "title": "Detection Theory: A User's Guide (2nd ed.)",
         "journal": "Mahwah, NJ: Lawrence Erlbaum Associates", "url": ""},
        {"authors": "Stanislaw, H., & Todorov, N.", "year": 1999,
         "title": "Calculation of signal detection theory measures",
         "journal": "Behavior Research Methods, Instruments, & Computers, 31, 137-149", "url": ""},
    ],
    presets=[
        {"label": "Unbiased observer", "params": {"dprime": 1.5, "c": 0.0}},
        {"label": "Cautious observer", "params": {"dprime": 1.5, "c": 1.0}},
        {"label": "Eager observer", "params": {"dprime": 1.5, "c": -1.0}},
    ],
    prerequisites=[],
    guide={
        "what_for": (
            "You use this model when people answer yes or no to whether a faint signal was there. "
            "It splits their answers into two separate numbers: sensitivity (d-prime, how well they "
            "can tell signal from noise) and criterion (how ready they are to say yes). Two groups "
            "with the same hit rate can differ in either one, and this model tells you which."
        ),
        "read_chart": (
            "The x axis is the false-alarm rate (yes answers on noise trials) and the y axis is the "
            "hit rate (yes answers on signal trials). The curved line is the ROC curve: every point "
            "an observer with this d-prime could reach by changing the criterion. The straight "
            "diagonal is chance. The cross-hair and small diamond mark where the current criterion puts the "
            "observer; follow its lines to the axes to read the two rates."
        ),
        "try_this": [
            "Click Unbiased observer, then Cautious observer, then Eager observer. The marked point "
            "slides along the same curve: hits go from 77% to 40% to 96%, while false alarms go "
            "from 23% to 4% to 60%. Only the willingness to say yes changed.",
            "Click Unbiased observer and drag Sensitivity (d-prime) from 1.5 up to 3. The curve "
            "bows toward the top-left corner and proportion correct rises from 77% to 93%.",
            "Drag Sensitivity (d-prime) down to 0. The curve lies on the chance diagonal and the "
            "caption shows 50% correct. Now move Criterion (bias): the point slides along the "
            "diagonal and accuracy stays at 50%.",
        ],
        "in_a_study": (
            "You need a yes/no detection or recognition task with both signal trials and noise "
            "trials (for example old and new words in a memory test). For each participant and "
            "condition, count hits, misses, false alarms and correct rejections. Convert the hit "
            "and false-alarm rates to d-prime and c, and report both. Collecting confidence ratings "
            "lets you plot the full ROC and test the equal-variance assumption."
        ),
        "common_mistake": (
            "Reporting only the hit rate, or only percent correct, and calling it sensitivity. "
            "An observer who simply says yes more often gets more hits without seeing any better. "
            "A second mistake is computing d-prime from a hit or false-alarm rate of exactly 0 or 1, "
            "which gives an infinite value; correct those rates first."
        ),
    },
))


# ===========================================================================
# 2. Q-learning with softmax choice (two-armed bandit)
# ===========================================================================

_QL_AGENTS = 2000
_QL_TRIALS = 200
_QL_SEED = 12345


def _ql_run(alpha: float, beta: float, p_better: float):
    """Average over many simulated agents. Option 0 is the better option."""
    rng = np.random.default_rng(_QL_SEED)
    q = np.zeros((_QL_AGENTS, 2))
    reward_p = np.array([p_better, 1.0 - p_better])
    idx = np.arange(_QL_AGENTS)
    q_best = np.empty(_QL_TRIALS)
    q_worse = np.empty(_QL_TRIALS)
    p_choose = np.empty(_QL_TRIALS)
    for t in range(_QL_TRIALS):
        diff = np.clip(beta * (q[:, 0] - q[:, 1]), -700.0, 700.0)
        p0 = 1.0 / (1.0 + np.exp(-diff))
        p_choose[t] = p0.mean()
        choice = (rng.random(_QL_AGENTS) >= p0).astype(int)
        reward = (rng.random(_QL_AGENTS) < reward_p[choice]).astype(float)
        q[idx, choice] += alpha * (reward - q[idx, choice])
        q_best[t] = q[:, 0].mean()
        q_worse[t] = q[:, 1].mean()
    return q_best, q_worse, p_choose


def _ql_sim(params):
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    p = float(params["p_better"])
    qb, qw, pc = _ql_run(alpha, beta, p)
    trials = np.arange(1, _QL_TRIALS + 1)
    traces = [
        {"name": "Q value, better option", "x": trials, "y": qb},
        {"name": "Q value, worse option", "x": trials, "y": qw},
        {"name": "Chance of choosing the better option", "x": trials, "y": pc},
    ]
    late = float(pc[-20:].mean())
    caption = (
        f"Averaged over {_QL_AGENTS} simulated agents, the chance of choosing the better option "
        f"is {_pct(pc[9])} on trial 10 and {_pct(late)} over the last 20 trials. "
        f"By trial {_QL_TRIALS} the average Q value is {qb[-1]:.2f} for the better option "
        f"(true reward rate {p:.2f}) and {qw[-1]:.2f} for the worse one (true rate {1 - p:.2f})."
    )
    return {"x": trials, "y": pc, "traces": traces, "caption": caption}


register(ModelRecord(
    id="q_learning",
    name="Q-Learning with Softmax Choice",
    family="Reinforcement learning",
    level="intermediate",
    cogviz_id=None,
    one_line=(
        "Learns how much reward each option gives from prediction errors, "
        "and chooses between options with a softmax rule."
    ),
    question_it_answers=(
        "How does someone learn, by trial and error, which of two options pays off more often, "
        "and how often do they pick it?"
    ),
    everyday_example=(
        "Two coffee machines at work. One gives a good cup most days, the other only some days. "
        "You do not know which is which, so you try both. Each good or bad cup nudges your "
        "opinion of that machine, and over a few weeks you mostly use the better one, "
        "while still trying the other now and then."
    ),
    params=[
        ParamSpec(
            "alpha", "α", "Learning rate", 0.01, 1.0, 0.3, 0.01, "",
            "The fraction of each prediction error (reward received minus reward expected) "
            "added to the Q value of the option just chosen.",
            "The latest outcome counts for more: Q values move faster but also bounce more "
            "from trial to trial. At the other default settings early learning speeds up until "
            "about 0.3, and beyond that the bouncing lowers choices of the better option (about "
            "95% late in the run at 0.3, about 80% at 1). At Inverse temperature 0 choices stay "
            "at 50% whatever the learning rate.",
            "Each outcome counts for less: Q values move more slowly and smoothly, so learning "
            "takes more trials. At 0.01, with the other sliders at their defaults, the choice "
            "curve is still climbing at trial 200.",
        ),
        ParamSpec(
            "beta", "β", "Inverse temperature", 0.0, 20.0, 5.0, 0.1, "",
            "How strictly choices follow the Q values. High means nearly always pick the option "
            "with the higher Q value; zero means choose at random.",
            "Choices follow the Q values more strictly and the worse option is tried less, so its "
            "Q value is updated less and ends lower. At most settings late choices of the better "
            "option rise, but with a slow learning rate and similar options agents can lock onto "
            "whichever option looked better early (learning rate 0.02, reward chance 0.55: 71% "
            "at 15 against 66% at 20).",
            "Choices become more random, so less of what was learned shows in behaviour. At 0 "
            "the agent picks each option half the time; both options are then tried equally, and "
            "both Q values get close to their true rates by trial 200 when the learning rate is "
            "about 0.05 or more (at 0.01 they are still well below).",
        ),
        ParamSpec(
            "p_better", "p", "Reward chance, better option", 0.55, 0.95, 0.8, 0.01, "",
            "The chance that the better option pays a reward of 1 on a trial. The worse option "
            "pays with chance 1 minus this, so the two always add to 1.",
            "The gap between the options widens: the better option's Q value rises, the worse "
            "one's falls, and the agent picks the better option more often (unless Inverse "
            "temperature is 0, when choices stay at 50%).",
            "The options become harder to tell apart: the Q values move closer together and the "
            "share of better choices falls toward 50%.",
        ),
    ],
    simulate=_ql_sim,
    x_label="Trial number",
    y_label="Q value (expected reward, 0 to 1) or choice probability",
    equation_steps=[
        EquationStep(
            r"\delta_t = r_t - Q_t(a_t)",
            "The prediction error delta is the reward r just received (1 or 0) minus the Q value, "
            "the reward the agent expected from the option a it chose.",
        ),
        EquationStep(
            r"Q_{t+1}(a_t) = Q_t(a_t) + \alpha\, \delta_t",
            "The chosen option's Q value moves a fraction alpha (the learning rate) of the way "
            "toward the reward. The unchosen option's Q value does not change. Both start at 0.",
        ),
        EquationStep(
            r"P_t(A) = \frac{e^{\beta Q_t(A)}}{e^{\beta Q_t(A)} + e^{\beta Q_t(B)}}",
            "The softmax rule turns the two Q values into choice chances. beta, the inverse "
            "temperature, sets how strongly the larger Q value wins.",
        ),
        EquationStep(
            r"P_t(A) = \frac{1}{1 + e^{-\beta\,[Q_t(A) - Q_t(B)]}}",
            "With two options the softmax is a logistic curve of the difference in Q values. "
            "Only the difference matters, scaled by beta.",
        ),
    ],
    assumptions=[
        "Rewards are 1 or 0, with fixed chances that do not change during the session.",
        "Only the chosen option is updated; nothing is learned about the option not taken.",
        "Learning rate and inverse temperature are constant across trials.",
        "Each trial's choice depends only on the current Q values, not on the previous choice.",
    ],
    when_not_to_use=[
        "When reward chances change over time and people adjust their learning speed; consider "
        "a model with a changing learning rate or a Bayesian learner.",
        "When people tend to repeat or switch their last choice regardless of reward; add a "
        "choice-perseveration term.",
        "When the task has states and delayed rewards; use the full Q-learning or temporal "
        "difference form with a discount factor.",
    ],
    check_yourself=[
        {
            "q": "Q(A) = 0.5, the agent chooses A and gets a reward of 1, and alpha = 0.3. "
                 "What is the new Q(A)?",
            "a": "The prediction error is 1 - 0.5 = 0.5. The new value is 0.5 + 0.3 x 0.5 = 0.65.",
        },
        {
            "q": "With the default settings, why does the worse option's Q value end well below "
                 "its true reward rate of 0.20?",
            "a": "Its Q value starts at 0 and only changes when it is chosen. Once the agent "
                 "prefers the better option it rarely tries the worse one, so that Q value is "
                 "updated rarely and stays low. With Inverse temperature at 0 and the default "
                 "learning rate, both options are tried equally and the worse Q value settles near 0.20.",
        },
        {
            "q": "With Inverse temperature at 0, what is the chance of choosing the better option?",
            "a": "50% on every trial. The softmax ignores the Q values when beta is 0, so learning "
                 "still happens but never shows in the choices.",
        },
    ],
    expert=(
        "**Derivation.**  The update is the Rescorla-Wagner delta rule applied to action values; "
        "it is a stochastic approximation to the expected reward of each action, and with a "
        "constant alpha it is an exponentially weighted average of past rewards from that action. "
        "The two-option softmax is the logistic choice rule of Luce.\n\n"
        "**Fitting.**  Fit alpha and beta to one person's choices by maximum likelihood: run the "
        "model on their actual choices and rewards and sum log P(choice) over trials. Use several "
        "starting points, bound alpha to [0, 1] and beta to a sensible range, or use a hierarchical "
        "Bayesian fit across people (Daw, 2011; Wilson & Collins, 2019).\n\n"
        "**Parameter recovery and identifiability.**  Alpha and beta trade off: a low learning "
        "rate with high beta and a high learning rate with low beta can produce similar choice "
        "rates, so their estimates are correlated, especially with few trials. Always simulate "
        "data from known parameters, refit, and check that you recover them before interpreting "
        "group differences.\n\n"
        "**Variants.**  Separate learning rates for positive and negative prediction errors; "
        "a perseveration or choice-kernel term; counterfactual updating of the unchosen option; "
        "forgetting toward a default value; and model-based versus model-free hybrids."
    ),
    references=[
        {"authors": "Watkins, C. J. C. H., & Dayan, P.", "year": 1992,
         "title": "Q-learning",
         "journal": "Machine Learning, 8, 279-292", "url": ""},
        {"authors": "Sutton, R. S., & Barto, A. G.", "year": 2018,
         "title": "Reinforcement Learning: An Introduction (2nd ed.)",
         "journal": "Cambridge, MA: MIT Press",
         "url": "http://incompleteideas.net/book/the-book-2nd.html"},
        {"authors": "Daw, N. D.", "year": 2011,
         "title": "Trial-by-trial data analysis using computational models",
         "journal": "In Decision Making, Affect, and Learning: Attention and Performance XXIII. "
                    "Oxford University Press", "url": ""},
        {"authors": "Wilson, R. C., & Collins, A. G. E.", "year": 2019,
         "title": "Ten simple rules for the computational modeling of behavioral data",
         "journal": "eLife, 8, e49547", "url": ""},
    ],
    presets=[
        {"label": "Typical learner", "params": {"alpha": 0.3, "beta": 5.0, "p_better": 0.8}},
        {"label": "Slow learner", "params": {"alpha": 0.02, "beta": 5.0, "p_better": 0.8}},
        {"label": "Random chooser", "params": {"alpha": 0.3, "beta": 0.0, "p_better": 0.8}},
    ],
    prerequisites=["rescorla_wagner_sim", "softmax_choice"],
    guide={
        "what_for": (
            "You use this model to describe how people learn which option pays off more often from "
            "wins and losses, one trial at a time. Fitted to someone's choices it gives two numbers: "
            "the learning rate (how far each outcome moves their expectation) and the inverse "
            "temperature (how consistently they pick the option they currently value most)."
        ),
        "read_chart": (
            "The x axis is the trial number. There are three lines, all averaged over 2000 simulated "
            "agents. Two are Q values, the expected reward of each option, between 0 and 1. The third "
            "is the chance of choosing the better option, which starts at 50% and rises as the agents "
            "learn. Compare how quickly it rises and where it levels off."
        ),
        "try_this": [
            "Click Typical learner, then Slow learner. The choice line now climbs gradually, to about "
            "84% by trial 50 instead of 95% by trial 20, and the better option's Q value is still "
            "rising at trial 200. It ends slightly higher (97% against 95%) because its Q values are steadier.",
            "Click Random chooser. The choice line stays flat at 50% even though the Q values still "
            "learn. The worse option's Q value now settles near its true rate of 0.20, because it is "
            "tried as often as the better one.",
            "Click Typical learner and drag Learning rate up to 1. The early rise stays fast, but the "
            "late share of better choices drops from about 95% to about 80%, because each Q value "
            "now just copies the last outcome.",
        ],
        "in_a_study": (
            "You need a choice task where people repeatedly pick between options with uncertain "
            "rewards, usually 100 to 300 trials. Record each trial's choice and reward. Fit the "
            "learning rate and inverse temperature per person by maximum likelihood, check with "
            "simulated data that the parameters can be recovered, and compare the fitted values "
            "across groups or conditions."
        ),
        "common_mistake": (
            "Reading a group difference in learning rate as a difference in learning when the "
            "fits are not reliable. Learning rate and inverse temperature trade off, so one can "
            "absorb a change in the other. Run a parameter recovery check before you interpret "
            "either number on its own."
        ),
    },
))


# ===========================================================================
# 3. FitzHugh-Nagumo neuron
# ===========================================================================

_FHN_T = 800.0     # length of run (model time units)
_FHN_DT = 0.05     # RK4 step; results match at half this step
_FHN_PLOT = 4000   # points sent to the chart


def _fhn_rest(a: float, b: float, current: float) -> tuple[float, float]:
    """The single fixed point (b < 1 makes it unique), found by bisection."""
    lo, hi = -5.0, 5.0

    def f(v):
        return v - v ** 3 / 3.0 - (v + a) / b + current

    flo = f(lo)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (flo <= 0.0) == (fm <= 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    v = 0.5 * (lo + hi)
    return v, (v + a) / b


def _fhn_integrate(current: float, a: float, b: float, tau: float,
                   T: float = _FHN_T, dt: float = _FHN_DT):
    """RK4 integration starting at rest for zero current; the current switches on at t = 0."""
    v, w = _fhn_rest(a, b, 0.0)
    n = int(round(T / dt))
    vs = np.empty(n + 1)
    ws = np.empty(n + 1)
    vs[0], ws[0] = v, w
    inv = 1.0 / tau
    h = 0.5 * dt
    for k in range(n):
        k1v = v - v * v * v / 3.0 - w + current
        k1w = (v + a - b * w) * inv
        v2, w2 = v + h * k1v, w + h * k1w
        k2v = v2 - v2 * v2 * v2 / 3.0 - w2 + current
        k2w = (v2 + a - b * w2) * inv
        v3, w3 = v + h * k2v, w + h * k2w
        k3v = v3 - v3 * v3 * v3 / 3.0 - w3 + current
        k3w = (v3 + a - b * w3) * inv
        v4, w4 = v + dt * k3v, w + dt * k3w
        k4v = v4 - v4 * v4 * v4 / 3.0 - w4 + current
        k4w = (v4 + a - b * w4) * inv
        v += dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        w += dt / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
        vs[k + 1] = v
        ws[k + 1] = w
    t = np.linspace(0.0, T, n + 1)
    return t, vs, ws


def _fhn_spike_times(t, v, up: float = 1.0, down: float = -0.5) -> list[float]:
    """A spike is v rising above `up`; the detector re-arms once v falls below `down`."""
    above = v > up
    below = v < down
    times = []
    armed = True
    # Only visit points where something can change, to keep this fast.
    events = np.flatnonzero(above | below)
    for i in events:
        if armed and above[i]:
            times.append(float(t[i]))
            armed = False
        elif not armed and below[i]:
            armed = True
    return times


def _fhn_classify(t, v):
    """Classify by what v does in the last quarter of the run.

    Returns (kind, spikes, lo, hi) where kind is one of
    'rest'       settled at a low fixed point, never spiked
    'onset'      spiked one or more times after switch-on, then settled low
    'block'      settled at a high fixed point (depolarisation block)
    'repeat'     sustained oscillation with full spikes in the late window
    'damped'     oscillation without full spikes that is still shrinking
    'small_osc'  sustained oscillation that never reaches a full spike late
    """
    spikes = _fhn_spike_times(t, v)
    late_mask = t > 0.75 * t[-1]
    lo = float(v[late_mask].min())
    hi = float(v[late_mask].max())
    if hi - lo < 0.01:
        v_end = float(v[-1])
        if v_end > 0.0:
            return "block", spikes, lo, hi
        return ("onset" if spikes else "rest"), spikes, lo, hi
    late_spikes = [s for s in spikes if s > 0.75 * t[-1]]
    if late_spikes:
        return "repeat", spikes, lo, hi
    mid_mask = (t > 0.5 * t[-1]) & ~late_mask
    mid_amp = float(v[mid_mask].max() - v[mid_mask].min())
    if hi - lo < 0.9 * mid_amp:
        return "damped", spikes, lo, hi
    return "small_osc", spikes, lo, hi


def _fhn_sim(params):
    current = float(params["I"])
    a = float(params["a"])
    b = float(params["b"])
    tau = float(params["tau"])
    t, v, w = _fhn_integrate(current, a, b, tau)
    kind, spikes, lo, hi = _fhn_classify(t, v)
    v_end = float(v[-1])

    if kind == "rest":
        caption = (
            f"At rest: v never spikes. When the current switches on, v shifts a little and "
            f"settles at {v_end:.2f}. This current is below threshold."
        )
    elif kind == "block":
        caption = (
            f"Stays high: v jumps up just after the current switches on and then settles at a "
            f"steady raised value of {v_end:.2f} instead of coming back down. The current is so "
            f"strong that the model is held in its excited state, which is called depolarisation block."
        )
    elif kind == "onset":
        n = len(spikes)
        caption = (
            f"Fires once: v makes a single spike at time {spikes[0]:.0f}, just after the current "
            f"switches on, then settles at a new resting value of {v_end:.2f} for the rest "
            f"of the {_FHN_T:.0f} time units."
        ) if n == 1 else (
            f"Fires {n} spikes and then stops: the last spike is at time {spikes[-1]:.0f}, and v "
            f"then settles at {v_end:.2f} for the rest of the {_FHN_T:.0f} time units."
        )
    elif kind == "repeat":
        late = [s for s in spikes if s > 0.5 * t[-1]]
        if len(late) >= 2:
            period = (late[-1] - late[0]) / (len(late) - 1)
            gap = f", one about every {period:.0f} time units,"
        else:
            gap = ""
        caption = (
            f"Spikes repeatedly: {len(spikes)} spikes in {_FHN_T:.0f} time units{gap} and it keeps "
            f"going to the end of the run."
        )
    elif kind == "damped":
        caption = (
            f"Settling slowly: by the end of the run v still swings between {lo:.2f} and "
            f"{hi:.2f}, but the swings keep shrinking, so it is heading to a steady value. "
            f"No full spike (above 1 and back below -0.5) occurs late in the run."
        )
    else:
        caption = (
            f"Keeps oscillating without full spikes: late in the run v swings between {lo:.2f} "
            f"and {hi:.2f} and never settles. These swings do not span a full spike (above 1 "
            f"and back below -0.5)."
        )

    step = max(1, len(t) // _FHN_PLOT)
    ts, vs, ws = t[::step], v[::step], w[::step]
    traces = [
        {"name": "v (voltage-like variable)", "x": ts, "y": vs},
        {"name": "w (recovery variable)", "x": ts, "y": ws},
    ]
    return {"x": ts, "y": vs, "traces": traces, "caption": caption}


register(ModelRecord(
    id="fitzhugh_nagumo",
    name="FitzHugh-Nagumo Neuron",
    family="Dynamical systems",
    level="intermediate",
    cogviz_id=None,
    one_line=(
        "A two-variable simplification of the Hodgkin-Huxley neuron that still rests, "
        "fires a single spike, or spikes repeatedly depending on the input current."
    ),
    question_it_answers=(
        "What is the simplest pair of equations that captures how a neuron's voltage can rest, "
        "fire once, or fire over and over, depending on how hard it is pushed?"
    ),
    everyday_example=(
        "Think of a toilet cistern. A small push on the handle does nothing. A firm push "
        "empties it in one big flush, and then it must refill before it can flush again. "
        "If you hold the handle down, it flushes, refills and flushes again in a steady rhythm. "
        "The fast flush is the voltage; the slow refill is the recovery."
    ),
    params=[
        ParamSpec(
            "I", "I", "Injected current", 0.0, 2.0, 0.5, 0.01, "model units",
            "A steady input pushed into the cell, switched on at time 0. It plays the role of "
            "current injected through an electrode.",
            "Stronger drive. At the default settings the model goes from rest to one spike "
            "(from about 0.15), to repeated spikes (from about 0.33), and above about 1.43 to one "
            "jump and a steady high voltage with no further spikes (depolarisation block).",
            "Weaker drive. At the default settings, coming down from depolarisation block "
            "(above about 1.43) brings back repeated spiking; below about 0.33 only one spike "
            "at onset is left, and below about 0.15 v does not spike at all.",
        ),
        ParamSpec(
            "a", "a", "Recovery offset", 0.7, 1.2, 0.7, 0.01, "",
            "A constant in the recovery equation that sets where the resting point lies. "
            "Larger values put rest further below threshold.",
            "Rest moves further from threshold, so more current is needed to spike and to reach "
            "depolarisation block; at the default current of 0.5, raising it to about 0.85 "
            "stops repeated spiking.",
            "Rest moves closer to threshold, so less current is needed to start spiking and "
            "depolarisation block starts at a lower current.",
        ),
        ParamSpec(
            "b", "b", "Recovery damping", 0.5, 0.95, 0.8, 0.01, "",
            "How strongly the recovery variable w is pulled back toward its own resting level.",
            "More current is needed to start spiking, and depolarisation block starts at a "
            "lower current. With the other sliders at their defaults, repeated spiking starts "
            "near a current of 0.33 at b = 0.8 and near 0.39 at b = 0.95, and block starts near "
            "1.43 at b = 0.8 and near 1.1 at b = 0.95.",
            "Less current is needed to spike: at 0.5 repeated spiking starts at about 0.11, "
            "and even the maximum current of 2 does not cause depolarisation block.",
        ),
        ParamSpec(
            "tau", "τ", "Time-scale separation", 2.0, 30.0, 12.5, 0.5, "",
            "How many times slower the recovery variable w changes than the voltage v. "
            "Large values make w slow, which gives sharp spikes and long gaps between them.",
            "Recovery is slower: spikes are spaced further apart and the range of currents "
            "that gives repeated spiking widens.",
            "Recovery is faster: the range of currents that gives repeated spiking narrows, "
            "and at about 2 the default current gives only one spike.",
        ),
    ],
    simulate=_fhn_sim,
    x_label="Time (model units)",
    y_label="v and w (model units, no physical scale)",
    equation_steps=[
        EquationStep(
            r"\frac{dv}{dt} = v - \frac{v^3}{3}",
            "Start with the voltage-like variable v alone. Its rate of change, dv/dt, is a cubic. "
            "On its own, v runs away from 0 and settles at a low value or a high value (minus or "
            "plus the square root of 3), so it can switch quickly between low and high. This "
            "fast switch becomes the upstroke of a spike, but a threshold, a return to rest and "
            "repeated firing only appear once the slow variable w is coupled in below.",
        ),
        EquationStep(
            r"\frac{dv}{dt} = v - \frac{v^3}{3} - w + I",
            "Add the recovery variable w, which pulls v back down, and the injected current I, "
            "which pushes v up.",
        ),
        EquationStep(
            r"\tau \frac{dw}{dt} = v + a - b\,w",
            "The recovery variable w follows v, but slowly: tau (the time-scale separation) "
            "makes it tau times slower. a shifts its target and b pulls w back toward rest.",
        ),
        EquationStep(
            r"v^\ast - \frac{(v^\ast)^3}{3} - \frac{v^\ast + a}{b} + I = 0",
            "The resting point (v*, w*) is where both rates are zero. For b below 1 there is "
            "only one. Whether the model rests or spikes depends on whether this point is stable "
            "and on how far the switch-on of I pushes the state.",
        ),
    ],
    assumptions=[
        "All the fast ionic currents are lumped into one variable v, and all slow recovery processes into one variable w.",
        "The units are arbitrary; v is shaped like a voltage but is not in millivolts.",
        "The cell is a single point with no shape; there is no axon or dendrite.",
        "In this page the cell starts at rest with no current, and the current is switched on at time 0 and then held constant.",
    ],
    when_not_to_use=[
        "When you need real voltages, ion channel kinetics or drug effects on specific channels; use Hodgkin-Huxley or a detailed conductance model.",
        "When you need bursting or adapting firing patterns; two variables cannot produce bursting, which needs a third, slower variable.",
        "When you need large network simulations of spike timing; a leaky integrate-and-fire or Izhikevich neuron is cheaper.",
    ],
    check_yourself=[
        {
            "q": "What does the recovery variable w do during a spike?",
            "a": "It slowly rises while v is high and eventually pulls v back down. Because w is "
                 "slow to fall again, the model cannot fire straight away: this is the refractory period.",
        },
        {
            "q": "Why does the model stop spiking at a very high current?",
            "a": "The resting point moves up to a high voltage where it becomes stable again. The "
                 "model jumps up once and stays there. This is called depolarisation block.",
        },
        {
            "q": "With the default settings, why does a current of 0.25 give one spike instead of none?",
            "a": "Switching the current on suddenly pushes the state past the threshold before the "
                 "slow w can catch up, so one spike fires. Afterwards the new resting point is "
                 "stable, so the model settles and does not fire again.",
        },
    ],
    expert=(
        "**Derivation.**  FitzHugh (1961) reduced the Bonhoeffer-van der Pol oscillator to a "
        "model of nerve excitation; Nagumo, Arimoto and Yoshizawa (1962) built it as a circuit. "
        "It mirrors the Hodgkin-Huxley reduction of fast (V, m) and slow (n, h) variables. The "
        "v-nullcline is the cubic w = v - v^3/3 + I and the w-nullcline is the line "
        "w = (v + a)/b. Repeated spiking appears when the fixed point sits on the middle, rising "
        "branch of the cubic and loses stability in a Hopf bifurcation; the Jacobian trace "
        "1 - v*^2 - b/tau then changes sign. A second Hopf bifurcation at high I gives "
        "depolarisation block.\n\n"
        "**Numerics on this page.**  Fourth-order Runge-Kutta with step 0.05 over 800 time "
        "units, starting from the zero-current rest point. Spikes are counted when v rises above "
        "1 and re-armed when v falls below -0.5. The label comes from the last quarter of the "
        "run: if v varies by less than 0.01 there, the model has settled (low: rest or spikes at "
        "onset only; high: depolarisation block); otherwise, it is repeated spiking if a full spike occurs in "
        "that window, slow settling if the swings are still shrinking, and an oscillation "
        "without full spikes if they are not. Over a grid of all four sliders these labels match a run at "
        "half the step and a run three times as long.\n\n"
        "**Fitting and identifiability.**  The model is qualitative, so it is rarely fitted to "
        "recordings. With rescaled time and voltage, many (a, b, tau) combinations give the same "
        "phase portrait shape, so parameters are not uniquely identifiable from a voltage trace "
        "alone.\n\n"
        "**Variants.**  The Morris-Lecar model (two variables with real conductances), the "
        "Hindmarsh-Rose model (adds a slow third variable for bursting), and FitzHugh-Nagumo "
        "with noise or coupled in chains to model travelling pulses."
    ),
    references=[
        {"authors": "FitzHugh, R.", "year": 1961,
         "title": "Impulses and physiological states in theoretical models of nerve membrane",
         "journal": "Biophysical Journal, 1, 445-466", "url": ""},
        {"authors": "Nagumo, J., Arimoto, S., & Yoshizawa, S.", "year": 1962,
         "title": "An active pulse transmission line simulating nerve axon",
         "journal": "Proceedings of the IRE, 50, 2061-2070", "url": ""},
        {"authors": "Izhikevich, E. M.", "year": 2007,
         "title": "Dynamical Systems in Neuroscience: The Geometry of Excitability and Bursting",
         "journal": "Cambridge, MA: MIT Press", "url": ""},
    ],
    presets=[
        {"label": "At rest", "params": {"I": 0.1, "a": 0.7, "b": 0.8, "tau": 12.5}},
        {"label": "Fires once", "params": {"I": 0.25, "a": 0.7, "b": 0.8, "tau": 12.5}},
        {"label": "Spikes repeatedly", "params": {"I": 0.5, "a": 0.7, "b": 0.8, "tau": 12.5}},
    ],
    prerequisites=["hodgkin_huxley"],
    guide={
        "what_for": (
            "You use this model to understand why a neuron rests, fires one spike, or fires over "
            "and over, without the detail of real ion channels. Two variables are enough: a fast "
            "voltage-like one and a slow recovery one. It is a teaching and theory tool for "
            "thresholds, refractory periods and rhythmic firing."
        ),
        "read_chart": (
            "The x axis is time in model units. The current switches on at time 0. One line is v, "
            "the voltage-like variable: each tall, sharp peak is a spike. The other line is w, the "
            "slow recovery variable, which rises after each spike and must fall again before the "
            "next. Read the caption to see whether the run rests, fires once, or spikes repeatedly."
        ),
        "try_this": [
            "Click At rest, then Fires once, then Spikes repeatedly. The current goes from 0.1 to "
            "0.25 to 0.5. You see no spike, then one spike at the start, then a steady train of "
            "spikes about 40 time units apart.",
            "Click Spikes repeatedly and drag Injected current up to 1.5. Now v jumps up once and "
            "stays high. The current is so strong that the cell cannot reset, which is called "
            "depolarisation block.",
            "Click Spikes repeatedly and drag Time-scale separation from 12.5 up to 30. The gaps "
            "between spikes grow to about 80 time units, because the recovery variable is now "
            "slower. Drag it down to 2 and only one spike is left.",
        ],
        "in_a_study": (
            "This model is rarely fitted to data. You use it to explain or predict qualitative "
            "behaviour: for example, whether a neuron should show a sharp current threshold for "
            "repeated firing, or whether firing rate can start near zero. Compare it with "
            "current-step recordings, where you inject steps of increasing size and note when the "
            "cell goes from silent to one spike to repeated spikes."
        ),
        "common_mistake": (
            "Reading v as a voltage in millivolts or time in milliseconds. Both are in arbitrary "
            "model units, so only the pattern (rest, one spike, repeated spikes) and the ratios "
            "carry meaning. Another mistake is to judge repeated firing from a short run, which "
            "can confuse a few damped spikes with a lasting rhythm."
        ),
    },
))


# ===========================================================================
# 4. LATER model of reaction time
# ===========================================================================

_Z99 = float(ndtri(0.99))   # 2.326...
_Z90 = float(ndtri(0.90))   # 1.2816...


def _later_sim(params):
    mu = float(params["mu"])
    sigma = float(params["sigma"])
    theta = float(params["theta"])
    median_s = theta / mu
    # Range: up to the time that 99% of trials beat, capped at 6 times the median.
    r_slow = mu - _Z99 * sigma
    t_max = 6.0 * median_s
    if r_slow > 0:
        t_max = min(t_max, 1.15 * theta / r_slow)
    t_max = max(t_max, 2.0 * median_s)
    t = np.linspace(t_max / 600.0, t_max, 600)  # seconds
    z = (theta / t - mu) / sigma
    dens = theta / (t * t * sigma) * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    x_ms = 1000.0 * t
    y = dens / 10.0   # per second -> percent of trials per millisecond

    p_never = float(ndtr(-mu / sigma))
    caption = (
        f"The median reaction time is {1000 * median_s:.0f} ms (threshold distance divided by "
        f"mean rate): half of all trials respond sooner than this, counting any trial that never "
        f"responds as slower than every response."
    )
    r10 = mu - _Z90 * sigma
    if r10 > 0:
        caption += (
            f" The slow tail is longer than the fast one: 90% of trials respond within "
            f"{1000 * theta / r10:.0f} ms."
        )
    if p_never >= 0.001:
        caption += (
            f" On {100 * p_never:.1f}% of trials the rate drawn is below zero, so the signal never "
            f"reaches threshold; those trials are not in the curve, so its area is "
            f"{100 * (1 - p_never):.1f}% rather than 100%."
        )
    return {"x": x_ms, "y": y, "caption": caption}


register(ModelRecord(
    id="later_model",
    name="LATER Model of Reaction Time",
    family="Response time and effort",
    level="intermediate",
    cogviz_id=None,
    one_line=(
        "A decision signal rises in a straight line to a threshold, at a rate that varies "
        "randomly from trial to trial; this explains the skewed shape of reaction times."
    ),
    question_it_answers=(
        "Why are reaction times so variable from trial to trial, and why are there more "
        "very slow responses than very fast ones?"
    ),
    everyday_example=(
        "Waiting at traffic lights, you press the pedal when green appears, but some days you "
        "go quickly and some days slowly. Picture a bucket filling at a different speed each "
        "time, and you move when it is full. A slightly slow filling makes a much longer wait, "
        "so slow starts stretch out far more than fast ones shrink."
    ),
    params=[
        ParamSpec(
            "mu", "μ", "Mean rate of rise", 1.0, 10.0, 5.0, 0.1, "per s",
            "The average speed at which the decision signal climbs toward threshold, in "
            "threshold-distance units per second.",
            "The whole distribution shifts left and narrows: the median falls (200 ms at 5, "
            "100 ms at 10 with the default threshold).",
            "The distribution shifts right and spreads out: the median grows (1000 ms at 1 with "
            "the default threshold) and the slow tail lengthens.",
        ),
        ParamSpec(
            "sigma", "σ", "Rate spread (SD)", 0.1, 3.0, 1.0, 0.1, "per s",
            "How much the rate varies from trial to trial: the standard deviation of the "
            "normal distribution the rate is drawn from.",
            "Rates spread out in both directions, so there are more very fast responses, more "
            "very slow ones and, at large values, more trials whose rate is below zero and never "
            "respond. The median over all trials stays the same.",
            "Rates cluster around the mean, so the curve narrows around the median, which does "
            "not move, and fewer trials fail to respond.",
        ),
        ParamSpec(
            "theta", "θ", "Threshold distance", 0.5, 2.0, 1.0, 0.05, "",
            "How far the decision signal must climb, from its starting level to the threshold. "
            "A larger distance means more caution.",
            "Every reaction time is stretched by the same factor, so the median and the spread "
            "grow together (median 400 ms at 2 with the default rate).",
            "Every reaction time shrinks by the same factor, so the curve moves left and becomes "
            "narrower (median 100 ms at 0.5 with the default rate).",
        ),
    ],
    simulate=_later_sim,
    x_label="Reaction time (ms)",
    y_label="Share of trials per millisecond (%)",
    equation_steps=[
        EquationStep(
            r"S(t) = r\,t",
            "When the stimulus appears, a decision signal S starts at zero and rises in a "
            "straight line at rate r.",
        ),
        EquationStep(
            r"T = \frac{\theta}{r} \quad (r > 0)",
            "The response happens when S reaches the threshold distance theta. So the reaction "
            "time T is distance divided by rate. If the rate is zero or below, S never reaches "
            "threshold and there is no response.",
        ),
        EquationStep(
            r"r \sim \mathcal{N}(\mu, \sigma^2)",
            "On each trial the rate r is drawn from a normal (bell-shaped) distribution with "
            "mean mu and standard deviation sigma. This is the only source of randomness.",
        ),
        EquationStep(
            r"f(T) = \frac{\theta}{T^2\,\sigma\sqrt{2\pi}} \exp\!\left[-\frac{(\theta/T - \mu)^2}{2\sigma^2}\right]",
            "Turning the positive rates into times gives this density for T > 0, which is what "
            "the chart shows. Its total area is Phi(mu/sigma), the share of trials with a "
            "positive rate, not 1. Because T is theta divided by r, slow rates give very long "
            "times and the curve has a long right tail.",
        ),
        EquationStep(
            r"\operatorname{median}(T) = \frac{\theta}{\mu}, \qquad \frac{1}{T} \sim \mathcal{N}\!\left(\frac{\mu}{\theta}, \frac{\sigma^2}{\theta^2}\right)",
            "Half of all rates are above mu, so half of all trials respond before theta over mu; "
            "this is the median over all trials, counting non-responses as slowest. The "
            "reciprocal of reaction time (the promptness, which is 0 or below for a "
            "non-response) is normal, which gives a straight line on a reciprobit plot.",
        ),
    ],
    assumptions=[
        "The decision signal rises in a straight line, with no noise within a trial.",
        "The rate varies between trials according to a normal distribution; the start level and threshold stay fixed.",
        "Reaction time here is the decision time only; a fixed delay for sensing and moving is left out.",
        "A trial whose rate is below zero never reaches threshold and gives no response.",
    ],
    when_not_to_use=[
        "When you need to explain both accuracy and reaction time in two-choice tasks; use the drift-diffusion model or a race model.",
        "When there is a separate cluster of very fast responses (express saccades or anticipations); the basic model needs an extra early component for those.",
        "When the reciprobit plot of your data is clearly curved rather than straight.",
    ],
    check_yourself=[
        {
            "q": "The mean rate is 5 per second and the threshold distance is 1. What is the median reaction time?",
            "a": "Threshold distance divided by mean rate: 1 / 5 = 0.2 s, which is 200 ms.",
        },
        {
            "q": "If you raise only the Rate spread (SD), what happens to the median?",
            "a": "Nothing. The median over all trials is theta divided by mu and does not depend "
                 "on sigma. The curve gets wider, with more very fast and very slow responses, but "
                 "half of all trials still respond within the same time.",
        },
        {
            "q": "Why is the distribution skewed to the right when the rate is a symmetric bell?",
            "a": "Reaction time is theta divided by the rate. A rate a little below average makes "
                 "the time much longer, while a rate the same amount above average makes it only "
                 "a little shorter, so long times spread out into a tail.",
        },
    ],
    expert=(
        "**Derivation.**  If r ~ N(mu, sigma^2) and T = theta / r for r > 0, then promptness "
        "1/T = r/theta ~ N(mu/theta, sigma^2/theta^2), where values of 0 or below mean no "
        "response (T infinite). Changing variables gives the density shown for T > 0; it "
        "integrates to Phi(mu/sigma), and the median over all trials is theta/mu. Because promptness 1/T is "
        "normal, plotting cumulative probability on a probit scale against -1/T (the reciprobit "
        "plot) gives a straight line. Its slope is theta/sigma and its intercept at "
        "infinite time is mu/sigma. With sigma held fixed, a change in mu shifts the line "
        "sideways and a change in theta swivels it about the point of infinite time "
        "(Carpenter & Williams, 1995).\n\n"
        "**Fitting.**  Fit by maximum likelihood on 1/T: the promptness mean estimates mu/theta "
        "and its standard deviation estimates sigma/theta. Include a fixed non-decision delay "
        "if needed, and treat trials with no response as censored.\n\n"
        "**Identifiability.**  Only the ratios mu/theta and sigma/theta are identifiable from "
        "reaction times alone: doubling all three parameters gives the same distribution. "
        "Researchers usually fix theta (or sigma) and estimate the rest. Telling a rate change "
        "from a threshold change therefore needs a constraint across conditions, such as a "
        "shared sigma: then a pure mu change shifts the reciprobit line and a pure theta change "
        "swivels it.\n\n"
        "**Variants.**  An extra early component with a large rate spread for express "
        "responses; races between several LATER units for choice tasks; and links to "
        "Bayesian decision making, where the start level reflects prior probability."
    ),
    references=[
        {"authors": "Carpenter, R. H. S., & Williams, M. L. L.", "year": 1995,
         "title": "Neural computation of log likelihood in control of saccadic eye movements",
         "journal": "Nature, 377, 59-62", "url": ""},
        {"authors": "Noorani, I., & Carpenter, R. H. S.", "year": 2016,
         "title": "The LATER model of reaction time and decision",
         "journal": "Neuroscience & Biobehavioral Reviews, 64, 229-251", "url": ""},
    ],
    presets=[
        {"label": "Typical saccade", "params": {"mu": 5.0, "sigma": 1.0, "theta": 1.0}},
        {"label": "Cautious (high threshold)", "params": {"mu": 5.0, "sigma": 1.0, "theta": 1.6}},
        {"label": "Variable rate", "params": {"mu": 5.0, "sigma": 2.0, "theta": 1.0}},
    ],
    prerequisites=["ddm_rt"],
    guide={
        "what_for": (
            "You use this model to describe the whole distribution of reaction times, not just the "
            "average. It says each response comes from a signal rising in a straight line to a "
            "threshold, at a rate that varies from trial to trial. Fitted across conditions with "
            "the rate spread assumed equal, it can tell you whether a condition changed the rate "
            "of rise or the threshold."
        ),
        "read_chart": (
            "The x axis is reaction time in milliseconds. The y axis is how common each reaction "
            "time is: the share of trials falling in each millisecond. The peak shows the most "
            "common time, and the long right tail shows the occasional slow responses. The caption "
            "gives the median, the time that half of the trials beat."
        ),
        "try_this": [
            "Click Typical saccade, then Cautious (high threshold). The median moves from 200 ms "
            "to 320 ms and the curve gets lower and wider, because every reaction time is stretched "
            "by the same factor of 1.6.",
            "Click Typical saccade, then Variable rate. The median stays at 200 ms, but the curve "
            "gets wider and the slow tail longer: 90% of trials now respond within 410 ms instead "
            "of 269 ms.",
            "Click Typical saccade and drag Mean rate of rise from 5 down to 2.5. The median doubles "
            "from 200 ms to 400 ms and the curve spreads out to the right.",
        ],
        "in_a_study": (
            "You need many reaction times per condition, ideally a few hundred, for example "
            "saccade latencies to a target that appears at an unpredictable moment. Plot them on a "
            "reciprobit plot (cumulative probability against minus one over reaction time). Reaction "
            "times alone only fix the mean and spread of the rate relative to the threshold, so "
            "add a constraint across conditions, usually a shared rate spread. Then a line that "
            "shifts sideways points to a rate change, and one that swivels points to a threshold change."
        ),
        "common_mistake": (
            "Comparing only mean reaction times between conditions. Two conditions can have the "
            "same mean but very different shapes. Another mistake is estimating all three "
            "parameters at once: reaction times only fix the ratios of rate and spread to "
            "threshold, so one of them must be fixed."
        ),
    },
))
