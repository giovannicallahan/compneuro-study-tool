"""
glossary.py — Shared jargon definitions.

Keys are lowercase terms.  Values are plain-English definitions (one sentence,
no symbols).  The generic layout renders these as hover tooltips on jargon words
found in explanation text.
"""

GLOSSARY: dict[str, str] = {
    "d-prime": "A number measuring how well a person can tell signal from noise; higher = more sensitive.",
    "d′": "A number measuring how well a person can tell signal from noise; higher = more sensitive.",
    "threshold": "The stimulus intensity at which performance reaches its midpoint (usually 75% correct).",
    "lapse rate": "The fraction of trials where the observer makes an error regardless of stimulus strength, usually due to inattention.",
    "guess rate": "The fraction of correct responses expected by chance (0.5 for two-alternative choice).",
    "just-noticeable difference": "The smallest change in a stimulus that a person can reliably detect.",
    "weber fraction": "The ratio of the just-noticeable difference to the reference stimulus — roughly constant across intensities.",
    "magnitude estimation": "A task where participants assign numbers to stimuli to reflect their perceived intensity.",
    "drift rate": "The average speed at which evidence accumulates toward a decision; higher = stronger signal.",
    "decision bound": "The amount of evidence needed before committing to a response; higher = more cautious.",
    "non-decision time": "The time before evidence starts accumulating, covering sensory encoding and motor execution.",
    "discount rate": "How quickly subjective value falls with delay (or effort); higher = more impulsive.",
    "loss aversion": "The tendency to weight losses more heavily than equal-sized gains.",
    "softmax temperature": "A number controlling how deterministic choices are; near zero = always pick the best, high = random.",
    "associative strength": "The learned expectation that a stimulus predicts an outcome, ranging from 0 to the maximum value.",
    "prediction error": "The difference between what was expected and what actually happened; it drives learning.",
    "td error": "The difference between the expected value at successive time steps; the main signal in temporal-difference learning.",
    "kalman gain": "A weight that blends the prior estimate and the new observation; near 1 = trust the data, near 0 = trust the prior.",
    "sensitivity": "How much d′ increases per unit increase in signal strength.",
    "index of difficulty": "A single number combining target distance and width that predicts movement time in Fitts' Law.",
    "savings": "The reduction in time needed to relearn material compared with the original learning time.",
    "spectral radius": "The largest absolute eigenvalue of a matrix; controls whether a network is stable or chaotic.",
}
