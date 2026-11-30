"""
Bayesian Models module — content, simulations, exercises, layout, callbacks.
"""

MODULE_INTRO = """
Bayesian models treat perception, learning, and decision-making as problems of **probabilistic
inference**. The brain is viewed as a Bayesian reasoner: it maintains beliefs about hidden
states of the world, updates them upon receiving observations, and selects actions to minimise
expected cost.

This module covers four Bayesian frameworks: **Gaussian inference** (combining prior knowledge
with noisy observations), the **Kalman filter** (tracking dynamic hidden states), **predictive
coding** (hierarchical inference through prediction-error minimisation), and **discrete belief
updating** (categorical state inference).
"""

GAUSSIAN_TEXT = """
In Bayesian perception, the brain combines a prior belief about a stimulus \\\\( P(s) \\\\)
with the likelihood of an observation \\\\( P(x | s) \\\\) to form a posterior \\\\( P(s | x) \\\\):

\\\\( P(s | x) \\\\propto P(x | s) \\\\cdot P(s) \\\\)

For Gaussian distributions, this has a **closed-form solution**:

\\\\( \\\\sigma^2_{\\\\text{post}} = \\\\frac{1}{1/\\\\sigma^2_{\\\\text{prior}} + 1/\\\\sigma^2_{\\\\text{lik}}} \\\\)

\\\\( \\\\mu_{\\\\text{post}} = \\\\sigma^2_{\\\\text{post}} \\\\left( \\\\frac{\\\\mu_{\\\\text{prior}}}{\\\\sigma^2_{\\\\text{prior}}} + \\\\frac{x}{\\\\sigma^2_{\\\\text{lik}}} \\\\right) \\\\)

**Intuition:** The posterior mean is a **precision-weighted average** of prior and observation.
High prior precision (narrow prior) → posterior close to prior. High likelihood precision
(high sensory reliability) → posterior close to observation.

**Cognitive relevance:** Explains why perception is biased by expectations, why repeated
stimuli are underestimated (regression to the mean), and why attention (which sharpens
likelihoods) affects perceptual sensitivity.
"""

KALMAN_TEXT = """
The Kalman filter is a recursive Bayesian estimator for **linear Gaussian dynamical systems**.
It tracks a hidden state \\\\( x_t \\\\) that evolves over time, given noisy observations \\\\( y_t \\\\).

**Predict step:**

\\\\( \\\\hat{x}_{t|t-1} = x_{t-1|t-1} \\\\)

\\\\( P_{t|t-1} = P_{t-1|t-1} + Q \\\\) (state uncertainty grows by process noise \\\\( Q \\\\))

**Update step:**

\\\\( K_t = \\\\frac{P_{t|t-1}}{P_{t|t-1} + R} \\\\) (Kalman gain)

\\\\( \\\\hat{x}_{t|t} = \\\\hat{x}_{t|t-1} + K_t (y_t - \\\\hat{x}_{t|t-1}) \\\\)

\\\\( P_{t|t} = (1 - K_t) P_{t|t-1} \\\\)

**Cognitive relevance:** Models how the brain tracks changing stimuli (smooth pursuit eye
movements, motor adaptation, speech perception). The Kalman gain \\\\( K_t \\\\) can be
interpreted as the brain's moment-to-moment learning rate.
"""

PRED_CODING_TEXT = """
Predictive coding (Rao & Ballard, 1999) proposes that the brain is a **hierarchical generative
model** that constantly predicts its own inputs. Only **prediction errors** (differences
between predictions and observations) propagate up the hierarchy.

In the simplest 2-level implementation:
- Level 2 sends a **prediction** \\\\( \\\\hat{r} \\\\) down to Level 1
- Level 1 computes the **prediction error** \\\\( e = r - \\\\hat{r} \\\\)
- The error propagates up and updates Level 2's representation

**Update rules (gradient descent on prediction error):**

\\\\( \\\\hat{r} \\\\leftarrow \\\\hat{r} + \\\\alpha_{\\\\text{pred}} \\\\cdot e \\\\)

\\\\( r \\\\leftarrow r + \\\\alpha_{\\\\text{err}} \\\\cdot (s - r) \\\\)

**Neuroscience link:** Superficial pyramidal cells transmit prediction errors (bottom-up);
deep pyramidal cells carry predictions (top-down). This matches the anatomy of cortical
feedback and feedforward connections.
"""

BELIEF_TEXT = """
Discrete belief updating describes how an agent updates its beliefs over a **categorical**
set of hidden states \\\\( s \\\\in \\\\{1, \\\\ldots, K\\\\} \\\\), given a sequence of observations.

**Update rule:**

\\\\( b_t(s) = \\\\frac{P(o_t | s) \\\\cdot b_{t-1}(s)}{\\\\sum_{s'} P(o_t | s') b_{t-1}(s')} \\\\)

This is equivalent to a hidden Markov model (HMM) filter step when state transitions
are incorporated.

**Applications:** Modelling ambiguous perception (is this a face or a vase?),
reward-state inference in reversal learning, and social cognition (inferring others' intentions).

**Pitfalls:** Requires a correct generative model; misspecified likelihoods lead to
systematically biased posteriors (a potential model for psychopathology).
"""

REFERENCES = [
    {
        "authors": "Helmholtz, H. von",
        "year": 1860,
        "title": "Handbuch der physiologischen Optik (perception as unconscious inference)",
        "journal": "Dover (trans. 1962)",
        "url": "",
    },
    {
        "authors": "Kalman, R. E.",
        "year": 1960,
        "title": "A new approach to linear filtering and prediction problems",
        "journal": "Journal of Basic Engineering",
        "url": "https://doi.org/10.1115/1.3662552",
    },
    {
        "authors": "Rao, R. P. N., & Ballard, D. H.",
        "year": 1999,
        "title": "Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects",
        "journal": "Nature Neuroscience",
        "url": "https://doi.org/10.1038/4580",
    },
    {
        "authors": "Dayan, P., & Abbott, L. F.",
        "year": 2001,
        "title": "Theoretical Neuroscience",
        "journal": "MIT Press",
        "url": "https://mitpress.mit.edu/9780262541275/",
    },
    {
        "authors": "Friston, K. J.",
        "year": 2010,
        "title": "The free-energy principle: a unified brain theory?",
        "journal": "Nature Reviews Neuroscience",
        "url": "https://doi.org/10.1038/nrn2787",
    },
]

EXERCISES = [
    {
        "id": "bay-ex1",
        "title": "Exercise 1: Gaussian Bayesian Inference",
        "description": (
            "Given a Gaussian prior N(0, 4) and a Gaussian likelihood N(obs, 1), "
            "compute the posterior mean and variance for obs = 3. "
            "Then compute the posterior after a second observation of obs = 2. "
            "Print both posterior means and variances."
        ),
        "starter": """\
import numpy as np

# Prior: N(mu_prior, sigma_prior^2)
mu_prior = 0.0
sigma2_prior = 4.0  # variance (sigma^2)

# Likelihood: N(obs, sigma_lik^2)
sigma2_lik = 1.0

# Observation 1
obs1 = 3.0
# --- YOUR CODE HERE ---
# Compute posterior sigma2 and mu after obs1

# Observation 2 (update using obs1 posterior as new prior)
obs2 = 2.0
# --- YOUR CODE HERE ---
# Compute posterior after obs2

print("After obs1:", mu_post1, sigma2_post1)
print("After obs2:", mu_post2, sigma2_post2)
""",
        "hints": [
            "Posterior variance: `sigma2_post = 1 / (1/sigma2_prior + 1/sigma2_lik)`. This is the harmonic mean of precisions.",
            "Posterior mean: `mu_post = sigma2_post * (mu_prior / sigma2_prior + obs / sigma2_lik)`. This is a precision-weighted average.",
            "For the second observation, use the first posterior as the new prior: `mu_prior2 = mu_post1`, `sigma2_prior2 = sigma2_post1`.",
        ],
        "solution": """\
```python
import numpy as np

mu_prior, sigma2_prior = 0.0, 4.0
sigma2_lik = 1.0

# After obs1 = 3.0
obs1 = 3.0
sigma2_post1 = 1 / (1/sigma2_prior + 1/sigma2_lik)
mu_post1 = sigma2_post1 * (mu_prior/sigma2_prior + obs1/sigma2_lik)

# After obs2 = 2.0
obs2 = 2.0
sigma2_post2 = 1 / (1/sigma2_post1 + 1/sigma2_lik)
mu_post2 = sigma2_post2 * (mu_post1/sigma2_post1 + obs2/sigma2_lik)

print(f"After obs1: mu={mu_post1:.3f}, sigma2={sigma2_post1:.3f}")
print(f"After obs2: mu={mu_post2:.3f}, sigma2={sigma2_post2:.3f}")
```
""",
    },
    {
        "id": "bay-ex2",
        "title": "Exercise 2: One Step of the Kalman Update",
        "description": (
            "Implement one Kalman filter predict + update step. "
            "Prior: mean=0, variance=1. Process noise Q=0.1, observation noise R=2. "
            "Observation y=1.5. Print the posterior mean and the Kalman gain."
        ),
        "starter": """\
import numpy as np

# Prior
x_hat = 0.0   # prior mean
P = 1.0       # prior variance

# Noise
Q = 0.1  # process noise
R = 2.0  # observation noise

y = 1.5  # observation

# --- YOUR CODE HERE ---
# Predict step: update P by adding Q
# Update step: compute Kalman gain K, update x_hat and P
# Print K and posterior x_hat
""",
        "hints": [
            "Predict step: `P_pred = P + Q`. The variance grows by the process noise.",
            "Kalman gain: `K = P_pred / (P_pred + R)`. K is between 0 (trust prior) and 1 (trust observation).",
            "Update: `x_hat_post = x_hat + K * (y - x_hat)` and `P_post = (1 - K) * P_pred`. Print K and x_hat_post.",
        ],
        "solution": """\
```python
import numpy as np

x_hat, P = 0.0, 1.0
Q, R = 0.1, 2.0
y = 1.5

# Predict
P_pred = P + Q

# Update
K = P_pred / (P_pred + R)
x_hat_post = x_hat + K * (y - x_hat)
P_post = (1 - K) * P_pred

print(f"Kalman gain K = {K:.4f}")
print(f"Posterior mean = {x_hat_post:.4f}")
print(f"Posterior variance = {P_post:.4f}")
```
""",
    },
    {
        "id": "bay-ex3",
        "title": "Exercise 3: Discrete Belief Updating",
        "description": (
            "Implement 3-state discrete belief updating. States: 0=low, 1=medium, 2=high reward. "
            "Prior: uniform [1/3, 1/3, 1/3]. Likelihood of observing reward given state: "
            "[0.1, 0.5, 0.9]. Observe reward=True, then reward=False, then reward=True. "
            "Print the belief distribution after each observation."
        ),
        "starter": """\
import numpy as np

# States: 0=low, 1=medium, 2=high
prior = np.array([1/3, 1/3, 1/3])
# P(reward | state)
P_reward_given_state = np.array([0.1, 0.5, 0.9])

observations = [True, False, True]
belief = prior.copy()

for obs in observations:
    # --- YOUR CODE HERE ---
    # Compute likelihood, multiply by prior, normalise
    pass
    print(f"obs={obs}: belief = {np.round(belief, 3)}")
""",
        "hints": [
            "The likelihood of an observation is `lik = P_reward_given_state if obs else (1 - P_reward_given_state)`.",
            "Update: `belief = lik * belief`. This is the unnormalised posterior.",
            "Normalise: `belief = belief / belief.sum()`. Now it sums to 1.",
        ],
        "solution": """\
```python
import numpy as np

prior = np.array([1/3, 1/3, 1/3])
P_reward_given_state = np.array([0.1, 0.5, 0.9])
observations = [True, False, True]
belief = prior.copy()

for obs in observations:
    lik = P_reward_given_state if obs else (1 - P_reward_given_state)
    belief = lik * belief
    belief = belief / belief.sum()
    print(f"obs={obs}: belief = {np.round(belief, 3)}")
```
""",
    },
]
