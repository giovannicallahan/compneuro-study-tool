"""Bayesian Models module — simulation functions."""

import numpy as np
from scipy.stats import norm


def run_gaussian_inference(
    prior_mean: float = 0.0,
    prior_std: float = 2.0,
    likelihood_std: float = 1.0,
    observations: list[float] | None = None,
) -> dict:
    """Compute sequential Gaussian Bayesian updates.

    Returns
    -------
    dict: x_grid, prior_pdf, likelihoods, posteriors, means, variances
    """
    if observations is None:
        observations = [3.0]

    x_grid = np.linspace(-10, 10, 500)
    prior_pdf = norm.pdf(x_grid, prior_mean, prior_std)

    mu = prior_mean
    sigma2 = prior_std ** 2
    sigma2_lik = likelihood_std ** 2

    posteriors = []
    likelihoods = []
    means = [mu]
    variances = [sigma2]

    for obs in observations:
        lik_pdf = norm.pdf(x_grid, obs, likelihood_std)
        likelihoods.append(lik_pdf)

        # Closed-form update
        sigma2_post = 1 / (1 / sigma2 + 1 / sigma2_lik)
        mu_post = sigma2_post * (mu / sigma2 + obs / sigma2_lik)
        post_pdf = norm.pdf(x_grid, mu_post, np.sqrt(sigma2_post))
        posteriors.append(post_pdf)

        means.append(mu_post)
        variances.append(sigma2_post)
        mu, sigma2 = mu_post, sigma2_post

    return {
        "x_grid": x_grid,
        "prior_pdf": prior_pdf,
        "likelihoods": likelihoods,
        "posteriors": posteriors,
        "means": means,
        "variances": variances,
    }


def run_kalman_filter(
    process_noise: float = 0.5,
    obs_noise: float = 2.0,
    n_steps: int = 60,
    true_amplitude: float = 3.0,
    seed: int = 42,
) -> dict:
    """1D Kalman filter tracking a random-walk signal.

    The hidden signal is exactly the process the filter assumes:
        x_t = x_{t-1} + w_t,  w_t ~ N(0, Q)       (Q = process_noise, a variance)
        y_t = x_t + v_t,      v_t ~ N(0, R)       (R = obs_noise, a variance)
    The process and observation noise use separate seeded generators, so
    changing R does not change the hidden signal.  Changing Q changes both the
    hidden signal (bigger steps) and the filter's assumption about it.
    `true_amplitude` is kept for backward compatibility and is unused.

    Returns
    -------
    dict: t, true_signal, observations, filtered, uncertainty, kalman_gain
    """
    rng_proc = np.random.default_rng(seed)
    rng_obs = np.random.default_rng(seed + 1)
    t = np.arange(n_steps)
    true_signal = np.cumsum(rng_proc.normal(0.0, np.sqrt(process_noise), n_steps))
    observations = true_signal + rng_obs.normal(0.0, np.sqrt(obs_noise), n_steps)

    # The walk starts from 0, which the filter knows exactly (P = 0).
    x_hat = 0.0
    P = 0.0
    filtered = np.zeros(n_steps)
    uncertainty = np.zeros(n_steps)
    kalman_gain = np.zeros(n_steps)

    for i in range(n_steps):
        # Predict
        P_pred = P + process_noise
        # Update
        K = P_pred / (P_pred + obs_noise)
        x_hat = x_hat + K * (observations[i] - x_hat)
        P = (1 - K) * P_pred
        filtered[i] = x_hat
        uncertainty[i] = np.sqrt(P)
        kalman_gain[i] = K

    return {
        "t": t,
        "true_signal": true_signal,
        "observations": observations,
        "filtered": filtered,
        "uncertainty": uncertainty,
        "kalman_gain": kalman_gain,
    }


def run_predictive_coding(
    alpha_pred: float = 0.1,
    alpha_err: float = 0.3,
    T: int = 100,
    seed: int = 42,
) -> dict:
    """Minimal 2-level predictive coding loop.

    Level 1 holds a representation r of the input s; level 2 holds a
    prediction p of r.  Two prediction errors drive the updates:
        e_s = s - r          bottom-up (sensory) error
        e_p = r - p          error between level 1 and the top-down prediction
        r  <- r + alpha_err  * (e_s - e_p)   # r is pulled toward the input AND toward the prediction
        p  <- p + alpha_pred * e_p           # the prediction moves toward r
    Each update is a gradient step on F = (e_s**2 + e_p**2) / 2.  At the steady
    state both errors are zero and r = p = s.  alpha_err is kept at or below
    0.6, where this loop is stable for every alpha_pred up to 0.5; larger
    values are capped at 0.6 (the older module page allows up to 0.9).
    The simulation is deterministic (no noise); `seed` is kept for compatibility.

    Returns
    -------
    dict: t, input_signal, representation, prediction, pred_error (e_p), sensory_error (e_s)
    """
    alpha_err = min(float(alpha_err), 0.6)
    t = np.arange(T)
    # Piecewise constant input signal
    s = np.zeros(T)
    s[:T // 3] = 1.0
    s[T // 3:2 * T // 3] = -0.5
    s[2 * T // 3:] = 0.8

    r = np.zeros(T)       # Level 1 representation
    r_hat = np.zeros(T)   # Level 2 prediction

    for i in range(1, T):
        e_s = s[i - 1] - r[i - 1]          # bottom-up sensory error
        e_p = r[i - 1] - r_hat[i - 1]      # error against the top-down prediction
        r[i] = r[i - 1] + alpha_err * (e_s - e_p)
        r_hat[i] = r_hat[i - 1] + alpha_pred * e_p

    return {
        "t": t,
        "input_signal": s,
        "representation": r,
        "prediction": r_hat,
        "pred_error": r - r_hat,
        "sensory_error": s - r,
    }


def run_belief_updating(
    n_states: int = 3,
    n_obs: int = 20,
    true_state: int = 2,
    seed: int = 42,
) -> dict:
    """Discrete Bayesian belief updating.

    Returns
    -------
    dict: t, belief_trajectory, observations, true_state
    """
    rng = np.random.default_rng(seed)
    # Likelihood: P(reward | state) increases linearly with state
    p_reward = np.linspace(0.1, 0.9, n_states)
    prior = np.ones(n_states) / n_states

    obs = rng.random(n_obs) < p_reward[true_state]  # binary rewards from true state
    belief = prior.copy()
    trajectory = [belief.copy()]

    for o in obs:
        lik = p_reward if o else (1 - p_reward)
        belief = lik * belief
        belief /= belief.sum()
        trajectory.append(belief.copy())

    return {
        "t": np.arange(n_obs + 1),
        "belief_trajectory": np.array(trajectory),
        "observations": obs,
        "true_state": true_state,
        "p_reward": p_reward,
    }
