"""Reinforcement Learning module — simulation functions."""

import numpy as np


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


# ---------------------------------------------------------------------------
# 1. Rescorla-Wagner
# ---------------------------------------------------------------------------
def run_rescorla_wagner(
    alpha: float = 0.1,
    n_trials: int = 80,
    reward_prob: float = 0.7,
    seed: int = 42,
) -> dict:
    """Simulate Rescorla-Wagner classical conditioning.

    Returns
    -------
    dict: trials, V, delta, rewards
    """
    rng = np.random.default_rng(seed)
    rewards = (rng.random(n_trials) < reward_prob).astype(float)

    V = np.zeros(n_trials + 1)
    delta = np.zeros(n_trials)

    for t in range(n_trials):
        d = rewards[t] - V[t]
        delta[t] = d
        V[t + 1] = V[t] + alpha * d

    return {
        "trials": np.arange(n_trials),
        "V": V[:-1],
        "V_final": V[-1],
        "delta": delta,
        "rewards": rewards,
    }


# ---------------------------------------------------------------------------
# 2. TD(0) on linear chain
# ---------------------------------------------------------------------------
def run_td_learning(
    alpha: float = 0.1,
    gamma: float = 0.9,
    n_episodes: int = 200,
    n_states: int = 5,
    seed: int = 42,
) -> dict:
    """TD(0) value learning on a deterministic linear chain.

    States 0..n_states-2 → reward 0; reaching state n_states-1 → reward 1.
    Transition: always move one state right.

    Returns
    -------
    dict: V_history (n_episodes, n_states), V_final, td_errors (episode 0, 50, 199)
    """
    rng = np.random.default_rng(seed)
    V = np.zeros(n_states)
    V_history = []
    td_errors_all = []

    for ep in range(n_episodes):
        s = 0
        ep_errors = []
        while s < n_states - 1:
            s_next = s + 1
            r = 1.0 if s_next == n_states - 1 else 0.0
            V_next = V[s_next] if s_next < n_states - 1 else 0.0
            delta = r + gamma * V_next - V[s]
            V[s] += alpha * delta
            ep_errors.append(delta)
            s = s_next
        V_history.append(V.copy())
        td_errors_all.append(ep_errors)

    return {
        "V_history": np.array(V_history),
        "V_final": V.copy(),
        "td_errors_all": td_errors_all,
        "states": np.arange(n_states),
        "episodes": np.arange(n_episodes),
    }


# ---------------------------------------------------------------------------
# 3. Actor-Critic
# ---------------------------------------------------------------------------
def run_actor_critic(
    alpha_v: float = 0.1,
    alpha_pi: float = 0.05,
    gamma: float = 0.9,
    n_episodes: int = 300,
    n_states: int = 5,
    seed: int = 42,
) -> dict:
    """Actor-Critic on a 2-action chain environment.

    At each state the agent chooses between action 0 (move right, correct)
    and action 1 (stay, incorrect).  The actor learns to prefer action 0
    via TD-error-weighted policy gradient; the critic learns state values.

    Returns
    -------
    dict: V_history, policy_history (P(action 0) for state 0 over episodes),
          reward_per_episode, td_errors, episodes
    """
    rng = np.random.default_rng(seed)
    n_actions = 2  # 0 = move right (correct), 1 = stay (incorrect)
    V = np.zeros(n_states)
    theta = np.zeros((n_states, n_actions))  # policy preferences

    V_history = []
    policy_history = []  # P(action 0) for state 0 at end of each episode
    reward_per_episode = []
    td_errors = []

    for ep in range(n_episodes):
        s = 0
        total_reward = 0.0
        ep_td = []
        step = 0
        while s < n_states - 1 and step < 20:
            step += 1
            # Softmax policy over 2 actions
            prefs = theta[s]
            prefs_shifted = prefs - prefs.max()
            exp_prefs = np.exp(prefs_shifted)
            pi = exp_prefs / exp_prefs.sum()
            a = rng.choice(n_actions, p=pi)

            if a == 0:  # move right
                s_next = s + 1
            else:       # stay
                s_next = s

            r = 1.0 if s_next == n_states - 1 else 0.0
            V_next = V[s_next] if s_next < n_states else 0.0

            delta = r + gamma * V_next - V[s]
            V[s] += alpha_v * delta
            theta[s, a] += alpha_pi * delta
            total_reward += r
            ep_td.append(delta)
            s = s_next

        # Policy probability for state 0 (move-right action)
        p0 = theta[0]
        p0_shifted = p0 - p0.max()
        exp_p0 = np.exp(p0_shifted)
        pi0 = exp_p0 / exp_p0.sum()

        V_history.append(V.copy())
        policy_history.append(pi0[0])
        reward_per_episode.append(total_reward)
        td_errors.append(np.mean(ep_td) if ep_td else 0.0)

    return {
        "V_history": np.array(V_history),
        "V_final": V.copy(),
        "policy_history": np.array(policy_history),
        "reward_per_episode": np.array(reward_per_episode),
        "td_errors": np.array(td_errors),
        "episodes": np.arange(n_episodes),
    }


# ---------------------------------------------------------------------------
# 4. Multi-armed bandit
# ---------------------------------------------------------------------------
def run_bandit(
    n_arms: int = 5,
    n_trials: int = 500,
    epsilon: float = 0.1,
    true_means: list[float] | None = None,
    seed: int = 42,
) -> dict:
    """ε-greedy AND UCB1 bandit, run in parallel for comparison.

    Both strategies first pull each arm once, in order (warm-up).  After that,
    ε-greedy picks a uniformly random arm with probability epsilon and the
    arm with the highest running mean otherwise; UCB1 adds its exploration bonus.
    Regret is cumulative expected regret: on each trial it adds the gap between
    the best arm's mean and the chosen arm's mean (not the realised reward).

    Returns
    -------
    dict: trials, regret_eps, regret_ucb, Q_eps, Q_ucb, arm_counts_eps, arm_counts_ucb
    """
    # Separate generators: changing epsilon must not change the UCB1 run.
    rng = np.random.default_rng(seed)            # epsilon-greedy choices and rewards
    rng_ucb = np.random.default_rng(seed + 1)    # UCB1 rewards
    if true_means is None:
        true_means = np.linspace(0.1, 0.9, n_arms)
    true_means = np.asarray(true_means)
    best_mean = true_means.max()

    # ε-greedy
    Q_eps = np.zeros(n_arms)
    N_eps = np.zeros(n_arms, dtype=int)
    regret_eps = np.zeros(n_trials)

    # UCB1
    Q_ucb = np.zeros(n_arms)
    N_ucb = np.zeros(n_arms, dtype=int)
    regret_ucb = np.zeros(n_trials)

    cum_eps, cum_ucb = 0.0, 0.0

    for t in range(n_trials):
        # ε-greedy
        # Warm-up: pull each arm once, in order; then epsilon-greedy.
        if t < n_arms:
            a_eps = t
        elif rng.random() < epsilon:
            a_eps = int(rng.integers(n_arms))
        else:
            a_eps = int(np.argmax(Q_eps))
        r_eps = int(rng.random() < true_means[a_eps])
        N_eps[a_eps] += 1
        Q_eps[a_eps] += (r_eps - Q_eps[a_eps]) / N_eps[a_eps]
        cum_eps += best_mean - true_means[a_eps]
        regret_eps[t] = cum_eps

        # UCB1 (initialise by pulling each arm once)
        if t < n_arms:
            a_ucb = t
        else:
            bonus = np.sqrt(2.0 * np.log(t + 1) / (N_ucb + 1e-9))
            a_ucb = int(np.argmax(Q_ucb + bonus))
        r_ucb = int(rng_ucb.random() < true_means[a_ucb])
        N_ucb[a_ucb] += 1
        Q_ucb[a_ucb] += (r_ucb - Q_ucb[a_ucb]) / N_ucb[a_ucb]
        cum_ucb += best_mean - true_means[a_ucb]
        regret_ucb[t] = cum_ucb

    return {
        "trials": np.arange(n_trials),
        "regret_eps": regret_eps,
        "regret_ucb": regret_ucb,
        "Q_eps": Q_eps,
        "Q_ucb": Q_ucb,
        "arm_counts_eps": N_eps,
        "arm_counts_ucb": N_ucb,
        "true_means": true_means,
    }
