"""
Reinforcement Learning module — content, simulations, exercises, layout, callbacks.
"""

MODULE_INTRO = """
Reinforcement learning (RL) models describe how animals and humans learn from reward and
punishment. The core insight is that **prediction errors** — the difference between expected
and received reward — drive learning. This same signal has been identified in dopaminergic
neurons of the basal ganglia, providing a direct bridge between computational theory and
neuroscience.

This module covers four canonical RL models: **Rescorla-Wagner** (classical conditioning),
**TD(0) learning** (temporal credit assignment), **actor-critic** (separating what to do from
how good it is), and the **multi-armed bandit** (exploration-exploitation trade-off).
"""

RW_TEXT = """
The Rescorla-Wagner model (1972) describes how associative strength \\\\( V \\\\) between a
conditioned stimulus (CS) and unconditioned stimulus (US) changes on each trial:

\\\\( \\\\delta = r - V \\\\) (prediction error)

\\\\( V \\\\leftarrow V + \\\\alpha \\\\cdot \\\\delta \\\\)

where \\\\( \\\\alpha \\\\) is the learning rate and \\\\( r \\\\) is the received reward (0 or 1).

**Key predictions:**
- Acquisition: V increases toward reward probability under consistent reinforcement
- Extinction: V decreases when reward is withheld
- Blocking: a pre-trained CS prevents conditioning to a novel CS added later (because \\\\( \\\\delta ≈ 0 \\\\))
- Overshadowing: two simultaneous CSs compete for predictive strength

**Neural connection:** Dopamine neurons in VTA/SNc fire in proportion to \\\\( \\\\delta \\\\).
During acquisition they fire at US onset; after learning they fire at CS onset (Schultz et al., 1997).
"""

TD_TEXT = """
Temporal Difference (TD) learning extends the Rescorla-Wagner model to sequences of states,
allowing learning to propagate backward through time.

**TD(0) update:**

\\\\( \\\\delta_t = r_t + \\\\gamma V(s_{t+1}) - V(s_t) \\\\) (TD error)

\\\\( V(s_t) \\\\leftarrow V(s_t) + \\\\alpha \\\\delta_t \\\\)

where \\\\( \\\\gamma \\\\) is the discount factor (how much future rewards are worth today).

**Key insight:** The TD error \\\\( \\\\delta_t \\\\) is the **surprise** at each time step —
how much better (or worse) the current state looks compared to what was expected.
Over episodes, V(s) converges to the true value function \\\\( V^*(s) = \\\\mathbb{E}[\\\\sum_t \\\\gamma^t r_t | s_0=s] \\\\).

**Validation:** TD models explain latent learning, the development of anticipatory dopamine
responses, and the effects of partial reinforcement schedules.
"""

AC_TEXT = """
Actor-Critic models maintain two separate components:
- **Critic:** estimates the value function \\\\( V(s) \\\\), producing the TD error \\\\( \\\\delta_t \\\\)
- **Actor:** maintains a policy \\\\( \\\\pi(a | s) \\\\), updated using the critic's error signal

**Policy update (softmax actor):**

\\\\( \\\\theta(s, a) \\\\leftarrow \\\\theta(s, a) + \\\\alpha_\\\\pi \\\\cdot \\\\delta_t \\\\)

\\\\( \\\\pi(a | s) = \\\\text{softmax}(\\\\theta(s, \\\\cdot)) \\\\)

**Value update (critic):**

\\\\( V(s_t) \\\\leftarrow V(s_t) + \\\\alpha_V \\\\delta_t \\\\)

**Neuroscience mapping:** The actor corresponds to striatal output pathways (direct/indirect);
the critic corresponds to dopaminergic signalling from VTA/SNc. Lesion studies dissociate
these functions in humans and rodents.
"""

BANDIT_TEXT = """
The multi-armed bandit problem asks: given *K* slot machines ("arms") with unknown reward
probabilities, how should an agent choose arms to maximise cumulative reward?

**ε-greedy strategy:** With probability ε, explore (random arm); with probability 1-ε,
exploit (best-known arm). Simple but suboptimal — exploration probability is fixed.

**UCB1 strategy:**

\\\\( a^* = \\\\arg\\\\max_a \\\\left[ Q(a) + c \\\\sqrt{\\\\frac{\\\\ln t}{N(a)}} \\\\right] \\\\)

where \\\\( Q(a) \\\\) is estimated reward, \\\\( N(a) \\\\) is the number of times arm \\\\( a \\\\) was
chosen, and \\\\( t \\\\) is total pulls. The bonus term decreases as arms are sampled more
often — optimistic uncertainty estimates drive systematic exploration.

**Cognitive relevance:** Exploration-exploitation trade-offs underlie curiosity, foraging
behaviour, and psychiatric conditions such as apathy and impulsivity.
"""

REFERENCES = [
    {
        "authors": "Rescorla, R. A., & Wagner, A. R.",
        "year": 1972,
        "title": "A theory of Pavlovian conditioning: Variations in the effectiveness of reinforcement and nonreinforcement",
        "journal": "Classical Conditioning II (Prokasy, ed.)",
        "url": "",
    },
    {
        "authors": "Sutton, R. S., & Barto, A. G.",
        "year": 2018,
        "title": "Reinforcement Learning: An Introduction (2nd ed.)",
        "journal": "MIT Press",
        "url": "http://incompleteideas.net/book/the-book-2nd.html",
    },
    {
        "authors": "Schultz, W., Dayan, P., & Montague, P. R.",
        "year": 1997,
        "title": "A neural substrate of prediction and reward",
        "journal": "Science",
        "url": "https://doi.org/10.1126/science.275.5306.1593",
    },
    {
        "authors": "Dayan, P., & Daw, N. D.",
        "year": 2008,
        "title": "Decision theory, reinforcement learning, and the brain",
        "journal": "Cognitive, Affective, & Behavioral Neuroscience",
        "url": "https://doi.org/10.3758/CABN.8.4.429",
    },
    {
        "authors": "O'Doherty, J. P., et al.",
        "year": 2004,
        "title": "Dissociable roles of ventral and dorsal striatum in instrumental conditioning",
        "journal": "Science",
        "url": "https://doi.org/10.1126/science.1104621",
    },
]

EXERCISES = [
    {
        "id": "rl-ex1",
        "title": "Exercise 1: Implement the Rescorla-Wagner Rule",
        "description": (
            "Simulate 50 trials of classical conditioning. "
            "Reward probability = 0.7. Learning rate α = 0.1, initial V = 0. "
            "Print V after trials 1, 10, 25, and 50. Pre-imported: `np`."
        ),
        "starter": """\
import numpy as np

rng = np.random.default_rng(42)
alpha = 0.1
reward_prob = 0.7
V = 0.0

for trial in range(50):
    r = int(rng.random() < reward_prob)
    # --- YOUR CODE HERE ---
    # Compute prediction error delta
    # Update V
    if trial in [0, 9, 24, 49]:
        print(f"Trial {trial+1}: V = {V:.4f}")
""",
        "hints": [
            "Prediction error: `delta = r - V`. On rewarded trials (r=1), delta > 0 when V < 1.",
            "Update: `V = V + alpha * delta`. After many trials, V converges to the reward probability (0.7).",
            "Print V at the specified trials using the conditional `if trial in [0, 9, 24, 49]`.",
        ],
        "solution": """\
```python
import numpy as np

rng = np.random.default_rng(42)
alpha, reward_prob, V = 0.1, 0.7, 0.0

for trial in range(50):
    r = int(rng.random() < reward_prob)
    delta = r - V
    V = V + alpha * delta
    if trial in [0, 9, 24, 49]:
        print(f"Trial {trial+1}: V = {V:.4f}")
```
Expected: V gradually increases toward ~0.7.
""",
    },
    {
        "id": "rl-ex2",
        "title": "Exercise 2: TD(0) Value Estimation on a 5-State Chain",
        "description": (
            "Implement TD(0) learning on a 5-state linear chain. "
            "States 0-3 have reward 0; state 4 (terminal) has reward 1. "
            "Transition: always move right. Run 200 episodes, α=0.1, γ=0.9. "
            "Print the final V(s) for all states. Pre-imported: `np`."
        ),
        "starter": """\
import numpy as np

n_states = 5
V = np.zeros(n_states)
alpha = 0.1
gamma = 0.9

for episode in range(200):
    s = 0  # always start at state 0
    while s < n_states - 1:
        s_next = s + 1  # deterministic: always move right
        r = 1.0 if s_next == n_states - 1 else 0.0

        # --- YOUR CODE HERE ---
        # Compute TD error delta (V of terminal state = 0)
        # Update V[s]
        # Move to s_next

        s = s_next

print("Final V(s):", np.round(V, 3))
""",
        "hints": [
            "For the TD error: `delta = r + gamma * V[s_next] - V[s]`. Note: for the terminal state (s_next = n_states-1), V[s_next] = 0 (terminal).",
            "Actually, since s_next IS n_states-1 when r=1, and V[4] will be updated too, just use the array: `V_next = V[s_next] if s_next < n_states - 1 else 0`.",
            "Update: `V[s] = V[s] + alpha * delta`. Then set `s = s_next` to continue the episode.",
        ],
        "solution": """\
```python
import numpy as np

n_states = 5
V = np.zeros(n_states)
alpha, gamma = 0.1, 0.9

for episode in range(200):
    s = 0
    while s < n_states - 1:
        s_next = s + 1
        r = 1.0 if s_next == n_states - 1 else 0.0
        V_next = V[s_next] if s_next < n_states - 1 else 0.0
        delta = r + gamma * V_next - V[s]
        V[s] = V[s] + alpha * delta
        s = s_next

print("Final V(s):", np.round(V, 3))
```
Expected (approx): V ≈ [0.656, 0.729, 0.810, 0.900, 0.000].
""",
    },
    {
        "id": "rl-ex3",
        "title": "Exercise 3: UCB1 vs ε-greedy on a Bandit",
        "description": (
            "Implement UCB1 arm selection and compare cumulative regret to ε-greedy "
            "on a 5-arm bandit with true means [0.1, 0.3, 0.5, 0.7, 0.9]. "
            "Run 500 trials. ε = 0.1 for ε-greedy. Print regret after 100, 300, 500 trials. "
            "Pre-imported: `np`. Use `run_bandit` for ε-greedy comparison."
        ),
        "starter": """\
import numpy as np

rng = np.random.default_rng(42)
true_means = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
K = len(true_means)
n_trials = 500
c = 1.0  # UCB exploration constant

Q = np.zeros(K)   # estimated Q-values
N = np.zeros(K)   # arm pull counts
cumulative_regret = 0.0

# Pull each arm once to initialise
for a in range(K):
    r = int(rng.random() < true_means[a])
    Q[a] = r
    N[a] = 1

for t in range(K, n_trials):
    # --- YOUR CODE HERE ---
    # Compute UCB1 bonus for each arm
    # Select arm with highest UCB1 value
    # Pull arm, observe reward, update Q and N
    pass

    if t in [99, 299, 499]:
        print(f"Trial {t+1}: regret = {cumulative_regret:.2f}")
""",
        "hints": [
            "UCB1 value for arm a: `ucb = Q[a] + c * np.sqrt(np.log(t) / N[a])`. The bonus shrinks as arm a is pulled more.",
            "Select arm: `a = np.argmax(ucb_values)`. Pull it: `r = int(rng.random() < true_means[a])`.",
            "Update: `N[a] += 1; Q[a] = Q[a] + (r - Q[a]) / N[a]` (incremental mean). Regret per step = `true_means.max() - true_means[a]`.",
        ],
        "solution": """\
```python
import numpy as np

rng = np.random.default_rng(42)
true_means = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
K, n_trials, c = len(true_means), 500, 1.0

Q = np.zeros(K)
N = np.zeros(K)
cumulative_regret = 0.0

for a in range(K):
    r = int(rng.random() < true_means[a])
    Q[a] = r; N[a] = 1

for t in range(K, n_trials):
    ucb = Q + c * np.sqrt(np.log(t) / N)
    a = np.argmax(ucb)
    r = int(rng.random() < true_means[a])
    N[a] += 1
    Q[a] += (r - Q[a]) / N[a]
    cumulative_regret += true_means.max() - true_means[a]
    if t in [99, 299, 499]:
        print(f"Trial {t+1}: regret = {cumulative_regret:.2f}")
```
""",
    },
]
