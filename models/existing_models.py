"""
models/existing_models.py — The 15 existing CompNeuro models migrated into the registry.

Each record wraps the existing simulation function from its module,
adds the full DIRECTION.md page fields, and registers itself.
"""

from __future__ import annotations

import numpy as np

from models.registry import ModelRecord, ParamSpec, EquationStep, register


# ---------------------------------------------------------------------------
# Shared imports from existing module simulations (kept as-is)
# ---------------------------------------------------------------------------
def _nn_sim_perceptron(params):
    from modules.neural_networks.simulations import (
        make_linearly_separable_data, run_perceptron,
    )
    X, y = make_linearly_separable_data()
    # Start from a deliberately poor boundary (it misclassifies about half the
    # points) so that learning across epochs is visible.
    result = run_perceptron(X, y, lr=params["lr"], n_epochs=int(params["n_epochs"]),
                            w_init=np.array([-2.0, 1.0]), b_init=1.0)
    acc = result["accuracy_history"]
    full = np.flatnonzero(acc >= 1.0)
    if full.size and full[0] == 0:
        caption = "Starting from a poor boundary, the perceptron reaches 100% accuracy within the first epoch."
    elif full.size:
        caption = (f"Starting from a poor boundary, the perceptron is at {acc[0]*100:.0f}% accuracy after "
                   f"the first epoch and reaches 100% at epoch {full[0] + 1}.")
    else:
        caption = (f"Starting from a poor boundary, the perceptron is at {acc[0]*100:.0f}% accuracy after "
                   f"the first epoch and ends at {acc[-1]*100:.0f}% after {len(acc)} epochs.")
    return {"x": np.arange(1, len(acc) + 1), "y": acc, "caption": caption}


def _nn_sim_mlp(params):
    from modules.neural_networks.simulations import run_mlp_xor
    result = run_mlp_xor(lr=params["lr"], n_epochs=int(params["n_epochs"]),
                         hidden_size=int(params["hidden"]))
    loss = result["loss_history"]
    return {"x": np.arange(1, len(loss) + 1), "y": loss,
            "caption": (f"After {len(loss)} epochs the trained network's mean squared error is "
                        f"{result['final_loss']:.4f} and it answers {result['final_accuracy']*100:.0f}% "
                        f"of the four XOR cases correctly.")}


def _nn_sim_hopfield(params):
    from modules.neural_networks.simulations import (
        make_hopfield_patterns, add_noise, run_hopfield,
    )
    patterns = make_hopfield_patterns(n_patterns=int(params["n_patterns"]), N=100)
    probe = add_noise(patterns[0], noise_frac=params["noise"])
    result = run_hopfield(patterns, probe, n_steps=int(params["n_steps"]))
    traj = result["trajectory"]
    N = traj.shape[1]
    overlaps = np.array([np.dot(traj[i], patterns[0]) / N for i in range(len(traj))])
    final = traj[-1]
    with np.errstate(all="ignore"):
        stable = bool(np.all(np.where(result["W"] @ final >= 0, 1.0, -1.0) == final))
    if stable and overlaps[-1] >= 0.995:
        verdict = "pattern 0 is recalled exactly and the state no longer changes"
    elif stable:
        verdict = "recall is incomplete: the network has settled in a different stable state"
    else:
        verdict = "the network is still changing, so it has not settled yet"
    return {"x": np.arange(len(overlaps)), "y": overlaps,
            "caption": (f"After {int(params['n_steps'])} update steps the overlap with pattern 0 is "
                        f"{overlaps[-1]:.2f}, so {verdict}.")}


def _nn_sim_rate(params):
    from modules.neural_networks.simulations import make_rate_network_weights, run_rate_network
    W = make_rate_network_weights(N=5, w_ee=params["w_ee"], w_ii=params["w_ii"])
    I_ext = np.array([params["i_ext"], 0., 0., 0., 0.])
    result = run_rate_network(W, tau=params["tau"], I_ext=I_ext, T=500.)
    r = result["r"]
    traces = [{"x": result["t"], "y": r[:, i], "name": f"Unit {i+1}"}
              for i in range(r.shape[1])]
    return {"x": result["t"], "y": r[:, 0], "traces": traces,
            "caption": "Firing rates of all 5 units over time; the first unit receives external input and drives the others through the weight matrix."}


# -- Dynamical Systems -------------------------------------------------------

def _ds_sim_hh(params):
    from modules.dynamical_systems.simulations import run_hodgkin_huxley
    result = run_hodgkin_huxley(I_ext=params["I_ext"], T=100.0,
                                gNa=params["gNa"], gK=params["gK"])
    n_spikes = len(result["spike_times"])
    return {"x": result["t"], "y": result["V"],
            "caption": f"The neuron fires {n_spikes} action potential(s) in 100 ms in response to {params['I_ext']:.1f} µA/cm² of injected current."}


def _ds_sim_lif(params):
    from modules.dynamical_systems.simulations import run_lif
    result = run_lif(I_ext=params["I_ext"], tau_m=params["tau_m"],
                     V_thresh=params["V_thresh"])
    n = len(result["spike_times"])
    rate = n / 0.5
    return {"x": result["t"], "y": result["V"],
            "caption": f"The neuron fires {n} spike(s), giving an average firing rate of {rate:.1f} Hz over the 500 ms simulation."}


def _ds_sim_wc(params):
    from modules.dynamical_systems.simulations import run_wilson_cowan
    # Run 2000 ms to judge the long-run behaviour; plot the first 500 ms.
    T_run, T_show = 2000.0, 500.0
    result = run_wilson_cowan(c_ee=params["c_ee"], c_ei=params["c_ei"],
                              c_ie=params["c_ie"], c_ii=params["c_ii"],
                              I_e=params["I_e"], T=T_run)
    t_full, E_full, I_full = result["t"], result["E"], result["I_pop"]

    def _amp(a, b):
        seg = E_full[(t_full >= a) & (t_full < b)]
        return float(seg.max() - seg.min())

    early = _amp(100.0, 300.0)                  # after the start-up transient
    prev = _amp(T_run - 400.0, T_run - 200.0)   # two successive late windows
    last = _amp(T_run - 200.0, T_run)
    if last > 0.005 and last >= 0.95 * prev:
        late = E_full[t_full >= T_run - 200.0]
        d = np.diff(late)
        peaks = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0))
        period = float(np.mean(np.diff(peaks))) * (t_full[1] - t_full[0]) if peaks.size >= 2 else float("nan")
        caption = (f"E and I keep oscillating (a limit cycle): E swings between {late.min():.2f} and "
                   f"{late.max():.2f} with a period of about {period:.0f} ms.")
    elif last > 0.005:
        caption = (f"A damped oscillation: E keeps rising and falling, but each swing is smaller than the one "
                   f"before, so it slowly dies out toward E near {E_full[-1]:.2f}.")
    elif early > 0.01:
        caption = (f"A damped oscillation that dies out: after a few shrinking swings, activity settles to a "
                   f"steady state (a fixed point) with E near {E_full[-1]:.2f} and I near {I_full[-1]:.2f}.")
    else:
        caption = (f"Activity settles to a steady state (a fixed point): E near {E_full[-1]:.2f} "
                   f"and I near {I_full[-1]:.2f}.")
    show = t_full < T_show
    step = 10  # plot every 0.5 ms; integration used 0.05 ms steps
    t, E, I_pop = t_full[show][::step], E_full[show][::step], I_full[show][::step]
    traces = [{"x": t, "y": E, "name": "E (excitatory)"},
              {"x": t, "y": I_pop, "name": "I (inhibitory)"}]
    return {"x": t, "y": E, "traces": traces, "caption": caption}


# -- Bayesian ----------------------------------------------------------------

def _bay_sim_gaussian(params):
    from modules.bayesian.simulations import run_gaussian_inference
    result = run_gaussian_inference(prior_mean=params["prior_mean"],
                                    prior_std=params["prior_std"],
                                    likelihood_std=params["lik_std"],
                                    observations=[params["obs"]])
    x = result["x_grid"]
    traces = [
        {"x": x, "y": result["prior_pdf"], "name": "Prior"},
        {"x": x, "y": result["likelihoods"][0], "name": "Likelihood"},
        {"x": x, "y": result["posteriors"][0], "name": "Posterior"},
    ]
    mu_post = result["means"][1]
    return {"x": x, "y": result["posteriors"][0], "traces": traces,
            "caption": f"After one observation the posterior mean shifts to {mu_post:.3f}, combining the prior and the likelihood according to Bayes' rule."}


def _bay_sim_kalman(params):
    from modules.bayesian.simulations import run_kalman_filter
    result = run_kalman_filter(process_noise=params["Q"],
                               obs_noise=params["R"])
    traces = [
        {"x": result["t"], "y": result["true_signal"], "name": "True signal"},
        {"x": result["t"], "y": result["observations"], "name": "Noisy observations"},
        {"x": result["t"], "y": result["filtered"], "name": "Kalman estimate"},
    ]
    return {"x": result["t"], "y": result["filtered"], "traces": traces,
            "caption": (f"The Kalman filter tracks a random-walk signal (process noise {params['Q']:.2f}, "
                        f"observation noise {params['R']:.1f}); by the end it moves "
                        f"{result['kalman_gain'][-1]*100:.0f}% of the way toward each new observation.")}


def _bay_sim_pred_coding(params):
    from modules.bayesian.simulations import run_predictive_coding
    result = run_predictive_coding(alpha_pred=params["alpha_pred"],
                                   alpha_err=params["alpha_err"])
    traces = [
        {"x": result["t"], "y": result["input_signal"], "name": "Input"},
        {"x": result["t"], "y": result["representation"], "name": "Representation"},
        {"x": result["t"], "y": result["prediction"], "name": "Prediction"},
        {"x": result["t"], "y": result["pred_error"], "name": "Error"},
    ]
    return {"x": result["t"], "y": result["pred_error"], "traces": traces,
            "caption": (f"The representation is pushed toward the input and pulled back toward the prediction. "
                        f"Just before the input first changes (step {len(result['t']) // 3 - 1}), the representation "
                        f"is at {result['representation'][len(result['t']) // 3 - 1]:.2f} for an input of 1.00, "
                        f"with the prediction at {result['prediction'][len(result['t']) // 3 - 1]:.2f}; the error "
                        f"(representation minus prediction) swings away from zero after each change in the input "
                        f"and returns toward zero as the prediction catches up.")}


def _bay_sim_belief(params):
    from modules.bayesian.simulations import run_belief_updating
    result = run_belief_updating(n_states=3, n_obs=int(params["n_obs"]),
                                  true_state=int(params["true_state"]))
    traj = result["belief_trajectory"]
    n_states = traj.shape[1]
    traces = [{"x": result["t"], "y": traj[:, s], "name": f"State {s} belief"}
              for s in range(n_states)]
    return {"x": result["t"], "y": traj[:, 0], "traces": traces,
            "caption": f"Belief about each of the {n_states} possible states over {int(params['n_obs'])} observations; the true state is {int(params['true_state'])}."}


# -- Reinforcement Learning --------------------------------------------------

def _rl_sim_rw(params):
    from modules.reinforcement_learning.simulations import run_rescorla_wagner
    result = run_rescorla_wagner(alpha=params["alpha"],
                                  n_trials=int(params["n_trials"]),
                                  reward_prob=params["reward_prob"])
    traces = [
        {"x": result["trials"], "y": result["V"], "name": "V (associative strength)"},
        {"x": result["trials"], "y": result["delta"], "name": "δ (prediction error)"},
    ]
    return {"x": result["trials"], "y": result["V"], "traces": traces,
            "caption": (f"Associative strength V climbs toward 1 and the prediction errors shrink toward zero, because reward comes on every trial."
                        if params["reward_prob"] >= 1.0 else
                        f"Associative strength V moves toward the reward probability of {params['reward_prob']:.2f} and keeps "
                        f"fluctuating around it, because every rewarded or unrewarded trial brings a new prediction error.")}


def _rl_sim_td(params):
    from modules.reinforcement_learning.simulations import run_td_learning
    result = run_td_learning(alpha=params["alpha"], gamma=params["gamma"],
                              n_episodes=int(params["n_episodes"]))
    V_hist = result["V_history"]
    n_states = V_hist.shape[1] - 1
    traces = [{"x": result["episodes"], "y": V_hist[:, s], "name": f"V(s{s})"}
              for s in range(n_states)]
    return {"x": result["episodes"], "y": V_hist[:, 0], "traces": traces,
            "caption": f"State value estimates converge over {int(params['n_episodes'])} episodes as the agent learns the structure of the environment."}


def _rl_sim_ac(params):
    from modules.reinforcement_learning.simulations import run_actor_critic
    result = run_actor_critic(alpha_v=params["alpha_v"], alpha_pi=params["alpha_pi"],
                               gamma=params["gamma"])
    policy = result["policy_history"]
    final_p = float(policy[-1]) if len(policy) > 0 else 0.5
    traces = [
        {"x": result["episodes"].tolist(), "y": policy.tolist(),
         "name": "P(move right | state 0)"},
    ]
    return {
        "x": result["episodes"], "y": policy,
        "traces": traces,
        "caption": (
            f"P(correct action) in state 0 rises from ~50% to {final_p*100:.0f}% "
            f"over {len(result['episodes'])} episodes as the actor learns from TD errors."
        ),
    }


def _rl_sim_bandit(params):
    from modules.reinforcement_learning.simulations import run_bandit
    result = run_bandit(n_arms=int(params["n_arms"]), n_trials=int(params["n_trials"]),
                        epsilon=params["epsilon"])
    traces = [
        {"x": result["trials"], "y": result["regret_eps"], "name": "ε-greedy regret"},
        {"x": result["trials"], "y": result["regret_ucb"], "name": "UCB1 regret"},
    ]
    return {"x": result["trials"], "y": result["regret_eps"], "traces": traces,
            "caption": f"Cumulative regret for ε-greedy (ε={params['epsilon']:.2f}) and UCB1 across {int(params['n_trials'])} trials on a {int(params['n_arms'])}-armed bandit."}


# ===========================================================================
# Register all 15 existing models
# ===========================================================================

# ── 1. Perceptron ──────────────────────────────────────────────────────────
register(ModelRecord(
    id="perceptron",
    name="Perceptron",
    family="Neural networks",
    level="intro",
    cogviz_id=None,
    one_line="The simplest neural classifier: a single threshold unit that learns from errors.",
    question_it_answers="Can a single neuron-like unit learn to separate two classes of patterns?",
    everyday_example=(
        "A spam filter that scores each email as 'spam' or 'not spam' based on a weighted sum "
        "of features (word counts, sender, etc.), updating its weights whenever it makes a mistake."
    ),
    params=[
        ParamSpec("lr", "α", "Learning rate", 0.01, 0.5, 0.1, 0.01, "",
                  "How much the weights change after each error.",
                  "Bigger corrections per mistake — the boundary leaves its poor starting position in fewer epochs."),
        ParamSpec("n_epochs", "N", "Epochs", 5, 50, 20, 1, "",
                  "Number of full passes through the training data.",
                  "More training — accuracy generally improves, then plateaus."),
    ],
    simulate=_nn_sim_perceptron,
    x_label="Epoch",
    y_label="Accuracy",
    equation_steps=[
        EquationStep(
            r'\hat{y} = \mathbf{1}[\mathbf{w}^T \mathbf{x} + b \ge 0]',
            'Output is 1 if the weighted sum of inputs plus bias is non-negative, else 0.',
        ),
        EquationStep(
            r'\delta = \alpha (y - \hat{y})',
            'Error signal δ: difference between true label y and prediction ŷ, scaled by α.',
        ),
        EquationStep(
            r'\mathbf{w} \leftarrow \mathbf{w} + \delta \mathbf{x},\quad b \leftarrow b + \delta',
            'Weight update: add δ × input. No change when correct (δ = 0).',
        ),
    ],
    assumptions=[
        "The two classes are linearly separable.",
        "The same learning rate applies throughout training.",
        "On this page training starts from a deliberately poor boundary, so you can watch it improve.",
    ],
    when_not_to_use=[
        "When classes are not linearly separable (e.g., XOR, the 'one or the other but not both' rule; use an MLP).",
        "For probabilistic outputs rather than hard decisions.",
    ],
    check_yourself=[
        {"q": "What does the perceptron convergence theorem guarantee?",
         "a": "If the data are linearly separable, the perceptron algorithm converges in a finite number of updates — it will find a separating hyperplane."},
        {"q": "Why can't a perceptron solve XOR?",
         "a": "XOR is not linearly separable: no single straight line can divide the four XOR inputs into their two classes."},
        {"q": "How does the perceptron update differ from gradient descent on a loss function?",
         "a": "It is not gradient descent on a smooth loss such as squared error. The perceptron rule changes the weights only after a mistake: w ← w + α(y − ŷ)x moves the boundary so that the misclassified example lies closer to, or on, its correct side. This is a step on the perceptron loss, which counts how far misclassified examples lie on the wrong side; correctly classified examples cost nothing and cause no update."},
    ],
    expert=(
        "**Perceptron convergence theorem.**  If data are linearly separable with margin γ and "
        "max ‖x‖ ≤ R, the number of updates is at most (R/γ)².  "
        "The proof constructs a sequence of weight vectors and shows they converge.\n\n"
        "**Relationship to SVM.**  The maximum-margin hyperplane (SVM) is the unique separator "
        "with the largest γ. The perceptron finds *a* separator, not necessarily the largest-margin one."
    ),
    references=[
        {"authors": "Rosenblatt, F.", "year": 1958,
         "title": "The perceptron: A probabilistic model for information storage and organization in the brain",
         "journal": "Psychological Review", "url": ""},
        {"authors": "Minsky, M., & Papert, S.", "year": 1969,
         "title": "Perceptrons: An introduction to computational geometry",
         "journal": "MIT Press", "url": ""},
    ],
    presets=[
        {"label": 'Fast learner', "params": {'lr': 0.3, 'n_epochs': 10}},
        {"label": 'Default', "params": {'lr': 0.1, 'n_epochs': 20}},
        {"label": 'Slow learner', "params": {'lr': 0.01, 'n_epochs': 50}},
    ],
    prerequisites=[],
))

# ── 2. MLP / Backpropagation ───────────────────────────────────────────────
register(ModelRecord(
    id="mlp_backprop",
    name="Multilayer Perceptron (Backpropagation)",
    family="Neural networks",
    level="intermediate",
    cogviz_id=None,
    one_line="A network with hidden layers, trained by error backpropagation, that can solve non-linear problems.",
    question_it_answers="How can a neural network learn arbitrary non-linear input–output mappings?",
    everyday_example=(
        "Recognising handwritten digits: no single weighted sum separates all 10 digits, "
        "but a hidden layer can learn intermediate features (strokes, curves) that make "
        "the final classification linear."
    ),
    params=[
        ParamSpec("lr", "α", "Learning rate", 0.001, 1.0, 0.5, 0.001, "",
                  "Step size for gradient descent.", "Faster learning, but risk of oscillation."),
        ParamSpec("n_epochs", "N", "Epochs", 100, 5000, 2000, 100, "",
                  "Training steps on the XOR dataset.", "More training — loss generally falls further."),
        ParamSpec("hidden", "H", "Hidden units", 2, 16, 4, 1, "",
                  "Number of units in the single hidden layer.",
                  "More capacity — can fit more complex functions, but may overfit small data."),
    ],
    simulate=_nn_sim_mlp,
    x_label="Epoch",
    y_label="MSE Loss",
    equation_steps=[
        EquationStep(
            r'a^{(l)} = f\!\left(W^{(l)} a^{(l-1)} + b^{(l)}\right)',
            'Forward pass: each layer applies a linear transformation then a non-linearity f (sigmoid here).',
        ),
        EquationStep(
            r'\mathcal{L} = \tfrac{1}{2}\sum_i (y_i - \hat{y}_i)^2',
            'The loss the network minimises: half the summed squared error over the N = 4 XOR examples. '
            'The chart plots the mean squared error, (1/N) Σ (y − ŷ)², which is the same loss scaled by 2/N, so both fall together.',
        ),
        EquationStep(
            r"\delta^{(L)} = \frac{\partial \mathcal{L}}{\partial z^{(L)}} = (\hat{y} - y) \cdot f'(z^{(L)})",
            'Output-layer error signal (delta), combining the loss gradient and the activation derivative.',
        ),
        EquationStep(
            r"\delta^{(l)} = (W^{(l+1)})^T \delta^{(l+1)} \cdot f'(z^{(l)})",
            'Backpropagation: errors propagate backward through the chain rule.',
        ),
        EquationStep(
            r'W^{(l)} \leftarrow W^{(l)} - \alpha \cdot \delta^{(l)} (a^{(l-1)})^T',
            'Weight update: subtract the gradient scaled by learning rate α.',
        ),
    ],
    assumptions=[
        "Differentiable activation functions.",
        "Stochastic or batch gradient descent reaches a good local minimum.",
    ],
    when_not_to_use=[
        "When the dataset is too small and regularisation is not applied (high overfitting risk).",
        "For sequence data where recurrence or attention is more natural.",
    ],
    check_yourself=[
        {"q": "Why do we need a non-linear activation function?",
         "a": "Without non-linearity, composing multiple linear transformations is still just one linear transformation. Non-linearity lets the network approximate arbitrary functions (universal approximation)."},
        {"q": "What is the vanishing gradient problem?",
         "a": "In deep networks with sigmoid activations, gradients shrink exponentially with depth: σ'(z) ≤ 0.25, so after many layers the gradient is nearly zero and early layers barely update."},
        {"q": "What does the universal approximation theorem say?",
         "a": "A single hidden layer with enough units can approximate any continuous function on a compact domain to arbitrary precision — but it may need exponentially many units compared to deeper networks."},
    ],
    expert=(
        "**Vanishing gradients.**  ReLU activations (f(x) = max(0,x)) have gradient 1 for x > 0, "
        "avoiding saturation. Combined with batch normalisation and residual connections, "
        "modern deep networks are trained without the vanishing-gradient problem.\n\n"
        "**Biological plausibility.**  Backprop requires weight symmetry (feedback weights equal forward "
        "weights transposed) and global error signals — both biologically implausible. "
        "Alternatives: target propagation, predictive coding (Millidge et al., 2022), "
        "and perturbation learning."
    ),
    references=[
        {"authors": "Rumelhart, D. E., Hinton, G. E., & Williams, R. J.", "year": 1986,
         "title": "Learning representations by back-propagating errors",
         "journal": "Nature", "url": ""},
        {"authors": "Cybenko, G.", "year": 1989,
         "title": "Approximation by superpositions of a sigmoidal function",
         "journal": "Mathematics of Control, Signals and Systems", "url": ""},
    ],
    presets=[
        {"label": 'Small network (H=2)', "params": {'lr': 0.5, 'n_epochs': 2000, 'hidden': 2}},
        {"label": 'Default (H=4)', "params": {'lr': 0.5, 'n_epochs': 2000, 'hidden': 4}},
        {"label": 'Large network (H=16)', "params": {'lr': 0.5, 'n_epochs': 2000, 'hidden': 16}},
    ],
    prerequisites=["perceptron"],
))

# ── 3. Hopfield Network ───────────────────────────────────────────────────
register(ModelRecord(
    id="hopfield_network",
    name="Hopfield Network",
    family="Neural networks",
    level="intermediate",
    cogviz_id=None,
    one_line="A recurrent network that stores patterns as energy minima and retrieves them from noisy cues.",
    question_it_answers=(
        "Given a partial or corrupted version of a stored memory, "
        "can a network complete it to the original?"
    ),
    everyday_example=(
        "You hear a few notes from a song and your brain fills in the rest. "
        "The Hopfield network does the same: it falls into the nearest stored pattern "
        "from any starting state."
    ),
    params=[
        ParamSpec("n_patterns", "P", "Stored patterns", 1, 25, 5, 1, "",
                  "Number of random ±1 patterns stored (each of size 100).",
                  "More patterns stored — retrieval becomes noisier as capacity is approached."),
        ParamSpec("noise", "f", "Noise fraction", 0.0, 0.5, 0.2, 0.05, "",
                  "Fraction of bits flipped in the probe (0 = perfect, 0.5 = random).",
                  "More corruption — harder to retrieve; overlap with stored pattern falls."),
        ParamSpec("n_steps", "T", "Update steps", 5, 50, 20, 5, "",
                  "Number of asynchronous update iterations.",
                  "More steps — the network gets more time to settle into a minimum."),
    ],
    simulate=_nn_sim_hopfield,
    x_label="Update step",
    y_label="Overlap with pattern 0",
    equation_steps=[
        EquationStep(
            r'W_{ij} = \frac{1}{N} \sum_\mu \xi_i^\mu \xi_j^\mu, \quad W_{ii} = 0',
            'Hebbian weight matrix: sum of outer products of stored patterns ξ^μ, normalised by N.',
        ),
        EquationStep(
            r's_i \leftarrow \mathrm{sign}\!\left(\sum_j W_{ij} s_j\right)',
            'Asynchronous update: each unit takes the sign of its net input.',
        ),
        EquationStep(
            r'E = -\tfrac{1}{2} \mathbf{s}^T W \mathbf{s}',
            'Lyapunov energy function: each update reduces E, guaranteeing convergence.',
        ),
        EquationStep(
            r'C \approx 0.14 N',
            'Capacity: the network can store at most ≈0.14N patterns before retrieval fails (about 14 for the N = 100 units here).',
        ),
    ],
    assumptions=[
        "Binary ±1 neurons.",
        "Symmetric weight matrix (guarantees energy decrease on each update).",
        "Patterns are random and uncorrelated.",
    ],
    when_not_to_use=[
        "When more than ~14% of N patterns need to be stored.",
        "For temporal sequences (use a sequence memory model instead).",
    ],
    check_yourself=[
        {"q": "Why does asynchronous updating guarantee convergence but synchronous updating may not?",
         "a": "Asynchronous update of unit i decreases or leaves unchanged the energy E, because the sign update can only move s_i to lower E. With synchronous updates, two units can mutually excite each other and cause cycles."},
        {"q": "What is the overlap m^μ between state s and pattern ξ^μ?",
         "a": "m^μ = (1/N) Σ_i s_i ξ^μ_i — the normalised dot product, ranging from −1 to +1. m = 1 means perfect recall."},
        {"q": "What happens at the capacity limit (~0.14N patterns)?",
         "a": "Retrieval errors proliferate; the network falls into 'spurious attractors' — mixtures of stored patterns that are energy minima but not any single stored pattern."},
    ],
    expert=(
        "**Statistical mechanics interpretation.**  The energy function maps to the Hamiltonian of "
        "an Ising spin glass. The capacity result 0.138N follows from computing the "
        "signal-to-noise ratio of the retrieval order parameter (Amit et al., 1985).\n\n"
        "**Modern Hopfield networks.**  Ramsauer et al. (2020) introduced continuous-valued neurons "
        "and exponential interaction function, achieving exponential storage capacity (∼2^(N/2)). "
        "The update rule is equivalent to the attention mechanism in transformers."
    ),
    references=[
        {"authors": "Hopfield, J. J.", "year": 1982,
         "title": "Neural networks and physical systems with emergent collective computational abilities",
         "journal": "PNAS", "url": ""},
        {"authors": "Ramsauer, H., et al.", "year": 2020,
         "title": "Hopfield networks is all you need",
         "journal": "ICLR 2021", "url": ""},
    ],
    presets=[
        {"label": '1 pattern, low noise', "params": {'n_patterns': 1, 'noise': 0.1, 'n_steps': 20}},
        {"label": 'Default (5 patterns)', "params": {'n_patterns': 5, 'noise': 0.2, 'n_steps': 20}},
        {"label": 'Near capacity (14 p.)', "params": {'n_patterns': 14, 'noise': 0.2, 'n_steps': 20}},
    ],
    prerequisites=["perceptron"],
))

# ── 4. Rate-Coded Network ─────────────────────────────────────────────────
register(ModelRecord(
    id="rate_network",
    name="Rate-Coded Network",
    family="Neural networks",
    level="intermediate",
    cogviz_id=None,
    one_line="A continuous-time network of firing-rate units with recurrent connections.",
    question_it_answers=(
        "How does a population of neurons collectively evolve over time given recurrent connections "
        "and external input?"
    ),
    everyday_example=(
        "Think of a committee where each member's opinion changes based on the weighted sum of "
        "all others' opinions. With positive mutual feedback the committee reaches consensus; "
        "with inhibitory connections it may oscillate."
    ),
    params=[
        ParamSpec("w_ee", "W_EE", "E→E weight", 0.5, 3.0, 1.5, 0.1, "",
                  "Strength of the excitatory connections between the two excitatory units (1 and 2).",
                  "More mutual excitation — units 1 and 2 settle at higher firing rates."),
        ParamSpec("w_ii", "W_II", "Inhibitory weight (neg.)", 0.1, 2.0, 0.8, 0.1, "",
                  "Strength of the connections from the inhibitory units (3 to 5) onto every unit, applied as a negative weight.",
                  "Stronger inhibition — every unit settles at a lower firing rate."),
        ParamSpec("tau", "τ", "Time constant", 5.0, 50.0, 10.0, 1.0, "ms",
                  "Membrane time constant — how fast rates change.",
                  "Slower dynamics — rates reach steady state more gradually."),
        ParamSpec("i_ext", "I", "External input", 0.0, 5.0, 1.0, 0.1, "",
                  "Constant drive applied to unit 1.",
                  "Stronger drive — unit 1 fires more and, through its connections, raises the other units a little."),
    ],
    simulate=_nn_sim_rate,
    x_label="Time (ms)",
    y_label="Firing rate",
    equation_steps=[
        EquationStep(
            r'f(x) = \sigma(x) = \frac{1}{1 + e^{-x}}',
            'Sigmoid gain function: maps total input to firing rate between 0 and 1.',
        ),
        EquationStep(
            r'\tau \frac{dr_i}{dt} = -r_i + f\!\left(\sum_j W_{ij} r_j + I_i^{\text{ext}}\right)',
            'Firing rate r_i evolves toward the sigmoid (step 1) of recurrent input plus external drive.',
        ),
        EquationStep(
            r'\tau \dot{\mathbf{r}} = -\mathbf{r} + \sigma(W \mathbf{r} + \mathbf{I})',
            'Vector form: τ times the derivative equals −r plus the nonlinear recurrent input.',
        ),
    ],
    assumptions=[
        "Firing rates change continuously (rate coding, not individual spikes).",
        "Instantaneous synaptic transmission (no delays).",
    ],
    when_not_to_use=[
        "When spike timing is important (use a spiking model).",
        "When the network is very large (use mean-field theory instead).",
    ],
    check_yourself=[
        {"q": "What is a fixed-point attractor in a rate network?",
         "a": "A state r* where dr/dt = 0: the network settles and stays there. It corresponds to f(Wr* + I) = r*."},
        {"q": "What condition on W leads to oscillations?",
         "a": "Linearise around a fixed point and look at the eigenvalues of the Jacobian, J = (−1 + D W)/τ, where D holds the sigmoid slopes at that point. A complex pair (non-zero imaginary part) means activity spirals around the fixed point, and the imaginary part sets the local frequency. The real part decides what happens: negative means the spiral dies out (a damped oscillation), positive means it grows, and in a sigmoid network saturation can then cap it in a sustained oscillation (a limit cycle). Complex eigenvalues need enough non-symmetric interaction, such as E exciting I while I inhibits E."},
        {"q": "What does the time constant τ control?",
         "a": "How quickly firing rates respond to changes in input or connectivity. Faster τ = quicker dynamics; slower τ = rate changes are sluggish."},
    ],
    expert=(
        "**Wilson-Cowan equations.**  With two populations (E and I) and specific sigmoid gains, "
        "this reduces to the Wilson-Cowan model, which supports fixed points, limit cycles, "
        "and bistability depending on the connectivity parameters.\n\n"
        "**Chaos.**  For large random weight matrices with variance σ_W² > 1/N, "
        "the network exhibits chaotic activity (Sompolinsky et al., 1988). "
        "This regime is relevant to motor cortex during movement generation."
    ),
    references=[
        {"authors": "Dayan, P., & Abbott, L. F.", "year": 2001,
         "title": "Theoretical Neuroscience", "journal": "MIT Press", "url": ""},
        {"authors": "Sompolinsky, H., Crisanti, A., & Sommers, H. J.", "year": 1988,
         "title": "Chaos in random neural networks",
         "journal": "Physical Review Letters", "url": ""},
    ],
    presets=[
        {"label": 'Low E-E', "params": {'w_ee': 0.8, 'w_ii': 0.8, 'tau': 10, 'i_ext': 1}},
        {"label": 'Default', "params": {'w_ee': 1.5, 'w_ii': 0.8, 'tau': 10, 'i_ext': 1}},
        {"label": 'Strong E-E', "params": {'w_ee': 2.5, 'w_ii': 0.8, 'tau': 10, 'i_ext': 1}},
    ],
    prerequisites=["perceptron"],
))

# ── 5. Hodgkin-Huxley ─────────────────────────────────────────────────────
register(ModelRecord(
    id="hodgkin_huxley",
    name="Hodgkin-Huxley Neuron",
    family="Dynamical systems",
    level="advanced",
    cogviz_id=None,
    one_line="The biophysical model of action potential generation via voltage-gated Na and K conductances.",
    question_it_answers="How do ion channels interact to produce the precise waveform of a nerve impulse?",
    everyday_example=(
        "Think of the spike as a wave of falling dominoes — Na channels open first (depolarisation), "
        "then Na channels inactivate and K channels open (repolarisation). "
        "Hodgkin and Huxley measured every rate constant and wrote this down as differential equations."
    ),
    params=[
        ParamSpec("I_ext", "I", "Injected current", 0.0, 20.0, 10.0, 0.5, "µA/cm²",
                  "Current injected into the neuron; above ~6 µA/cm² produces repetitive spikes.",
                  "Faster spike rate — the neuron fires more frequently."),
        ParamSpec("gNa", "g_Na", "Max Na conductance", 50.0, 180.0, 120.0, 5.0, "mS/cm²",
                  "Peak sodium conductance — sets spike amplitude.",
                  "Larger Na spikes — slightly taller action potentials."),
        ParamSpec("gK", "g_K", "Max K conductance", 10.0, 60.0, 36.0, 2.0, "mS/cm²",
                  "Peak potassium conductance — controls repolarisation speed.",
                  "Faster repolarisation and deeper after-hyperpolarisation."),
    ],
    simulate=_ds_sim_hh,
    x_label="Time (ms)",
    y_label="Membrane potential V (mV)",
    equation_steps=[
        EquationStep(
            r'I_{\text{Na}} = g_{\text{Na}} m^3 h (V - E_{\text{Na}})',
            'Na current: conductance g_Na times the fraction of sodium channels that are open (m³h, where m and h are gates between 0 and 1) times the driving force.',
        ),
        EquationStep(
            r'I_{\text{K}} = g_{\text{K}} n^4 (V - E_{\text{K}})',
            'K current: conductance g_K times the opening probability n⁴ times the driving force.',
        ),
        EquationStep(
            r'\frac{dm}{dt} = \alpha_m(V)(1-m) - \beta_m(V)m',
            'Gating variable m (Na activation) obeys first-order kinetics with voltage-dependent rates α, β.',
        ),
        EquationStep(
            r'C_m \frac{dV}{dt} = I_{\text{ext}} - I_{\text{Na}} - I_{\text{K}} - I_L',
            'Capacitance times dV/dt equals total current: external drive minus Na, K, and leak.',
        ),
    ],
    assumptions=[
        "Space-clamped membrane (no axial current).",
        "Temperature 6.3°C (original Squid Giant Axon conditions).",
        "Independent channels (no channel noise).",
    ],
    when_not_to_use=[
        "When computational efficiency matters (use LIF or AdEx instead).",
        "For large network simulations (too many differential equations).",
    ],
    check_yourself=[
        {"q": "What does the gating variable h represent?",
         "a": "Na channel inactivation. h starts at ~0.6 at rest, drops to near 0 during the spike (inactivating Na channels), and recovers during the refractory period."},
        {"q": "Why is there a threshold for spike initiation?",
         "a": "It emerges from the nonlinear interaction of m (fast Na activation) and h (slower Na inactivation). A small perturbation is reversed before m gates open fully; a suprathreshold perturbation triggers a regenerative Na current."},
        {"q": "What limits the maximum firing rate?",
         "a": "The refractory period: h inactivation and n activation take time to recover. Until they do, another spike cannot be initiated."},
    ],
    expert=(
        "**Parameter fitting.**  Hodgkin and Huxley measured α(V) and β(V) for m, h, n from "
        "voltage-clamp experiments on squid giant axon in 1952 (Nobel Prize 1963). "
        "Modern neurons require additional currents (A-type K, persistent Na, Ca, etc.).\n\n"
        "**Bifurcation analysis.**  Varying I_ext traces a bifurcation diagram: "
        "sub-threshold fixed point → limit cycle (Hopf bifurcation ~6 µA/cm²). "
        "SNIC and saddle-node bifurcations also occur in related models."
    ),
    references=[
        {"authors": "Hodgkin, A. L., & Huxley, A. F.", "year": 1952,
         "title": "A quantitative description of membrane current and its application to conduction and excitation in nerve",
         "journal": "Journal of Physiology", "url": ""},
    ],
    presets=[
        {"label": 'Sub-threshold (I=2)', "params": {'I_ext': 2, 'gNa': 120, 'gK': 36}},
        {"label": 'Default (I=10)', "params": {'I_ext': 10, 'gNa': 120, 'gK': 36}},
        {"label": 'High frequency (I=18)', "params": {'I_ext': 18, 'gNa': 120, 'gK': 36}},
    ],
    prerequisites=["rate_network"],
))

# ── 6. Leaky Integrate-and-Fire ───────────────────────────────────────────
register(ModelRecord(
    id="lif_neuron",
    name="Leaky Integrate-and-Fire Neuron",
    family="Dynamical systems",
    level="intro",
    cogviz_id=None,
    one_line="The standard simplified neuron model: integrate input, fire when threshold is reached, reset.",
    question_it_answers="What is the simplest model that captures the input–output relationship of a spiking neuron?",
    everyday_example=(
        "Think of a leaky bucket filling with water (injected current). When it overflows (threshold), "
        "it tips (a spike), empties instantly (reset), and refills."
    ),
    params=[
        ParamSpec("I_ext", "I", "Injected current", 0.0, 50.0, 20.0, 1.0, "pA",
                  "Constant drive; above ~15 pA the neuron fires.",
                  "Higher firing rate — the bucket fills faster."),
        ParamSpec("tau_m", "τ_m", "Membrane time constant", 5.0, 50.0, 20.0, 1.0, "ms",
                  "How quickly the voltage responds; longer = more integration.",
                  "Slower firing rate — the voltage rises more slowly."),
        ParamSpec("V_thresh", "V_θ", "Spike threshold", -65.0, -40.0, -55.0, 1.0, "mV",
                  "Membrane potential that triggers a spike.",
                  "Harder to fire — fewer spikes."),
    ],
    simulate=_ds_sim_lif,
    x_label="Time (ms)",
    y_label="Membrane potential V (mV)",
    equation_steps=[
        EquationStep(
            r'\tau_m \frac{dV}{dt} = -(V - V_{\text{rest}}) + R \cdot I_{\text{ext}}',
            'RC circuit equation (R in GΩ, I in pA, so R×I is in mV): V decays toward rest with time constant τ_m, driven up by current I.',
        ),
        EquationStep(
            r'V \ge V_\theta \Rightarrow \text{spike, then } V \leftarrow V_{\text{reset}}',
            'When V crosses threshold V_θ, record a spike and reset to V_reset (not V_rest).',
        ),
        EquationStep(
            r'f = \frac{1}{\tau_m \ln\!\left(\frac{R I - (V_{\text{reset}} - V_{\text{rest}})}{R I - (V_\theta - V_{\text{rest}})}\right)} \cdot 1000 \text{ Hz}',
            'Steady-state firing rate (Hz): derived from the time to reach threshold starting from V_reset. Returns 0 when RI ≤ V_θ − V_rest (threshold unreachable).',
        ),
    ],
    assumptions=[
        "Constant injected current (no synaptic noise).",
        "Instant spike (no spike waveform, just a marker).",
        "No refractory period beyond the reset.",
    ],
    when_not_to_use=[
        "When adaptation currents or bursting are important (use AdEx or HH).",
        "When dendritic integration or multi-compartment effects matter.",
    ],
    check_yourself=[
        {"q": "What is the rheobase current (minimum current for spiking)?",
         "a": "The current where the steady-state V equals V_thresh: I_rheo = (V_thresh − V_rest) / R."},
        {"q": "What is the inter-spike interval (ISI) for constant input?",
         "a": "ISI = τ_m × ln(RI / (RI − (V_θ − V_rest))). Firing rate = 1/ISI."},
        {"q": "Why is the LIF model 'leaky'?",
         "a": "The −(V−V_rest) term drains charge at a rate proportional to the voltage displacement — analogous to a resistor leaking current to ground."},
    ],
    expert=(
        "**Escape noise and stochastic LIF.**  Adding Gaussian white noise to I_ext gives an "
        "Ornstein-Uhlenbeck process for V. First-passage time to threshold gives an "
        "approximate firing-rate formula with noise-driven rate even below rheobase.\n\n"
        "**Adaptive exponential (AdEx).**  Brette & Gerstner (2005) add a subthreshold adaptation "
        "current and exponential spike initiation. AdEx can reproduce ≥20 electrophysiological "
        "neuron types with 2 extra parameters."
    ),
    references=[
        {"authors": "Lapicque, L.", "year": 1907,
         "title": "Recherches quantitatives sur l'excitation électrique des nerfs traitée comme une polarisation",
         "journal": "Journal de Physiologie et de Pathologie Générale", "url": ""},
        {"authors": "Burkitt, A. N.", "year": 2006,
         "title": "A review of the integrate-and-fire neuron model",
         "journal": "Biological Cybernetics", "url": ""},
    ],
    presets=[
        {"label": 'Sub-threshold (I=10)', "params": {'I_ext': 10, 'tau_m': 20, 'V_thresh': -55}},
        {"label": 'Default (I=20)', "params": {'I_ext': 20, 'tau_m': 20, 'V_thresh': -55}},
        {"label": 'High rate (I=40)', "params": {'I_ext': 40, 'tau_m': 20, 'V_thresh': -55}},
    ],
    prerequisites=[],
))

# ── 7. Wilson-Cowan ───────────────────────────────────────────────────────
register(ModelRecord(
    id="wilson_cowan",
    name="Wilson-Cowan Oscillator",
    family="Dynamical systems",
    level="intermediate",
    cogviz_id=None,
    one_line="A two-population E/I model that generates oscillations, bistability, and limit cycles.",
    question_it_answers=(
        "How do interacting excitatory and inhibitory neural populations produce "
        "collective oscillations and stable activity states?"
    ),
    everyday_example=(
        "Like a thermostat and heater: the excitatory population (heater) drives activity up; "
        "the inhibitory population (thermostat) brings it back down. "
        "With the right gains, they overshoot and produce oscillations."
    ),
    params=[
        ParamSpec("c_ee", "c_EE", "E→E coupling", 0.0, 20.0, 16.0, 0.5, "",
                  "Recurrent excitation strength.",
                  "Stronger self-excitation — larger oscillations; below about 15 the rhythm dies out and activity settles, close to zero by about 12."),
        ParamSpec("c_ei", "c_EI", "E→I coupling", 0.0, 20.0, 15.0, 0.5, "",
                  "How much E drives I.",
                  "More E→I drive — stronger inhibitory feedback holds E lower; a lasting rhythm needs about 12.5 to 17.5, and outside that range activity settles (high below it, low above it)."),
        ParamSpec("c_ie", "c_IE", "I→E coupling", 0.0, 20.0, 12.0, 0.5, "",
                  "How much I suppresses E.",
                  "Stronger inhibition of E — E is held lower; below about 9 the rhythm dies out and E settles at a higher steady level."),
        ParamSpec("c_ii", "c_II", "I→I coupling", 0.0, 20.0, 3.0, 0.5, "",
                  "Recurrent inhibition strength (inhibitory cells inhibiting each other).",
                  "More I self-inhibition — the inhibitory brake weakens; above about 4 the rhythm dies out and E settles at a higher steady level."),
        ParamSpec("I_e", "I_E", "External drive to E", 0.0, 4.0, 1.25, 0.05, "",
                  "External input to the excitatory population.",
                  "Stronger drive — activity rises; a lasting rhythm starts at about 1.1, and from about 2 it becomes a damped oscillation that dies out at a higher steady level."),
    ],
    simulate=_ds_sim_wc,
    x_label="Time (ms)",
    y_label="Population activity",
    equation_steps=[
        EquationStep(
            r'S(x) = \frac{1}{1 + e^{-a(x-\theta)}} - \frac{1}{1 + e^{a\theta}}',
            'Sigmoid response function with a threshold θ and a slope a, shifted so that S(0) = 0: '
            'a population is nearly silent until its input passes the threshold. '
            'Here a = 1.3, θ = 4 for E and a = 2, θ = 3.7 for I.',
        ),
        EquationStep(
            r'\tau_E \frac{dE}{dt} = -E + (k_E - E)\, S_E(c_{EE} E - c_{IE} I + I_E)',
            'E population: decays, and is driven by recurrent excitation minus inhibition plus external drive, passed through S from step 1. '
            'The factor (k_E − E) means cells that just fired cannot fire again at once (k_E is the largest value of S).',
        ),
        EquationStep(
            r'\tau_I \frac{dI}{dt} = -I + (k_I - I)\, S_I(c_{EI} E - c_{II} I)',
            'I population: decays, and is driven by E excitation minus its own self-inhibition. Both time constants are 10 ms.',
        ),
    ],
    assumptions=[
        "Mean-field: each population is homogeneous.",
        "Instantaneous synaptic transmission.",
        "Sigmoidal population response with a firing threshold, and a refractory factor (k − E).",
        "Integrated with small 0.05 ms steps, so oscillations come from the equations, not the step size.",
    ],
    when_not_to_use=[
        "When individual neuron variability or heterogeneity matters.",
        "When more than two populations are needed.",
    ],
    check_yourself=[
        {"q": "What type of bifurcation typically generates oscillations in a Wilson-Cowan network?",
         "a": "A Hopf bifurcation: a stable fixed point becomes unstable and a limit cycle appears as a parameter (e.g., I_e) crosses a critical value."},
        {"q": "How would you use nullclines to find the fixed points?",
         "a": "Set dE/dt = 0 and dI/dt = 0 separately; these give two curves in the E-I phase plane. Fixed points are where the nullclines intersect."},
        {"q": "What is meant by 'bistability' in a Wilson-Cowan network?",
         "a": "Two stable fixed points exist simultaneously (a low-activity and a high-activity state). The system rests in one or the other depending on initial conditions or transient inputs."},
    ],
    expert=(
        "**Phase-plane analysis.**  Plot E and I nullclines; count intersections (1 = monostable, "
        "3 = bistable with saddle point). Stability of each fixed point follows from the eigenvalues "
        "of the Jacobian evaluated at that point.\n\n"
        "**Neural mass models.**  WC is the simplest neural mass model. Extensions include the "
        "Jansen-Rit model (3 populations, generates EEG-like alpha oscillations) and the "
        "Deco et al. mean-field model for large-scale brain dynamics."
    ),
    references=[
        {"authors": "Wilson, H. R., & Cowan, J. D.", "year": 1972,
         "title": "Excitatory and inhibitory interactions in localized populations of model neurons",
         "journal": "Biophysical Journal", "url": ""},
    ],
    presets=[
        {"label": 'Fixed point (low drive)', "params": {'c_ee': 16, 'c_ei': 15, 'c_ie': 12, 'c_ii': 3, 'I_e': 1.0}},
        {"label": 'Default (oscillation)', "params": {'c_ee': 16, 'c_ei': 15, 'c_ie': 12, 'c_ii': 3, 'I_e': 1.25}},
        {"label": 'High drive (settles)', "params": {'c_ee': 16, 'c_ei': 15, 'c_ie': 12, 'c_ii': 3, 'I_e': 3.0}},
    ],
    prerequisites=["lif_neuron"],
))

# ── 8. Gaussian Bayesian Inference ────────────────────────────────────────
register(ModelRecord(
    id="gaussian_inference",
    name="Gaussian Bayesian Inference",
    family="Bayesian models",
    level="intro",
    cogviz_id=None,
    one_line="Combining a Gaussian prior with a Gaussian likelihood gives a Gaussian posterior.",
    question_it_answers=(
        "Given a prior belief about a stimulus and a noisy observation, "
        "what is the optimal estimate?"
    ),
    everyday_example=(
        "You expect the temperature to be about 20°C (prior). "
        "A thermometer reading of 23°C gives you new information (likelihood). "
        "Your final estimate (posterior) is between the two, weighted by how reliable each is."
    ),
    params=[
        ParamSpec("prior_mean", "μ_0", "Prior mean", -5.0, 5.0, 0.0, 0.1, "",
                  "Your best guess before seeing any data.", "Posterior shifts toward higher values."),
        ParamSpec("prior_std", "σ_0", "Prior std", 0.2, 5.0, 2.0, 0.1, "",
                  "How certain you are before seeing data; larger = less certain.",
                  "Posterior is pulled more strongly by the data."),
        ParamSpec("lik_std", "σ_L", "Likelihood std", 0.2, 5.0, 1.0, 0.1, "",
                  "Noise in the observation; larger = less informative data.",
                  "Posterior is pulled less strongly by the data — the prior dominates."),
        ParamSpec("obs", "x", "Observation", -5.0, 8.0, 3.0, 0.1, "",
                  "The single observed data point.",
                  "Posterior moves toward the observation."),
    ],
    simulate=_bay_sim_gaussian,
    x_label="Stimulus value",
    y_label="Probability density",
    equation_steps=[
        EquationStep(
            r'P(s | x) \propto P(x | s) \cdot P(s)',
            "Bayes' rule: posterior ∝ likelihood × prior.",
        ),
        EquationStep(
            r'\sigma^2_{\text{post}} = \frac{1}{1/\sigma^2_0 + 1/\sigma^2_L}',
            'Posterior variance: the inverse of the sum of the prior and likelihood precisions. Always narrower than either alone.',
        ),
        EquationStep(
            r'\mu_{\text{post}} = \sigma^2_{\text{post}} \left(\frac{\mu_0}{\sigma^2_0} + \frac{x}{\sigma^2_L}\right)',
            'Posterior mean: precision-weighted average of prior mean and observation.',
        ),
    ],
    assumptions=[
        "Both prior and likelihood are Gaussian.",
        "Single observation (extend by repeated updates for multiple observations).",
    ],
    when_not_to_use=[
        "When the prior or likelihood is non-Gaussian (use variational inference, MCMC, or particle filtering).",
        "When outliers are present (Gaussian has thin tails).",
    ],
    check_yourself=[
        {"q": "If the prior and likelihood have equal variance σ², where is the posterior mean?",
         "a": "Exactly halfway between μ_0 and x: (μ_0 + x)/2."},
        {"q": "What happens to the posterior when σ_L → 0 (infinitely precise observation)?",
         "a": "The posterior collapses onto the observation x — the prior is overwhelmed by perfect data."},
        {"q": "What is 'precision' and why is it used here?",
         "a": "Precision = 1/σ² (inverse variance). It is natural because precisions add: 1/σ²_post = 1/σ²_0 + 1/σ²_L."},
    ],
    expert=(
        "**Kalman filter.**  Sequential Gaussian updates with a process noise term that inflates "
        "the prior variance between observations. The posterior update rule is identical to the "
        "single-step formula above, applied recursively.\n\n"
        "**Cue combination.**  In multisensory integration (e.g., visual-haptic size), "
        "the optimal combination is the precision-weighted average. "
        "Ernst & Banks (2002) showed humans achieve near-optimal cue combination in visual-haptic perception."
    ),
    references=[
        {"authors": "Knill, D. C., & Pouget, A.", "year": 2004,
         "title": "The Bayesian brain: the role of uncertainty in neural coding and computation",
         "journal": "Trends in Neurosciences", "url": ""},
    ],
    presets=[
        {"label": 'Wide prior', "params": {'prior_mean': 0, 'prior_std': 4, 'lik_std': 1, 'obs': 3}},
        {"label": 'Default', "params": {'prior_mean': 0, 'prior_std': 2, 'lik_std': 1, 'obs': 3}},
        {"label": 'Noisy sensor', "params": {'prior_mean': 0, 'prior_std': 2, 'lik_std': 4, 'obs': 3}},
    ],
    prerequisites=[],
))

# ── 9. Kalman Filter ──────────────────────────────────────────────────────
register(ModelRecord(
    id="kalman_filter",
    name="Kalman Filter",
    family="Bayesian models",
    level="intermediate",
    cogviz_id=None,
    one_line="Optimal recursive estimator for a hidden state evolving under Gaussian noise.",
    question_it_answers=(
        "Given noisy observations of a smoothly changing quantity, "
        "what is the best estimate at each time step?"
    ),
    everyday_example=(
        "A GPS navigator combines satellite readings (noisy observations) with knowledge of "
        "how fast and in what direction you are moving (process model) to estimate your true position."
    ),
    params=[
        ParamSpec("Q", "Q", "Process noise", 0.01, 5.0, 0.5, 0.01, "",
                  "Variance of the random step the hidden signal takes each time step. On this page it changes both the world "
                  "(how much the true signal wanders) and the filter (how much it assumes the signal wanders).",
                  "More process noise — the true signal wanders more and the filter trusts observations more (K rises)."),
        ParamSpec("R", "R", "Observation noise", 0.1, 10.0, 2.0, 0.1, "",
                  "Variance of the measurement noise.",
                  "More observation noise — the filter trusts the prior more (K falls)."),
    ],
    simulate=_bay_sim_kalman,
    x_label="Time step",
    y_label="Signal value",
    equation_steps=[
        EquationStep(
            r'P_{t|t-1} = P_{t-1|t-1} + Q',
            'Predict step: prior variance grows by process noise Q (we become less certain).',
        ),
        EquationStep(
            r'K_t = \frac{P_{t|t-1}}{P_{t|t-1} + R}',
            'Kalman gain: fraction of the prediction error assigned to the state update. High K = trust the observation; low K = trust the prior.',
        ),
        EquationStep(
            r'\hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t (y_t - \hat{x}_{t|t-1})',
            'Update step: shift the estimate toward the observation by K times the innovation.',
        ),
        EquationStep(
            r'P_{t|t} = (1 - K_t) P_{t|t-1}',
            'Posterior variance: shrinks after incorporating the observation.',
        ),
    ],
    assumptions=[
        "The hidden signal is a random walk (each step adds Gaussian noise of variance Q), exactly as the filter assumes.",
        "Linear state transition and observation model.",
        "Gaussian process and observation noise.",
        "Known Q and R (noise covariances).",
    ],
    when_not_to_use=[
        "When the state transition or observation model is non-linear (use Extended or Unscented Kalman, or particle filter).",
        "When noise is non-Gaussian.",
    ],
    check_yourself=[
        {"q": "What does the Kalman gain K = 1 mean?",
         "a": "Fully trust the observation and ignore the prior. Occurs when R → 0 (perfect sensor)."},
        {"q": "In steady state, what determines the Kalman gain?",
          "a": "K_∞ = (−Q + √(Q² + 4QR)) / (2R). At Q = R = 1 this gives K_∞ ≈ 0.618. It balances how rapidly the state changes (Q) against how noisy observations are (R)."},
        {"q": "How does the Kalman filter relate to Bayesian inference?",
         "a": "It is exactly Bayes' rule applied to a linear-Gaussian dynamical system. The predict step inflates the prior; the update step sharpens it with the new observation."},
    ],
    expert=(
        "**Optimal learning rate.**  At steady state the Kalman gain K_∞ is the optimal (Bayes-optimal) "
        "learning rate for a linear tracking task. It is a prediction of motor adaptation and "
        "smooth-pursuit experiments (Körding & Wolpert, 2004).\n\n"
        "**Extended Kalman Filter (EKF).**  Linearise the non-linear state and observation functions "
        "about the current estimate, then apply the standard Kalman equations. First-order approximation "
        "adequate for mildly non-linear problems."
    ),
    references=[
        {"authors": "Kalman, R. E.", "year": 1960,
         "title": "A new approach to linear filtering and prediction problems",
         "journal": "Journal of Basic Engineering", "url": ""},
        {"authors": "Körding, K. P., & Wolpert, D. M.", "year": 2004,
         "title": "Bayesian integration in sensorimotor learning",
         "journal": "Nature", "url": ""},
    ],
    presets=[
        {"label": 'Stable signal (Q=0.1)', "params": {'Q': 0.1, 'R': 2}},
        {"label": 'Default', "params": {'Q': 0.5, 'R': 2}},
        {"label": 'Very noisy obs.', "params": {'Q': 0.5, 'R': 8}},
    ],
    prerequisites=["gaussian_inference"],
))

# ── 10. Predictive Coding ─────────────────────────────────────────────────
register(ModelRecord(
    id="predictive_coding",
    name="Predictive Coding",
    family="Bayesian models",
    level="intermediate",
    cogviz_id=None,
    one_line="Hierarchical inference by minimising prediction error across cortical layers.",
    question_it_answers=(
        "How could the brain perform Bayesian inference about the causes of sensory inputs "
        "without transmitting raw data up the hierarchy?"
    ),
    everyday_example=(
        "When you read a word with a letter missing, your brain predicts the missing letter "
        "from context (top-down) and only sends up a signal if something is surprising. "
        "This is predictive coding: predictions flow down; errors flow up."
    ),
    params=[
        ParamSpec("alpha_pred", "α_pred", "Prediction update rate", 0.01, 0.5, 0.1, 0.01, "",
                  "How fast the level-2 prediction moves toward the level-1 representation.",
                  "Top-down predictions catch up faster, so they hold the representation back less."),
        ParamSpec("alpha_err", "α_err", "Error update rate", 0.1, 0.6, 0.3, 0.05, "",
                  "How strongly the two prediction errors (from the input and from the prediction) update the level-1 representation.",
                  "The representation reacts faster to both errors."),
    ],
    simulate=_bay_sim_pred_coding,
    x_label="Time step",
    y_label="Signal value",
    equation_steps=[
        EquationStep(
            r'e_s = s - r, \qquad e = r - \hat{r}',
            'Two prediction errors: e_s is how far the level-1 representation r is from the sensory input s (bottom-up); '
            'e is how far r is from the level-2 prediction r̂ (top-down).',
        ),
        EquationStep(
            r'r \leftarrow r + \alpha_{\text{err}} \cdot (e_s - e)',
            'Level 1 is pushed toward the input by e_s and pulled back toward the prediction by e. '
            'This is the feedback loop: the top-down prediction shapes the representation.',
        ),
        EquationStep(
            r'\hat{r} \leftarrow \hat{r} + \alpha_{\text{pred}} \cdot e',
            'Level 2 moves its prediction toward the representation. Both updates are gradient steps that shrink '
            'the total squared error (e_s² + e²)/2; when both errors reach zero, r = r̂ = s.',
        ),
    ],
    assumptions=[
        "Two-level hierarchy (can be extended).",
        "Linear predictions and updates (equivalent to Gaussian beliefs with equal precision at both levels).",
        "No noise: the input is a clean step signal, so every run is the same.",
        "Error update rate is kept at 0.6 or below, where this loop is stable.",
    ],
    when_not_to_use=[
        "When a full generative model with non-linear latent structure is needed.",
        "For complex multi-layer hierarchies (use deep predictive coding architectures).",
    ],
    check_yourself=[
        {"q": "What do superficial pyramidal cells transmit in Rao & Ballard's model?",
         "a": "Prediction errors — bottom-up signals reporting the difference between actual input and top-down prediction."},
        {"q": "What do deep pyramidal cells transmit?",
         "a": "Predictions — top-down signals providing the expectation from higher levels."},
        {"q": "How is predictive coding related to the free-energy principle?",
         "a": "Predictive coding minimises prediction error, which under a Gaussian model is equivalent to minimising variational free energy (a bound on surprise). It is a computational implementation of Friston's free-energy principle."},
    ],
    expert=(
        "**Free energy.**  Friston (2010) generalises predictive coding to arbitrary non-linear "
        "generative models using variational inference: "
        "F = KL[Q(z|x) || P(z)] − E_Q[log P(x|z)], "
        "where the second term is the expected log-likelihood (accuracy) under the approximate posterior Q, "
        "and Q is the brain's approximate posterior. "
        "Minimising F over model parameters and representations unifies perception, action, and learning.\n\n"
        "**Precision weighting.**  Attention in predictive coding is modelled as precision weighting "
        "of prediction errors: multiplying e by an estimated precision (1/σ²) before updating. "
        "This links to cholinergic modulation of sensory cortex."
    ),
    references=[
        {"authors": "Rao, R. P. N., & Ballard, D. H.", "year": 1999,
         "title": "Predictive coding in the visual cortex",
         "journal": "Nature Neuroscience", "url": ""},
        {"authors": "Friston, K. J.", "year": 2010,
         "title": "The free-energy principle: a unified brain theory?",
         "journal": "Nature Reviews Neuroscience", "url": ""},
    ],
    presets=[
        {"label": 'Slow updates', "params": {'alpha_pred': 0.02, 'alpha_err': 0.15}},
        {"label": 'Default', "params": {'alpha_pred': 0.1, 'alpha_err': 0.3}},
        {"label": 'Fast updates', "params": {'alpha_pred': 0.3, 'alpha_err': 0.6}},
    ],
    prerequisites=["gaussian_inference"],
))

# ── 11. Discrete Belief Updating ─────────────────────────────────────────
register(ModelRecord(
    id="belief_updating",
    name="Discrete Belief Updating",
    family="Bayesian models",
    level="intro",
    cogviz_id=None,
    one_line="Sequential Bayesian inference over a discrete set of hidden states.",
    question_it_answers=(
        "Given a sequence of binary observations, how should beliefs over discrete "
        "hidden states be updated trial by trial?"
    ),
    everyday_example=(
        "Imagine three vending machines: one rarely rewards, one half the time, one often. "
        "After a few wins, you start believing you're at the high-reward machine. "
        "Discrete belief updating formalises exactly this inference."
    ),
    params=[
        ParamSpec("n_obs", "N", "Observations", 5, 40, 20, 1, "",
                  "Number of binary observations to generate.", "More data — beliefs sharpen."),
        ParamSpec("true_state", "s*", "True state (0/1/2)", 0, 2, 2, 1, "",
                  "Which of the 3 states generates the observations.", "Observations come from state s*."),
    ],
    simulate=_bay_sim_belief,
    x_label="Observation",
    y_label="Belief probability",
    equation_steps=[
        EquationStep(
            r"b_t(s) = \frac{P(o_t | s) \cdot b_{t-1}(s)}{\sum_{s'} P(o_t | s') b_{t-1}(s')}",
            "Bayes' rule for categorical states: multiply prior belief by likelihood, then normalise.",
        ),
        EquationStep(
            r'P(\text{reward} | s) = \{0.1, 0.5, 0.9\}',
            'Likelihood: probability of a reward given each of the three states.',
        ),
    ],
    assumptions=[
        "States are fixed (no hidden Markov transitions).",
        "Observations are independent given the state.",
        "Exact Bayesian update (no approximation).",
    ],
    when_not_to_use=[
        "When states change over time (use an HMM filter instead).",
        "When the number of states is very large (use continuous latent variables).",
    ],
    check_yourself=[
        {"q": "With uniform prior and two rewarded observations in a row, which state has the highest belief?",
         "a": "State 2 (p_reward = 0.9) — repeated rewards are most likely under the high-reward state."},
        {"q": "What happens to beliefs when a non-reward is observed after high reward belief?",
         "a": "The belief in the high-reward state falls (since P(no reward | s=2) = 0.1 is low); the mid and low states gain probability."},
        {"q": "What is the relationship between this update rule and the Rescorla-Wagner model?",
         "a": "Both update an estimate based on a prediction error. The Bayesian update is exact (multiplicative); RW is an approximation (additive) that works well under low learning rates."},
    ],
    expert=(
        "**Hidden Markov Model extension.**  Add a transition matrix T(s'|s) to the update: "
        "b_t(s') = Σ_s T(s'|s) b_{t-1}(s), then multiply by the likelihood and normalise. "
        "This is the HMM forward algorithm.\n\n"
        "**Particle filter.**  For large state spaces or non-linear dynamics, represent the belief "
        "with a set of weighted particles."
    ),
    references=[
        {"authors": "Dayan, P., & Abbott, L. F.", "year": 2001,
         "title": "Theoretical Neuroscience", "journal": "MIT Press", "url": ""},
    ],
    presets=[
        {"label": 'Few trials (N=8)', "params": {'n_obs': 8, 'true_state': 2}},
        {"label": 'Default (N=20)', "params": {'n_obs': 20, 'true_state': 2}},
        {"label": 'Many trials (N=40)', "params": {'n_obs': 40, 'true_state': 2}},
    ],
    prerequisites=["gaussian_inference"],
))

# ── 12. Rescorla-Wagner ───────────────────────────────────────────────────
register(ModelRecord(
    id="rescorla_wagner_sim",
    name="Rescorla-Wagner (Simulation)",
    family="Reinforcement learning",
    level="intro",
    cogviz_id=None,
    one_line="Trial-by-trial simulation of associative learning driven by reward prediction error.",
    question_it_answers="How does associative strength evolve across stochastic conditioning trials?",
    everyday_example=(
        "A dog learning to expect food at the sound of a bell: each rewarded trial increases "
        "V a little; each unrewarded trial decreases it. The curve shows how V tracks the "
        "true reward probability."
    ),
    params=[
        ParamSpec("alpha", "α", "Learning rate", 0.01, 0.5, 0.1, 0.01, "",
                  "Fraction of prediction error absorbed per trial.", "V converges faster."),
        ParamSpec("n_trials", "N", "Trials", 20, 200, 80, 10, "",
                  "Number of conditioning trials.",
                  "More trials — you see the long run: with a fixed learning rate V keeps fluctuating around the reward probability."),
        ParamSpec("reward_prob", "p", "Reward probability", 0.1, 1.0, 0.7, 0.05, "",
                  "Probability of reward on each trial.", "V asymptotes toward p."),
    ],
    simulate=_rl_sim_rw,
    x_label="Trial",
    y_label="Associative strength V",
    equation_steps=[
        EquationStep(
            r'\delta_t = r_t - V_t',
            'Prediction error δ: reward minus current expectation.',
        ),
        EquationStep(
            r'V_{t+1} = V_t + \alpha \delta_t',
            'Update: add α × prediction error to V.',
        ),
    ],
    assumptions=[
        "A single conditioned stimulus (CS, the cue that predicts the outcome); no cue competition.",
        "Reward is binary (0 or 1).",
        "Constant learning rate α.",
    ],
    when_not_to_use=[
        "For multi-cue paradigms (blocking, overshadowing) — use the multi-CS version.",
        "For temporal credit assignment — use TD learning.",
    ],
    check_yourself=[
        {"q": "To what value does V converge with large α?", "a": "To the reward probability p (in expectation), as the prediction error approaches 0."},
        {"q": "What is the prediction error on an unrewarded trial when V = 0.7?", "a": "δ = 0 − 0.7 = −0.7. V decreases."},
        {"q": "What would extinction look like in this model?", "a": "If reward_prob drops to 0 partway through, V declines from its acquired level back toward 0 (the prediction error is negative on every trial)."},
    ],
    expert=(
        "See the CogViz 'rescorla_wagner' model (closed-form curve) for the analytical version. "
        "This simulation allows stochastic rewards and partial reinforcement (reward on only some trials). "
        "It does not switch reward off partway through, so extinction is not simulated here."
    ),
    references=[
        {"authors": "Rescorla, R. A., & Wagner, A. R.", "year": 1972,
         "title": "A theory of Pavlovian conditioning",
         "journal": "Classical Conditioning II", "url": ""},
    ],
    presets=[
        {"label": 'Low reward prob. (p=0.3)', "params": {'alpha': 0.1, 'n_trials': 80, 'reward_prob': 0.3}},
        {"label": 'Default (p=0.7)', "params": {'alpha': 0.1, 'n_trials': 80, 'reward_prob': 0.7}},
        {"label": 'Partial reinforcement (p=0.5)', "params": {'alpha': 0.1, 'n_trials': 80, 'reward_prob': 0.5}},
    ],
    prerequisites=["rescorla_wagner"],
))

# ── 13. TD Learning ───────────────────────────────────────────────────────
register(ModelRecord(
    id="td_learning",
    name="TD(0) Learning",
    family="Reinforcement learning",
    level="intermediate",
    cogviz_id=None,
    one_line="Bootstrapped value learning: update V(s) toward the value of the next state.",
    question_it_answers=(
        "How can an agent learn to predict long-term cumulative reward "
        "from sequences of states without waiting until the end of an episode?"
    ),
    everyday_example=(
        "A chess player evaluates the board position right now (V(s)) instead of waiting to see "
        "who wins. After each move they update their evaluation using the new board position — "
        "bootstrapping from their own future estimate."
    ),
    params=[
        ParamSpec("alpha", "α", "Learning rate", 0.01, 0.5, 0.1, 0.01, "",
                  "Size of each value update step.", "Faster convergence, but noisier."),
        ParamSpec("gamma", "γ", "Discount factor", 0.5, 1.0, 0.9, 0.05, "",
                  "How much future rewards are worth relative to immediate ones.",
                  "Future rewards are weighted more highly — V increases across all states."),
        ParamSpec("n_episodes", "N", "Episodes", 10, 500, 200, 10, "",
                  "Number of training episodes on the 5-state chain.", "More learning — V converges closer to the true values."),
    ],
    simulate=_rl_sim_td,
    x_label="Episode",
    y_label="V(s)",
    equation_steps=[
        EquationStep(
            r'\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)',
            'TD error: reward plus discounted next-state value minus current-state value.',
        ),
        EquationStep(
            r'V(s_t) \leftarrow V(s_t) + \alpha \delta_t',
            "Update: add α × TD error to the current state's value.",
        ),
        EquationStep(
            r'V^*(s) = \gamma^{T-1-s} \quad \text{(analytic for chain)}',
            'True value for the deterministic 5-state chain: T = 4 is the index of the goal state and s is the current state. The reward of 1 arrives on the step into the goal, so the state next to the goal (s = 3) is worth 1 and each state further back is worth γ times the next: γ^(T−1−s).',
        ),
    ],
    assumptions=[
        "Tabular: one value per state.",
        "Deterministic transitions (chain environment here).",
        "Constant α and γ.",
    ],
    when_not_to_use=[
        "For large/continuous state spaces (use function approximation, e.g., DQN).",
        "When you need to learn a policy, not just a value function (use actor-critic or Q-learning).",
    ],
    check_yourself=[
        {"q": "What is 'bootstrapping' in TD learning?", "a": "Using the current estimate V(s_{t+1}) as the target, before it has converged. This is different from Monte Carlo methods which wait for the actual return."},
        {"q": "What does γ = 1 mean?", "a": "No discounting: future rewards are worth as much as immediate ones. V(s) = expected total undiscounted return."},
        {"q": "How does TD differ from Monte Carlo prediction?", "a": "Monte Carlo waits until the end of the episode to compute the return; TD updates at every step using bootstrapped estimates. TD has lower variance but higher bias (before convergence)."},
    ],
    expert=(
        "**TD(λ).**  Eligibility traces allow credit to propagate backward in time over multiple steps. "
        "λ = 0 is TD(0); λ = 1 recovers Monte Carlo. Intermediate λ trades off bias and variance.\n\n"
        "**Neural substrate.**  Dopamine neurons in the basal ganglia encode the TD error δ_t "
        "(Schultz et al., 1997). Their activity shifts from the onset of the reward itself (the unconditioned stimulus, US) at the start of learning to "
        "the onset of the cue (the conditioned stimulus, CS) (once the CS fully predicts reward)."
    ),
    references=[
        {"authors": "Sutton, R. S.", "year": 1988,
         "title": "Learning to predict by the methods of temporal differences",
         "journal": "Machine Learning", "url": ""},
        {"authors": "Schultz, W., Dayan, P., & Montague, P. R.", "year": 1997,
         "title": "A neural substrate of prediction and reward",
         "journal": "Science", "url": ""},
    ],
    presets=[
        {"label": 'Low discount (γ=0.6)', "params": {'alpha': 0.1, 'gamma': 0.6, 'n_episodes': 200}},
        {"label": 'Default (γ=0.9)', "params": {'alpha': 0.1, 'gamma': 0.9, 'n_episodes': 200}},
        {"label": 'No discount (γ=1.0)', "params": {'alpha': 0.1, 'gamma': 1.0, 'n_episodes': 200}},
    ],
    prerequisites=["rescorla_wagner_sim"],
))

# ── 14. Actor-Critic ──────────────────────────────────────────────────────
register(ModelRecord(
    id="actor_critic",
    name="Actor-Critic",
    family="Reinforcement learning",
    level="intermediate",
    cogviz_id=None,
    one_line="Separates value estimation (critic) from policy improvement (actor) using the TD error.",
    question_it_answers=(
        "How can an agent learn both what states are valuable (critic) and "
        "what to do in those states (actor) simultaneously?"
    ),
    everyday_example=(
        "A basketball coach (critic) gives a player (actor) feedback after each move. "
        "The player adjusts their strategy; the coach updates their evaluation of outcomes. "
        "Both improve together."
    ),
    params=[
        ParamSpec("alpha_v", "α_V", "Critic learning rate", 0.01, 0.5, 0.1, 0.01, "",
                  "How fast the value function (critic) updates.", "Faster V convergence."),
        ParamSpec("alpha_pi", "α_π", "Actor learning rate", 0.001, 0.2, 0.05, 0.001, "",
                  "How fast the policy preferences (actor) update from TD errors.",
                  "Policy preferences update more aggressively; in environments with real choices this speeds learning but can overshoot."),
        ParamSpec("gamma", "γ", "Discount factor", 0.5, 1.0, 0.9, 0.05, "",
                  "Future reward discounting.", "Higher value estimates across the state space."),
    ],
    simulate=_rl_sim_ac,
    x_label="Episode",
    y_label="P(correct action | state 0)",
    equation_steps=[
        EquationStep(
            r'\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)',
            'TD error (same as TD(0)).',
        ),
        EquationStep(
            r'V(s_t) \leftarrow V(s_t) + \alpha_V \delta_t',
            'Critic update.',
        ),
        EquationStep(
            r'\pi(a | s) = \text{softmax}(\theta(s, \cdot))',
            'Policy: softmax over action preferences θ. The chart shows P(move right | state 0), which starts near 0.5 and rises as the actor learns.',
        ),
        EquationStep(
            r'\theta(s_t, a_t) \leftarrow \theta(s_t, a_t) + \alpha_\pi \delta_t',
            'Actor update: preference for the chosen action rises when the outcome beat expectations (δ > 0) and falls when it disappointed (δ < 0). A larger α_π speeds this up.',
        ),
    ],
    assumptions=["Tabular representations.", "Deterministic environment (chain)."],
    when_not_to_use=[
        "For large action spaces (continuous: use PPO, SAC, or DDPG).",
        "When a simple value function is sufficient without a separate policy.",
    ],
    check_yourself=[
        {"q": "What is the biological analogue of the actor and critic?",
         "a": "The critic maps to dopaminergic VTA/SNc neurons (TD error signal); the actor maps to striatal output pathways (direct/indirect routes selecting actions)."},
        {"q": "Why does the TD error serve as a training signal for both actor and critic?",
         "a": "It indicates whether the outcome was better (δ > 0) or worse (δ < 0) than expected. Both the value function and the policy should shift toward states and actions that produced positive surprises."},
        {"q": "What is the advantage of separating actor and critic over pure value-based methods?",
         "a": "The actor can represent a stochastic policy directly, enabling continuous action spaces, and can learn without enumerating all Q values. The critic provides a lower-variance baseline for the actor's gradient."},
    ],
    expert=(
        "**Advantage function.**  A(s,a) = Q(s,a) − V(s) is the TD error generalised to full returns. "
        "Using A instead of Q as the actor signal reduces variance (a technique used in A3C, PPO).\n\n"
        "**Striatal actor-critic.**  The dorsal striatum (caudate/putamen) corresponds to the actor; "
        "the ventral striatum (nucleus accumbens) to the critic. Human fMRI evidence dissociates the two "
        "(O'Doherty et al., 2004, instrumental conditioning, Science)."
    ),
    references=[
        {"authors": "Sutton, R. S., & Barto, A. G.", "year": 2018,
         "title": "Reinforcement Learning: An Introduction (2nd ed.)",
         "journal": "MIT Press", "url": "http://incompleteideas.net/book/the-book-2nd.html"},
        {"authors": "O'Doherty, J. P., et al.", "year": 2004,
         "title": "Dissociable roles of ventral and dorsal striatum in instrumental conditioning",
         "journal": "Science", "url": ""},
    ],
    presets=[
        {"label": 'Slow actor', "params": {'alpha_v': 0.1, 'alpha_pi': 0.005, 'gamma': 0.9}},
        {"label": 'Default', "params": {'alpha_v': 0.1, 'alpha_pi': 0.05, 'gamma': 0.9}},
        {"label": 'Fast actor', "params": {'alpha_v': 0.1, 'alpha_pi': 0.15, 'gamma': 0.9}},
    ],
    prerequisites=["td_learning"],
))

# ── 15. Multi-Armed Bandit ────────────────────────────────────────────────
register(ModelRecord(
    id="multi_armed_bandit",
    name="Multi-Armed Bandit",
    family="Reinforcement learning",
    level="intro",
    cogviz_id=None,
    one_line="The core explore-exploit dilemma: balance trying new options with repeating known good ones.",
    question_it_answers=(
        "With K arms of unknown reward probability, which arm should be pulled at each trial "
        "to maximise total reward?"
    ),
    everyday_example=(
        "Choosing a restaurant in a new city: you know one good one but want to try others in case "
        "they are better. ε-greedy tries a random option 10% of the time; "
        "UCB1 tracks uncertainty and prioritises under-explored options."
    ),
    params=[
        ParamSpec("epsilon", "ε", "Exploration rate", 0.0, 0.5, 0.1, 0.01, "",
                  "Probability of choosing a random arm (ε-greedy).", "More exploration: after the warm-up more pulls go to random arms, so regret keeps growing faster over the run."),
        ParamSpec("n_arms", "K", "Number of arms", 2, 10, 5, 1, "",
                  "Number of bandit arms (reward probabilities linearly spaced 0.1–0.9).", "More arms — harder problem, more regret for ε-greedy."),
        ParamSpec("n_trials", "T", "Trials", 100, 1000, 500, 50, "",
                  "Total number of arm pulls.", "More trials — both strategies converge but gap remains."),
    ],
    simulate=_rl_sim_bandit,
    x_label="Trial",
    y_label="Cumulative regret",
    equation_steps=[
        EquationStep(
            r'a^* = \arg\max_a Q(a)',
            'Greedy choice: pick the arm with the highest estimated value.',
        ),
        EquationStep(
            r'a_{\text{UCB}} = \arg\max_a \left[ Q(a) + \sqrt{\frac{2\ln t}{N(a)}} \right]',
            'UCB1: add an exploration bonus (√(2 ln t / N(a))) that shrinks as arm a is sampled more often; c = √2 gives the theoretical regret bound.',
        ),
        EquationStep(
            r'Q(a) \leftarrow Q(a) + \frac{r - Q(a)}{N(a)}',
            'Incremental mean update: running average of observed rewards.',
        ),
        EquationStep(
            r'\text{Regret}_t = \sum_{\tau=1}^{t} [\mu^* - \mu_{a_\tau}]',
            'Cumulative expected regret: on each trial add the gap between the best arm\'s mean μ* and the chosen arm\'s mean. '
            'It stays flat while the best arm is being pulled.',
        ),
    ],
    assumptions=[
        "Stationary arm reward probabilities.",
        "Independent pulls (no correlation between arms).",
        "Bernoulli rewards (0 or 1).",
        "Both strategies start by pulling each arm once, in order; after that ε-greedy picks a random arm with probability ε.",
        "Regret is expected regret: it uses each arm's true mean, not the reward actually received.",
    ],
    when_not_to_use=[
        "When arm probabilities change over time (non-stationary bandit — use sliding window or discount).",
        "When structural knowledge about arms is available (use Bayesian bandit).",
    ],
    check_yourself=[
        {"q": "Why does UCB1 achieve sublinear regret while ε-greedy does not?",
         "a": "UCB1's exploration bonus decreases as arms are sampled, so exploration is systematic. ε-greedy always explores at rate ε, accumulating linear regret over time."},
        {"q": "What is 'regret'?", "a": "The reward forgone by not always pulling the best arm. The chart shows expected regret: T × μ* minus the sum of the true means of the arms actually chosen, so luck in the rewards themselves does not affect it."},
        {"q": "What cognitive processes does the bandit model?", "a": "Exploration-exploitation tradeoffs in foraging, curiosity, and decision making. High ε corresponds to impulsivity; near-zero ε to fixed habits."},
    ],
    expert=(
        "**Bayesian bandit (Thompson sampling).**  Maintain a Beta posterior over each arm's "
        "reward probability; on each trial sample from each posterior and pick the arm with the "
        "highest sample. Achieves near-optimal regret with simple implementation.\n\n"
        "**Cognitive model link.**  Daw et al. (2006) show that medial PFC tracks uncertainty "
        "(relevant for exploration) while OFC tracks value (exploitation). Lesions to each produce "
        "the expected exploration or exploitation deficits."
    ),
    references=[
        {"authors": "Sutton, R. S., & Barto, A. G.", "year": 2018,
         "title": "Reinforcement Learning: An Introduction (2nd ed.)",
         "journal": "MIT Press", "url": "http://incompleteideas.net/book/the-book-2nd.html"},
        {"authors": "Daw, N. D., O'Doherty, J. P., et al.", "year": 2006,
         "title": "Cortical substrates for exploratory decisions in humans",
         "journal": "Nature", "url": ""},
    ],
    presets=[
        {"label": 'Low ε (exploit)', "params": {'epsilon': 0.01, 'n_arms': 5, 'n_trials': 500}},
        {"label": 'Default (ε=0.1)', "params": {'epsilon': 0.1, 'n_arms': 5, 'n_trials': 500}},
        {"label": 'High ε (explore)', "params": {'epsilon': 0.4, 'n_arms': 5, 'n_trials': 500}},
    ],
    prerequisites=["td_learning"],
))
