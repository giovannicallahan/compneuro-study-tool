"""
Neural Networks module — simulation functions.

All functions accept plain Python scalars / NumPy arrays and return a dict
of results ready for plotting.  No Dash, no Plotly imports here.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Helper: sigmoid
# ---------------------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


# ---------------------------------------------------------------------------
# 1. Perceptron
# ---------------------------------------------------------------------------
def run_perceptron(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    n_epochs: int = 20,
    seed: int = 42,
    w_init: np.ndarray | None = None,
    b_init: float = 0.0,
) -> dict:
    """Train a binary perceptron on 2-D data X with labels y ∈ {0, 1}.

    w_init / b_init: optional starting weights and bias.  When w_init is None
    the weights start small and random (seeded).

    Returns
    -------
    dict with keys:
        weights_history : (n_epochs+1, 3) array  — [w0, w1, bias] per epoch
        accuracy_history: (n_epochs,) array
        final_accuracy  : float
        X, y            : echoed back for plotting
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    if w_init is None:
        w = rng.normal(0, 0.1, n_features)
    else:
        w = np.asarray(w_init, dtype=float).copy()
    b = float(b_init)

    weights_history = [(w.copy(), b)]
    accuracy_history = []

    for _ in range(n_epochs):
        for xi, yi in zip(X, y):
            y_hat = int(np.dot(w, xi) + b >= 0.0)
            delta = lr * (yi - y_hat)
            w += delta * xi
            b += delta
        y_pred = (X @ w + b >= 0.0).astype(int)
        accuracy_history.append(np.mean(y_pred == y))
        weights_history.append((w.copy(), b))

    return {
        "weights_history": weights_history,
        "accuracy_history": np.array(accuracy_history),
        "final_accuracy": float(accuracy_history[-1]) if accuracy_history else 0.0,
        "X": X,
        "y": y,
    }


def make_linearly_separable_data(n: int = 60, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X0 = rng.normal([-1, -1], 0.6, (n // 2, 2))
    X1 = rng.normal([1, 1], 0.6, (n // 2, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    return X, y


# ---------------------------------------------------------------------------
# 2. MLP — XOR problem with backpropagation
# ---------------------------------------------------------------------------
def run_mlp_xor(
    lr: float = 0.1,
    n_epochs: int = 2000,
    hidden_size: int = 4,
    seed: int = 42,
) -> dict:
    """Train a 2-layer MLP on the XOR problem.

    Architecture: 2 → hidden_size → 1 (sigmoid activations everywhere)

    Full-batch gradient descent on the training loss
        L_train = 1/2 * sum_i (y_i - yhat_i)^2      (half the summed squared error)
    whose output-layer error signal is (yhat - y) * f'(z).  The recorded
    loss_history is the mean squared error (1/N) sum_i (y_i - yhat_i)^2, which
    is the same loss scaled by 2/N (N = 4), so both fall together.

    Returns
    -------
    dict with keys:
        loss_history    : (n_epochs,) array
        final_loss      : float
        final_accuracy  : float
        predictions     : (4,) predictions on XOR inputs
    """
    rng = np.random.default_rng(seed)

    # XOR data
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    # Weights
    W1 = rng.normal(0, 0.5, (2, hidden_size))
    b1 = np.zeros((1, hidden_size))
    W2 = rng.normal(0, 0.5, (hidden_size, 1))
    b2 = np.zeros((1, 1))

    loss_history = []

    for _ in range(n_epochs):
        # Forward
        z1 = X @ W1 + b1
        a1 = _sigmoid(z1)
        z2 = a1 @ W2 + b2
        a2 = _sigmoid(z2)

        # Recorded loss: mean squared error (training minimises 1/2 * summed squared error)
        loss = np.mean((a2 - y) ** 2)
        loss_history.append(float(loss))

        # Backward: gradient of 1/2 * sum (yhat - y)^2
        d2 = (a2 - y) * a2 * (1 - a2)
        dW2 = a1.T @ d2
        db2 = d2.sum(axis=0, keepdims=True)

        d1 = (d2 @ W2.T) * a1 * (1 - a1)
        dW1 = X.T @ d1
        db1 = d1.sum(axis=0, keepdims=True)

        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    # Final predictions
    z1 = X @ W1 + b1
    a1 = _sigmoid(z1)
    preds = _sigmoid(a1 @ W2 + b2).flatten()
    accuracy = float(np.mean((preds >= 0.5).astype(int) == y.flatten()))

    return {
        "loss_history": np.array(loss_history),
        # Mean squared error of the same final predictions used for accuracy.
        "final_loss": float(np.mean((preds - y.flatten()) ** 2)),
        "final_accuracy": accuracy,
        "predictions": preds,
    }


# ---------------------------------------------------------------------------
# 3. Hopfield Network
# ---------------------------------------------------------------------------
def run_hopfield(
    patterns: np.ndarray,
    probe: np.ndarray,
    n_steps: int = 20,
    seed: int = 42,
) -> dict:
    """Store patterns in a Hopfield network and retrieve from a probe.

    Parameters
    ----------
    patterns : (n_patterns, N) array of ±1 values
    probe    : (N,) array of ±1 values (possibly noisy)
    n_steps  : number of asynchronous update steps

    Returns
    -------
    dict with keys:
        trajectory  : (n_steps+1, N) states over time
        energy      : (n_steps+1,) Lyapunov energy at each step
        final_state : (N,) converged state
        W           : (N, N) weight matrix
    """
    rng = np.random.default_rng(seed)
    n_patterns, N = patterns.shape

    # Hebbian weight matrix
    W = np.zeros((N, N))
    for p in patterns:
        W += np.outer(p, p)
    W /= N
    np.fill_diagonal(W, 0)

    state = probe.copy().astype(float)
    trajectory = [state.copy()]
    def _energy(s):
        # Some BLAS builds raise spurious floating-point warnings in matmul;
        # the result is exact for ±1 states, so silence them here.
        with np.errstate(all="ignore"):
            return float(-0.5 * np.dot(s, np.dot(W, s)))

    energy = [_energy(state)]

    for _ in range(n_steps):
        # Asynchronous update (random order)
        order = rng.permutation(N)
        for i in order:
            h = np.dot(W[i], state)
            state[i] = 1.0 if h >= 0 else -1.0
        trajectory.append(state.copy())
        energy.append(_energy(state))

    return {
        "trajectory": np.array(trajectory),
        "energy": np.array(energy),
        "final_state": state.copy(),
        "W": W,
    }


def make_hopfield_patterns(n_patterns: int = 3, N: int = 25, seed: int = 42) -> np.ndarray:
    """Generate random ±1 patterns of size N."""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=(n_patterns, N))


def add_noise(pattern: np.ndarray, noise_frac: float = 0.2, seed: int = 0) -> np.ndarray:
    """Flip `noise_frac` fraction of bits in a ±1 pattern."""
    rng = np.random.default_rng(seed)
    noisy = pattern.copy()
    n_flip = int(len(pattern) * noise_frac)
    idx = rng.choice(len(pattern), size=n_flip, replace=False)
    noisy[idx] *= -1
    return noisy


# ---------------------------------------------------------------------------
# 4. Rate-coded network
# ---------------------------------------------------------------------------
def run_rate_network(
    W: np.ndarray,
    tau: float = 10.0,
    I_ext: np.ndarray | None = None,
    T: float = 500.0,
    dt: float = 1.0,
) -> dict:
    """Integrate a firing-rate network ODE using Euler method.

    τ dr/dt = -r + sigmoid(W @ r + I_ext)

    Parameters
    ----------
    W     : (N, N) recurrent weight matrix
    tau   : membrane time constant (ms)
    I_ext : (N,) external input (default zeros)
    T     : simulation duration (ms)
    dt    : time step (ms)

    Returns
    -------
    dict with keys:
        t      : (n_steps,) time vector
        r      : (n_steps, N) firing rates
    """
    N = W.shape[0]
    if I_ext is None:
        I_ext = np.zeros(N)

    n_steps = int(T / dt)
    r = np.zeros((n_steps, N))
    r[0] = np.random.default_rng(42).uniform(0.01, 0.1, N)

    for i in range(1, n_steps):
        dr = (-r[i - 1] + _sigmoid(W @ r[i - 1] + I_ext)) / tau
        r[i] = r[i - 1] + dt * dr

    t = np.arange(n_steps) * dt
    return {"t": t, "r": r}


def make_rate_network_weights(
    N: int = 5,
    w_ee: float = 1.5,
    w_ii: float = -0.8,
    seed: int = 42,
) -> np.ndarray:
    """Create a simple E/I weight matrix.

    The first N // 2 units are excitatory, the rest inhibitory.  Each
    connection has a random magnitude between 0.5 and 1 (seeded), scaled by:
      E→E connections: w_ee
      E→I connections: 1
      connections from inhibitory units (onto E and I): -|w_ii|
    Self-connections are zero.
    """
    rng = np.random.default_rng(seed)
    U = rng.uniform(0.5, 1.0, (N, N))
    half = N // 2
    W = np.zeros((N, N))
    W[:half, :half] = w_ee * U[:half, :half]       # E → E
    W[half:, :half] = U[half:, :half]              # E → I
    W[:, half:] = -abs(w_ii) * U[:, half:]         # I → E and I → I
    np.fill_diagonal(W, 0)
    return W
