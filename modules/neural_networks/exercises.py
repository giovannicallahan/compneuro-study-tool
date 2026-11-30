"""
Neural Networks module — exercise definitions.

Each exercise has a title, description, hint list, and solution string.
"""

EXERCISES = [
    {
        "id": "nn-ex1",
        "title": "Exercise 1: Implement the Perceptron Update Rule",
        "description": (
            "Implement the perceptron learning algorithm from scratch. "
            "Given 2D data `X` (shape N×2) and binary labels `y` (0 or 1), "
            "train a perceptron for 30 epochs and print the final accuracy. "
            "Pre-imported: `np` (NumPy). Use `X` and `y` variables already defined."
        ),
        "starter": """\
# X and y are pre-loaded (60 samples, 2 features, labels 0/1)
# Implement the perceptron from scratch

import numpy as np

rng = np.random.default_rng(42)
w = rng.normal(0, 0.1, 2)  # weight vector
b = 0.0                     # bias
lr = 0.1                    # learning rate

for epoch in range(30):
    for xi, yi in zip(X, y):
        # --- YOUR CODE HERE ---
        # 1. Compute y_hat (threshold at 0)
        # 2. Apply the update rule
        pass

# Evaluate final accuracy
y_pred = (X @ w + b >= 0).astype(int)
print(f"Final accuracy: {np.mean(y_pred == y):.2%}")
""",
        "hints": [
            "The perceptron output is `y_hat = int(np.dot(w, xi) + b >= 0.0)` — it fires 1 if the weighted sum plus bias is non-negative.",
            "The error is `delta = lr * (yi - y_hat)`. When the prediction is correct, delta = 0 and no update occurs.",
            "Update the weights: `w += delta * xi` and the bias: `b += delta`. This is exactly one application of the Hebb-like rule.",
            "After the training loop, compute predictions on the full dataset: `y_pred = (X @ w + b >= 0).astype(int)` and check `np.mean(y_pred == y)`.",
        ],
        "solution": """\
```python
import numpy as np

rng = np.random.default_rng(42)
w = rng.normal(0, 0.1, 2)
b = 0.0
lr = 0.1

for epoch in range(30):
    for xi, yi in zip(X, y):
        y_hat = int(np.dot(w, xi) + b >= 0.0)
        delta = lr * (yi - y_hat)
        w += delta * xi
        b += delta

y_pred = (X @ w + b >= 0).astype(int)
print(f"Final accuracy: {np.mean(y_pred == y):.2%}")
```
Expected output: `Final accuracy: 100.00%` (data is linearly separable).
""",
    },
    {
        "id": "nn-ex2",
        "title": "Exercise 2: Hopfield Pattern Storage and Retrieval",
        "description": (
            "Store 3 random ±1 patterns in a Hopfield network of size N=25. "
            "Add 20% noise to the first pattern and run 15 asynchronous update steps. "
            "Print the Hamming distance between the final state and the original pattern. "
            "Pre-imported: `np`. Helper functions `make_hopfield_patterns` and `add_noise` are available."
        ),
        "starter": """\
import numpy as np

N = 25  # number of neurons
n_patterns = 3

# --- YOUR CODE HERE ---
# 1. Create patterns using make_hopfield_patterns(n_patterns=3, N=25)
# 2. Build the Hopfield weight matrix W
# 3. Add noise to patterns[0]
# 4. Run asynchronous updates for 15 steps
# 5. Print Hamming distance to the original pattern
""",
        "hints": [
            "Create patterns with `patterns = make_hopfield_patterns(n_patterns=3, N=25)`. Each pattern is ±1.",
            "Build the weight matrix: `W = sum(np.outer(p, p) for p in patterns) / N`, then `np.fill_diagonal(W, 0)`.",
            "Add noise: `probe = add_noise(patterns[0], noise_frac=0.2)`. Then iterate: for each step, for each neuron i in random order, set `state[i] = 1.0 if W[i] @ state >= 0 else -1.0`.",
            "Hamming distance between ±1 patterns: `hamming = int(np.sum(final_state != patterns[0]) / 2)` — count mismatches (each mismatch is a ±2 difference, so divide by 2 if working in ±1 space, or just count where they differ).",
        ],
        "solution": """\
```python
import numpy as np

N = 25
patterns = make_hopfield_patterns(n_patterns=3, N=N)

# Build weight matrix
W = np.zeros((N, N))
for p in patterns:
    W += np.outer(p, p)
W /= N
np.fill_diagonal(W, 0)

# Noisy probe
probe = add_noise(patterns[0], noise_frac=0.2, seed=7)
state = probe.copy()

rng = np.random.default_rng(0)
for _ in range(15):
    order = rng.permutation(N)
    for i in order:
        state[i] = 1.0 if W[i] @ state >= 0 else -1.0

hamming = int(np.sum(state != patterns[0]))
print(f"Hamming distance from original: {hamming} / {N}")
```
Expected: distance of 0 (perfect retrieval) for well-separated patterns.
""",
    },
    {
        "id": "nn-ex3",
        "title": "Exercise 3: Rate Network with Inhibitory Unit",
        "description": (
            "Modify a 3-unit excitatory rate network to add a 4th inhibitory unit "
            "that receives input from all excitatory units and suppresses their activity. "
            "Run the network for 500 ms and print the steady-state firing rates. "
            "Pre-imported: `np`. Use Euler integration with dt=1 ms and τ=10 ms."
        ),
        "starter": """\
import numpy as np

N = 4  # 3 excitatory + 1 inhibitory
tau = 10.0
dt = 1.0
T = 500.0
n_steps = int(T / dt)

# Weight matrix: units 0-2 are excitatory, unit 3 is inhibitory
W = np.zeros((N, N))
# Excitatory connections (0→1, 1→2, 2→0)
W[1, 0] = 0.8;  W[2, 1] = 0.8;  W[0, 2] = 0.8
# --- YOUR CODE HERE ---
# Add: inhibitory unit 3 receives from all excitatory (W[3, 0:3] = ?)
# Add: inhibitory unit 3 projects back to all excitatory (W[0:3, 3] = ?)

I_ext = np.array([0.5, 0.0, 0.0, 0.0])  # drive unit 0

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

r = np.zeros((n_steps, N))
r[0] = 0.1

for i in range(1, n_steps):
    dr = (-r[i-1] + sigmoid(W @ r[i-1] + I_ext)) / tau
    r[i] = r[i-1] + dt * dr

print("Steady-state rates:", np.round(r[-1], 3))
""",
        "hints": [
            "The inhibitory unit (index 3) should receive strong positive weights from all excitatory units: `W[3, 0:3] = 1.0` means unit 3 is driven when excitatory activity is high.",
            "To inhibit excitatory units, use negative weights from unit 3 back to units 0–2: `W[0:3, 3] = -1.5` or similar negative value.",
            "Without inhibition, excitatory units can saturate near 1.0. With inhibition, steady-state rates should be lower (around 0.3–0.6).",
        ],
        "solution": """\
```python
import numpy as np

N = 4
tau, dt, T = 10.0, 1.0, 500.0
n_steps = int(T / dt)

W = np.zeros((N, N))
W[1, 0] = 0.8;  W[2, 1] = 0.8;  W[0, 2] = 0.8
W[3, 0:3] = 1.0   # inhibitory unit receives from excitatory
W[0:3, 3] = -1.5  # inhibitory unit suppresses excitatory

I_ext = np.array([0.5, 0.0, 0.0, 0.0])

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

r = np.zeros((n_steps, N))
r[0] = 0.1

for i in range(1, n_steps):
    dr = (-r[i-1] + sigmoid(W @ r[i-1] + I_ext)) / tau
    r[i] = r[i-1] + dt * dr

print("Steady-state rates:", np.round(r[-1], 3))
```
""",
    },
]
