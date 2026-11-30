"""
Dynamical Systems module — content text, exercises, and references.
"""

MODULE_INTRO = """
Dynamical systems models describe neural phenomena as evolving variables governed by
differential equations. Rather than asking "what does a neuron compute?", they ask
"how does a neuron's state change over time?". This perspective connects neural
computation to physics, control theory, and nonlinear dynamics.

This module covers three canonical model types: the **Hodgkin-Huxley** model (the gold
standard biophysical neuron), the **Leaky Integrate-and-Fire** (LIF) neuron (the workhorse
of large-scale simulations), and the **Wilson-Cowan** model (a mesoscale model of
excitatory-inhibitory population dynamics).
"""

HH_TEXT = """
The Hodgkin-Huxley (HH) model (1952) describes action potential generation through the
dynamics of voltage-gated ion channels. It earned Hodgkin and Huxley the Nobel Prize in
Physiology (1963).

**State variables:** membrane voltage \\\\( V \\\\), and gating variables \\\\( m, h, n \\\\).

**Equations:**

\\\\( C_m \\\\frac{dV}{dt} = I_{\\\\text{ext}} - g_{\\\\text{Na}} m^3 h (V - E_{\\\\text{Na}}) - g_K n^4 (V - E_K) - g_L (V - E_L) \\\\)

The gating variables \\\\( m, h, n \\\\) each satisfy:
\\\\( \\\\frac{dx}{dt} = \\\\alpha_x(V)(1-x) - \\\\beta_x(V) x \\\\)

where \\\\( \\\\alpha_x \\\\) and \\\\( \\\\beta_x \\\\) are empirically derived voltage-dependent rate functions.

**Key insight:** The fast Na\\\\(^+\\\\) current (m, h) generates the depolarising upstroke;
the slower K\\\\(^+\\\\) current (n) produces repolarisation and the afterhyperpolarization.

**When to use it:** When biophysical accuracy matters — studying channel pharmacology,
bursting patterns, or comparing to patch-clamp data. For large networks, LIF is preferred.
"""

LIF_TEXT = """
The Leaky Integrate-and-Fire (LIF) model reduces the HH model to its essential computational
element: integrate inputs until a threshold is reached, fire, and reset.

**Equation:**

\\\\( \\\\tau_m \\\\frac{dV}{dt} = -(V - V_{\\\\text{rest}}) + R \\\\cdot I_{\\\\text{ext}} \\\\)

When \\\\( V \\\\geq V_{\\\\text{thresh}} \\\\), emit a spike and reset \\\\( V \\\\leftarrow V_{\\\\text{reset}} \\\\).

**Benefits:** Analytically tractable; computationally efficient for large networks (10,000+
neurons); captures firing rates and ISI distributions.

**Common extensions:**
- Adaptive LIF (aLIF): adds a slow adaptation current \\\\( I_a \\\\) to model spike-frequency adaptation
- Exponential IF (EIF): replaces the threshold with a smooth exponential for more realistic spike shapes
- Conductance-based LIF: replaces current input with time-varying conductances

**Pitfalls:** No subthreshold membrane resonance; spike shape is fixed; does not capture
bursting or plateau potentials without extensions.
"""

WC_TEXT = """
The Wilson-Cowan (WC) model (1972) describes the mean firing rates of coupled excitatory
(E) and inhibitory (I) neural populations:

\\\\( \\\\tau_E \\\\frac{dE}{dt} = -E + S(c_{EE} E - c_{IE} I + I_E) \\\\)

\\\\( \\\\tau_I \\\\frac{dI}{dt} = -I + S(c_{EI} E - c_{II} I + I_I) \\\\)

where \\\\( S(x) = 1/(1+e^{-x}) \\\\) is a sigmoid, and the \\\\( c_{xy} \\\\) are coupling strengths.

**Key phenomena:**
- **Stable fixed point:** low-activity resting state (default)
- **Sustained oscillations:** when E-I coupling is in the right regime (models gamma oscillations)
- **Bistability:** network can flip between two stable states (models perceptual bistability)

**Phase plane analysis:** The E-nullcline and I-nullcline intersect at fixed points.
Stability is determined by the Jacobian eigenvalues at the fixed point.

**When to use it:** Modelling cortical rhythms, E-I balance, seizure-like dynamics,
and perceptual multistability at the population level.
"""

REFERENCES = [
    {
        "authors": "Hodgkin, A. L., & Huxley, A. F.",
        "year": 1952,
        "title": "A quantitative description of membrane current and its application to conduction and excitation in nerve",
        "journal": "Journal of Physiology",
        "url": "https://doi.org/10.1113/jphysiol.1952.sp004764",
    },
    {
        "authors": "Lapicque, L.",
        "year": 1907,
        "title": "Recherches quantitatives sur l'excitation électrique des nerfs traitée comme une polarisation",
        "journal": "Journal de Physiologie et de Pathologie Générale",
        "url": "https://doi.org/10.1007/s00422-007-0189-6",
    },
    {
        "authors": "Wilson, H. R., & Cowan, J. D.",
        "year": 1972,
        "title": "Excitatory and inhibitory interactions in localized populations of model neurons",
        "journal": "Biophysical Journal",
        "url": "https://doi.org/10.1016/S0006-3495(72)86068-5",
    },
    {
        "authors": "Dayan, P., & Abbott, L. F.",
        "year": 2001,
        "title": "Theoretical Neuroscience: Computational and Mathematical Modeling of Neural Systems",
        "journal": "MIT Press",
        "url": "https://mitpress.mit.edu/9780262541275/",
    },
    {
        "authors": "Ermentrout, G. B., & Terman, D. H.",
        "year": 2010,
        "title": "Mathematical Foundations of Neuroscience",
        "journal": "Springer",
        "url": "https://doi.org/10.1007/978-0-387-87708-2",
    },
]

EXERCISES = [
    {
        "id": "ds-ex1",
        "title": "Exercise 1: Implement LIF Integration from Scratch",
        "description": (
            "Implement the LIF neuron using Euler integration. "
            "Run for 500 ms with τ_m = 20 ms, V_rest = -70 mV, V_thresh = -55 mV, "
            "V_reset = -75 mV, R = 1 MΩ, I_ext = 20 pA. "
            "Print the number of spikes and mean ISI. Pre-imported: `np`."
        ),
        "starter": """\
import numpy as np

# LIF parameters
tau_m = 20.0    # ms
V_rest = -70.0  # mV
V_thresh = -55.0
V_reset = -75.0
R = 1.0         # MΩ (resistance)
I_ext = 20.0    # pA

dt = 0.1        # ms
T = 500.0       # ms
n_steps = int(T / dt)

V = np.full(n_steps, V_rest)
spike_times = []

# --- YOUR CODE HERE ---
# Euler integration: dV/dt = (-(V - V_rest) + R * I_ext) / tau_m
# Detect threshold crossing, record spike_time, reset V
""",
        "hints": [
            "The LIF update is: `dV = (-(V[i-1] - V_rest) + R * I_ext) / tau_m * dt`. Add this to `V[i-1]` to get `V[i]`.",
            "After computing `V[i]`, check if `V[i] >= V_thresh`. If so: record `spike_times.append(i * dt)` and set `V[i] = V_reset`.",
            "Mean ISI = `np.mean(np.diff(spike_times))` if there are ≥ 2 spikes. Print both the spike count and mean ISI.",
        ],
        "solution": """\
```python
import numpy as np

tau_m, V_rest, V_thresh, V_reset = 20.0, -70.0, -55.0, -75.0
R, I_ext = 1.0, 20.0
dt, T = 0.1, 500.0
n_steps = int(T / dt)

V = np.full(n_steps, V_rest)
spike_times = []

for i in range(1, n_steps):
    dV = (-(V[i-1] - V_rest) + R * I_ext) / tau_m * dt
    V[i] = V[i-1] + dV
    if V[i] >= V_thresh:
        spike_times.append(i * dt)
        V[i] = V_reset

print(f"Spikes: {len(spike_times)}")
if len(spike_times) >= 2:
    print(f"Mean ISI: {np.mean(np.diff(spike_times)):.2f} ms")
```
""",
    },
    {
        "id": "ds-ex2",
        "title": "Exercise 2: HH — Minimum Sustained Spiking Current",
        "description": (
            "Find the minimum constant I_ext (in µA/cm²) that produces sustained "
            "repetitive spiking in the Hodgkin-Huxley model. "
            "Use the `run_hodgkin_huxley` function. Test currents from 0 to 15 in steps of 0.5. "
            "Print the threshold current."
        ),
        "starter": """\
import numpy as np

# run_hodgkin_huxley is pre-available
# Signature: run_hodgkin_huxley(I_ext, T=200, dt=0.025) -> dict with 'spike_times'

threshold = None

for I in np.arange(0, 15.5, 0.5):
    # --- YOUR CODE HERE ---
    # 1. Run HH simulation
    # 2. Check if there are >= 2 spikes in the last 150 ms (sustained = not just one onset spike)
    pass

print(f"Minimum sustained spiking current: {threshold} µA/cm²")
""",
        "hints": [
            "Call `result = run_hodgkin_huxley(I_ext=I, T=200, dt=0.025)` for each current value.",
            "Check `spike_times = result['spike_times']`. Filter for spikes after t=50 ms to exclude onset transients: `late_spikes = [s for s in spike_times if s > 50]`.",
            "If `len(late_spikes) >= 2`, the neuron is firing repetitively. Record this I as the threshold and break.",
        ],
        "solution": """\
```python
import numpy as np

threshold = None
for I in np.arange(0, 15.5, 0.5):
    result = run_hodgkin_huxley(I_ext=I, T=200, dt=0.025)
    late_spikes = [s for s in result['spike_times'] if s > 50]
    if len(late_spikes) >= 2:
        threshold = I
        break

print(f"Minimum sustained spiking current: {threshold} µA/cm²")
```
Typical answer: ~7.0 µA/cm² (varies slightly with dt).
""",
    },
    {
        "id": "ds-ex3",
        "title": "Exercise 3: Wilson-Cowan Oscillations",
        "description": (
            "Tune the Wilson-Cowan coupling parameters to produce sustained oscillations "
            "in the E-I network. Start from c_EE=12, c_EI=4, c_IE=13, c_II=11. "
            "Increase c_EI to find the oscillatory regime and report the approximate "
            "oscillation frequency. Pre-imported: `np`. Use `run_wilson_cowan`."
        ),
        "starter": """\
import numpy as np

# run_wilson_cowan(c_ee, c_ei, c_ie, c_ii, I_e, I_i, T, dt) -> dict with E(t), I(t), t

c_ee, c_ie, c_ii = 12.0, 13.0, 11.0
I_e, I_i = 1.25, 0.0

for c_ei in [4.0, 8.0, 12.0, 16.0]:
    result = run_wilson_cowan(c_ee, c_ei, c_ie, c_ii, I_e, I_i, T=500, dt=0.5)
    E = result['E']
    t = result['t']
    # --- YOUR CODE HERE ---
    # Estimate oscillation frequency from peaks in E(t) after t=100 ms
    # Print c_ei and frequency (or "no oscillation")
""",
        "hints": [
            "Use only the second half of the simulation to avoid transients: `E_late = E[len(E)//2:]`, `t_late = t[len(t)//2:]`.",
            "Find peak indices: `from scipy.signal import find_peaks; peaks, _ = find_peaks(E_late, height=0.1, distance=20)`.",
            "Frequency = 1 / mean_period where mean_period = mean inter-peak interval in seconds. Convert dt from ms to seconds: `dt_s = 0.5 / 1000`.",
        ],
        "solution": """\
```python
import numpy as np
from scipy.signal import find_peaks

c_ee, c_ie, c_ii = 12.0, 13.0, 11.0
I_e, I_i = 1.25, 0.0

for c_ei in [4.0, 8.0, 12.0, 16.0]:
    result = run_wilson_cowan(c_ee, c_ei, c_ie, c_ii, I_e, I_i, T=500, dt=0.5)
    E = result['E']
    t = result['t']
    half = len(E) // 2
    E_late = E[half:]
    peaks, _ = find_peaks(E_late, height=0.1, distance=20)
    if len(peaks) >= 2:
        mean_period_ms = np.mean(np.diff(t[half:][peaks]))
        freq = 1000 / mean_period_ms
        print(f"c_EI={c_ei}: {freq:.1f} Hz oscillation")
    else:
        print(f"c_EI={c_ei}: no sustained oscillation")
```
""",
    },
]
