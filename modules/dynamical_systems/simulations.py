"""
Dynamical Systems module — simulation functions.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Hodgkin-Huxley model
# ---------------------------------------------------------------------------
def _hh_alpha_m(V): return 0.1 * (V + 40) / (1 - np.exp(-(V + 40) / 10) + 1e-9)
def _hh_beta_m(V):  return 4.0 * np.exp(-(V + 65) / 18)
def _hh_alpha_h(V): return 0.07 * np.exp(-(V + 65) / 20)
def _hh_beta_h(V):  return 1.0 / (1 + np.exp(-(V + 35) / 10))
def _hh_alpha_n(V): return 0.01 * (V + 55) / (1 - np.exp(-(V + 55) / 10) + 1e-9)
def _hh_beta_n(V):  return 0.125 * np.exp(-(V + 65) / 80)


def run_hodgkin_huxley(
    I_ext: float = 10.0,
    T: float = 100.0,
    dt: float = 0.025,
    gNa: float = 120.0,
    gK: float = 36.0,
    gL: float = 0.3,
) -> dict:
    """Integrate the Hodgkin-Huxley ODE system.

    Parameters (all in standard HH units: mV, ms, µA/cm², mS/cm²):
        I_ext : injected current (µA/cm²)
        T     : duration (ms)
        dt    : time step (ms)
        gNa   : max Na conductance (mS/cm²)
        gK    : max K conductance (mS/cm²)
        gL    : leak conductance (mS/cm²)

    Returns
    -------
    dict: t, V, m, h, n, spike_times
    """
    # Reversal potentials (mV), capacitance (µF/cm²)
    ENa, EK, EL, Cm = 50.0, -77.0, -54.387, 1.0

    n_steps = int(T / dt)
    t = np.arange(n_steps) * dt

    V = np.zeros(n_steps)
    m = np.zeros(n_steps)
    h = np.zeros(n_steps)
    n = np.zeros(n_steps)

    # Steady-state initial conditions at V=-65 mV
    V0 = -65.0
    V[0] = V0
    m[0] = _hh_alpha_m(V0) / (_hh_alpha_m(V0) + _hh_beta_m(V0))
    h[0] = _hh_alpha_h(V0) / (_hh_alpha_h(V0) + _hh_beta_h(V0))
    n[0] = _hh_alpha_n(V0) / (_hh_alpha_n(V0) + _hh_beta_n(V0))

    spike_times = []

    for i in range(1, n_steps):
        vi, mi, hi, ni = V[i - 1], m[i - 1], h[i - 1], n[i - 1]

        I_Na = gNa * mi**3 * hi * (vi - ENa)
        I_K = gK * ni**4 * (vi - EK)
        I_L = gL * (vi - EL)

        dV = (I_ext - I_Na - I_K - I_L) / Cm
        dm = _hh_alpha_m(vi) * (1 - mi) - _hh_beta_m(vi) * mi
        dh = _hh_alpha_h(vi) * (1 - hi) - _hh_beta_h(vi) * hi
        dn = _hh_alpha_n(vi) * (1 - ni) - _hh_beta_n(vi) * ni

        V[i] = vi + dt * dV
        m[i] = mi + dt * dm
        h[i] = hi + dt * dh
        n[i] = ni + dt * dn

        # Spike detection: upward crossing of 0 mV
        if vi < 0 <= V[i]:
            spike_times.append(t[i])

    return {"t": t, "V": V, "m": m, "h": h, "n": n, "spike_times": spike_times}


# ---------------------------------------------------------------------------
# 2. Leaky Integrate-and-Fire
# ---------------------------------------------------------------------------
def run_lif(
    I_ext: float = 20.0,
    tau_m: float = 20.0,
    V_thresh: float = -55.0,
    V_reset: float = -75.0,
    V_rest: float = -70.0,
    R: float = 1.0,  # GΩ; product R (GΩ) × I (pA) = mV
    T: float = 500.0,
    dt: float = 0.1,
) -> dict:
    """Integrate the LIF neuron.

    Parameters (mV, ms, pA, GΩ):
        I_ext   : constant injected current (pA)
        tau_m   : membrane time constant (ms)
        V_thresh: spike threshold (mV)
        V_reset : post-spike reset (mV)
        V_rest  : resting potential (mV)
        R       : membrane resistance (GΩ); R(GΩ) × I(pA) = mV
        T       : duration (ms)
        dt      : time step (ms)

    Returns
    -------
    dict: t, V, spike_times, isi
    """
    n_steps = int(T / dt)
    t = np.arange(n_steps) * dt
    V = np.full(n_steps, V_rest)
    spike_times = []

    for i in range(1, n_steps):
        dV = (-(V[i - 1] - V_rest) + R * I_ext) / tau_m * dt
        V[i] = V[i - 1] + dV
        if V[i] >= V_thresh:
            spike_times.append(t[i])
            V[i] = V_reset

    isi = np.diff(spike_times) if len(spike_times) >= 2 else np.array([])
    return {"t": t, "V": V, "spike_times": spike_times, "isi": isi}


# ---------------------------------------------------------------------------
# 3. Wilson-Cowan model
# ---------------------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def run_wilson_cowan(
    c_ee: float = 12.0,
    c_ei: float = 4.0,
    c_ie: float = 13.0,
    c_ii: float = 11.0,
    I_e: float = 1.25,
    I_i: float = 0.0,
    T: float = 500.0,
    dt: float = 0.5,
    tau_e: float = 1.0,
    tau_i: float = 1.0,
) -> dict:
    """Integrate the Wilson-Cowan E-I population model.

    Returns
    -------
    dict: t, E, I_pop, nullclines (for phase portrait)
    """
    n_steps = int(T / dt)
    t = np.arange(n_steps) * dt
    E = np.zeros(n_steps)
    I_pop = np.zeros(n_steps)
    E[0], I_pop[0] = 0.1, 0.05

    for i in range(1, n_steps):
        e, ip = E[i - 1], I_pop[i - 1]
        dE = (-e + _sigmoid(c_ee * e - c_ie * ip + I_e)) / tau_e
        dI = (-ip + _sigmoid(c_ei * e - c_ii * ip + I_i)) / tau_i
        E[i] = e + dt * dE
        I_pop[i] = ip + dt * dI

    # Compute nullclines on a grid for phase portrait
    e_grid = np.linspace(0, 1, 100)
    # E-nullcline: dE/dt=0 → E = S(c_ee*E - c_ie*I + I_e) → solve numerically
    # Approximate: for each E, find I_null_E such that E = S(c_ee*E - c_ie*I + I_e)
    # → c_ie*I = c_ee*E - logit(E) + I_e (where logit(E) = log(E/(1-E)))
    eps = 1e-6
    E_safe = np.clip(e_grid, eps, 1 - eps)
    logit_E = np.log(E_safe / (1 - E_safe))
    I_null_E = (c_ee * e_grid - logit_E + I_e) / (c_ie + eps)

    i_grid = np.linspace(0, 1, 100)
    I_safe = np.clip(i_grid, eps, 1 - eps)
    logit_I = np.log(I_safe / (1 - I_safe))
    E_null_I = (logit_I + c_ii * i_grid - I_i) / (c_ei + eps)

    return {
        "t": t,
        "E": E,
        "I_pop": I_pop,
        "nullcline_e_grid": e_grid,
        "nullcline_I_on_E": I_null_E,
        "nullcline_i_grid": i_grid,
        "nullcline_E_on_I": E_null_I,
    }
