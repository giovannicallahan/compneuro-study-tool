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


def _wc_sigmoid(x, a, theta):
    """Wilson-Cowan (1972) response function, shifted so that S(0) = 0."""
    return 1.0 / (1.0 + np.exp(-a * (x - theta))) - 1.0 / (1.0 + np.exp(a * theta))


def _wc_sigmoid_inv(y, a, theta):
    """Inverse of _wc_sigmoid (NaN outside its range)."""
    z = y + 1.0 / (1.0 + np.exp(a * theta))
    with np.errstate(divide="ignore", invalid="ignore"):
        return theta - np.log(1.0 / z - 1.0) / a


def run_wilson_cowan(
    c_ee: float = 16.0,
    c_ei: float = 15.0,
    c_ie: float = 12.0,
    c_ii: float = 3.0,
    I_e: float = 1.25,
    I_i: float = 0.0,
    T: float = 300.0,
    dt: float = 0.05,
    tau_e: float = 10.0,
    tau_i: float = 10.0,
    a_e: float = 1.3,
    theta_e: float = 4.0,
    a_i: float = 2.0,
    theta_i: float = 3.7,
    r: float = 1.0,
) -> dict:
    """Integrate the Wilson-Cowan E-I population model (Wilson & Cowan, 1972).

    tau_e dE/dt = -E + (k_e - r E) S_e(c_ee E - c_ie I + I_e)
    tau_i dI/dt = -I + (k_i - r I) S_i(c_ei E - c_ii I + I_i)

    S(x) = 1/(1+exp(-a(x-theta))) - 1/(1+exp(a theta)); k is the maximum of S.
    Naming: c_ei is the E→I coupling, c_ie the I→E coupling.
    Defaults are the classic limit-cycle parameters (c1=16, c2=12, c3=15, c4=3,
    P=1.25).  Euler steps of dt = 0.05 ms are small relative to tau = 10 ms,
    so the oscillations are properties of the equations, not of the step size.

    Returns
    -------
    dict: t, E, I_pop, nullclines (for phase portrait)
    """
    k_e = 1.0 - 1.0 / (1.0 + np.exp(a_e * theta_e))
    k_i = 1.0 - 1.0 / (1.0 + np.exp(a_i * theta_i))
    n_steps = int(T / dt)
    t = np.arange(n_steps) * dt
    E = np.zeros(n_steps)
    I_pop = np.zeros(n_steps)
    e, ip = 0.1, 0.05
    off_e = 1.0 / (1.0 + np.exp(a_e * theta_e))
    off_i = 1.0 / (1.0 + np.exp(a_i * theta_i))
    exp = np.exp
    for i in range(n_steps):
        E[i] = e
        I_pop[i] = ip
        xe = c_ee * e - c_ie * ip + I_e
        xi = c_ei * e - c_ii * ip + I_i
        se = 1.0 / (1.0 + exp(-a_e * (xe - theta_e))) - off_e
        si = 1.0 / (1.0 + exp(-a_i * (xi - theta_i))) - off_i
        e, ip = (e + dt * (-e + (k_e - r * e) * se) / tau_e,
                 ip + dt * (-ip + (k_i - r * ip) * si) / tau_i)

    # Nullclines: E-nullcline as I(E), I-nullcline as E(I)
    e_grid = np.linspace(0.0, 0.5, 200)
    with np.errstate(divide="ignore", invalid="ignore"):
        I_null_E = (c_ee * e_grid + I_e
                    - _wc_sigmoid_inv(e_grid / (k_e - r * e_grid), a_e, theta_e)) / c_ie
        i_grid = np.linspace(0.0, 0.5, 200)
        E_null_I = (_wc_sigmoid_inv(i_grid / (k_i - r * i_grid), a_i, theta_i)
                    + c_ii * i_grid - I_i) / c_ei

    return {
        "t": t,
        "E": E,
        "I_pop": I_pop,
        "nullcline_e_grid": e_grid,
        "nullcline_I_on_E": I_null_E,
        "nullcline_i_grid": i_grid,
        "nullcline_E_on_I": E_null_I,
    }
