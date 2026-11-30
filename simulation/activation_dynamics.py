"""Neural excitation → mechanical activation dynamics for muscles.

Implements the first-order ordinary differential equation that governs the
delay between neural excitation (u) and the resultant mechanical activation
(a) of a Hill-type muscle model.  The activation / deactivation time
constants are state-dependent, following Winters & Stark (1988).

    da/dt = (u − a) / τ(u, a)

where:
    τ_act   = 15 ms   (activation time constant)
    τ_deact = 50 ms   (deactivation time constant)

    u > a  →  τ = τ_act  × (0.5 + 1.5·a)   [faster when already active]
    u ≤ a  →  τ = τ_deact / (0.5 + 1.5·a)   [slower when near resting]

References
----------
* Winters, J. M. & Stark, L. (1988). Estimated mechanical properties of
  synergistic muscles involved in movements of a variety of human joints.
  *Journal of Biomechanics*, 21(12), 1027-1041.
* Thelen, D. G. (2003). Adjustment of muscle mechanics model parameters
  to simulate dynamic contractions in older adults. *Journal of
  Biomechanical Engineering*, 125(1), 70-77.
* Zajac, F. E. (1989). Muscle and tendon: Properties, models, scaling, and
  application to biomechanics and motor control. *Critical Reviews in
  Biomedical Engineering*, 17(4), 359-411.
"""

from __future__ import annotations

import numpy as np
from typing import Union

# ── Time constants (SI: seconds) ───────────────────────────────────────────
TAU_ACT: float = 0.015    # 15 ms  – activation
TAU_DEACT: float = 0.050  # 50 ms  – deactivation


def _tau(
    excitation: float,
    activation: float,
    tau_act: float = TAU_ACT,
    tau_deact: float = TAU_DEACT,
) -> float:
    """Compute the state-dependent time constant τ(u, a).

    Parameters
    ----------
    excitation : float
        Neural excitation u ∈ [0, 1].
    activation : float
        Current mechanical activation a ∈ [0, 1].
    tau_act : float
        Base activation time constant in seconds.
    tau_deact : float
        Base deactivation time constant in seconds.

    Returns
    -------
    float
        Effective time constant in seconds.
    """
    if excitation > activation:
        return tau_act * (0.5 + 1.5 * activation)
    else:
        denom = 0.5 + 1.5 * activation
        return tau_deact / denom


def step_activation(
    a_current: float,
    excitation: float,
    dt: float,
    tau_act: float = TAU_ACT,
    tau_deact: float = TAU_DEACT,
) -> float:
    """Advance activation by one forward-Euler time step.

    Parameters
    ----------
    a_current : float
        Current activation level a ∈ [0, 1].
    excitation : float
        Neural excitation u ∈ [0, 1].
    dt : float
        Time step in seconds.
    tau_act : float
        Base activation time constant in seconds.
    tau_deact : float
        Base deactivation time constant in seconds.

    Returns
    -------
    float
        Updated activation a_next, clamped to [0, 1].
    """
    tau = _tau(excitation, a_current, tau_act, tau_deact)
    da_dt = (excitation - a_current) / tau
    a_next = a_current + da_dt * dt
    return float(np.clip(a_next, 0.0, 1.0))


def compute_activation_trace(
    excitation_trace: Union[np.ndarray, list],
    dt: float,
    a_init: float = 0.0,
    tau_act: float = TAU_ACT,
    tau_deact: float = TAU_DEACT,
) -> np.ndarray:
    """Integrate the activation ODE over a full excitation time series.

    Parameters
    ----------
    excitation_trace : array-like, shape (N,)
        Neural excitation signal u(t) sampled at interval *dt*.
    dt : float
        Sampling interval in seconds.
    a_init : float
        Initial activation at t = 0.
    tau_act : float
        Base activation time constant in seconds.
    tau_deact : float
        Base deactivation time constant in seconds.

    Returns
    -------
    np.ndarray, shape (N,)
        Activation trace a(t).
    """
    u = np.asarray(excitation_trace, dtype=np.float64)
    n = len(u)
    a = np.empty(n, dtype=np.float64)
    a[0] = a_init

    for i in range(1, n):
        a[i] = step_activation(a[i - 1], u[i], dt, tau_act, tau_deact)

    return a


def compute_steady_state_activation(excitation: float) -> float:
    """Return the steady-state activation for a constant excitation.

    At steady state da/dt = 0, which implies a = u regardless of the
    time-constant formulation.

    Parameters
    ----------
    excitation : float
        Constant neural excitation u ∈ [0, 1].

    Returns
    -------
    float
        Steady-state activation (equals *excitation*).
    """
    return float(excitation)


# ── Standalone test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Step response: excitation jumps from 0 → 0.5 at t = 0
    dt = 0.001  # 1 ms integration step
    duration_s = 0.300  # 300 ms window
    n_steps = int(duration_s / dt)

    excitation_trace = np.full(n_steps, 0.5)
    activation_trace = compute_activation_trace(excitation_trace, dt, a_init=0.0)

    target = compute_steady_state_activation(0.5)
    threshold_90 = 0.9 * target

    # Find time to reach 90% of steady-state
    reached_idx = np.argmax(activation_trace >= threshold_90)
    if activation_trace[reached_idx] >= threshold_90:
        t_90 = reached_idx * dt * 1000  # convert to ms
    else:
        t_90 = float("nan")

    print("=" * 55)
    print("Activation Dynamics – Step Response Test")
    print("=" * 55)
    print(f"  Excitation step    : 0.0 → 0.5 at t = 0")
    print(f"  τ_act              : {TAU_ACT * 1000:.1f} ms")
    print(f"  τ_deact            : {TAU_DEACT * 1000:.1f} ms")
    print(f"  Steady-state a*    : {target:.3f}")
    print(f"  90% target         : {threshold_90:.3f}")
    print(f"  Time to 90%        : {t_90:.1f} ms")
    print()
    print("  Sample activation values:")
    for t_ms in [0, 5, 10, 20, 50, 100, 200, 300]:
        idx = min(int(t_ms / (dt * 1000)), n_steps - 1)
        print(f"    t = {t_ms:>4d} ms  →  a = {activation_trace[idx]:.4f}")
    print("=" * 55)
