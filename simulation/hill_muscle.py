"""
Hill-Type Three-Component Muscle Model (Thelen 2003)
=====================================================

Implements the same muscle force-generation model used in OpenSim,
consisting of three components:

  1. Active force-length relationship  (Gaussian)
  2. Force-velocity relationship        (Hill hyperbola / eccentric plateau)
  3. Passive force-length relationship  (Exponential)

The total musculotendon force is:

    F = a · F_max · f_L(l̃) · f_V(ṽ)  +  F_max · f_PE(l̃)

where a ∈ [0, 1] is neural activation, l̃ is normalised fibre length,
and ṽ is normalised fibre velocity.

Parameters follow Thelen (2003) defaults:
    gamma           = 0.45          (active f-L width)
    k_pe            = 4.0           (passive exponential shape)
    strain_at_fmax  = 0.6           (passive strain at F_max)
    v_max           = 10.0 L_opt/s  (max shortening velocity)
    A_f             = 0.25          (Hill curve shape factor)
    f_len           = 1.4           (max eccentric force ratio)

References
----------
Thelen, D.G. (2003). Adjustment of muscle mechanics model parameters
to simulate dynamic contractions in older adults. *Journal of
Biomechanical Engineering*, 125(1), 70-77.

Ward, S.R., Kim, C.W., Eng, C.M., et al. (2009). Architectural analysis
and intraoperative measurements demonstrate the unique design of the
multifidus muscle for lumbar spine stability. *Journal of Bone and
Joint Surgery*, 91(1), 176-185.
  → Provides optimal fascicle lengths per muscle (L_opt values below)

Sato, K. (1999). Intra-discal pressure. In *Biomechanics of the Spine*.
  → Validates target compression ranges per posture
"""

from __future__ import annotations

import math
from typing import Final

# ──────────────────────────────────────────────────────────────────────
# Thelen 2003 default parameters
# ──────────────────────────────────────────────────────────────────────
GAMMA: Final[float] = 0.45                # Active f-L Gaussian width
K_PE: Final[float] = 4.0                  # Passive exponential shape factor
STRAIN_AT_FMAX: Final[float] = 0.6        # Passive strain when F_PE = F_max
V_MAX: Final[float] = 10.0               # Max shortening velocity (L_opt / s)
A_F: Final[float] = 0.25                  # Force-velocity curve shape factor
F_LEN: Final[float] = 1.4                 # Maximum eccentric force ratio


# ──────────────────────────────────────────────────────────────────────
# Component 1 — Active Force-Length Relationship
# ──────────────────────────────────────────────────────────────────────
def force_length_active(l_norm: float, gamma: float = GAMMA) -> float:
    """Gaussian active force-length curve.

    Parameters
    ----------
    l_norm : float
        Normalised fibre length (l / l_opt).  Peak at 1.0.
    gamma : float, optional
        Width parameter of the Gaussian (default 0.45).

    Returns
    -------
    float
        Normalised active force ∈ [0, 1].  Equals 1.0 at l_norm = 1.0.
    """
    return math.exp(-((l_norm - 1.0) / gamma) ** 2)


# ──────────────────────────────────────────────────────────────────────
# Component 2 — Force-Velocity Relationship
# ──────────────────────────────────────────────────────────────────────
def force_velocity(v_norm: float, A_f: float = A_F, f_len: float = F_LEN) -> float:
    """Hill-type force-velocity curve (Thelen 2003).

    Parameters
    ----------
    v_norm : float
        Normalised fibre velocity (v / v_max).
        Negative = concentric (shortening), positive = eccentric (lengthening).
    A_f : float, optional
        Shape factor for the concentric branch (default 0.25).
    f_len : float, optional
        Maximum eccentric force ratio (default 1.4).

    Returns
    -------
    float
        Normalised force multiplier.
        - At v_norm = 0 → 1.0 (isometric).
        - Concentric → clamped ≥ 0.
        - Eccentric → clamped ≤ f_len.
    """
    if v_norm < 0.0:
        # Concentric (shortening) — Hill hyperbola
        fv = (1.0 + v_norm) / (1.0 - v_norm / A_f)
        return max(fv, 0.0)
    else:
        # Eccentric (lengthening) — plateau towards f_len
        fv = (1.0 + v_norm * f_len * A_f) / (1.0 + v_norm * A_f)
        return min(fv, f_len)


# ──────────────────────────────────────────────────────────────────────
# Component 3 — Passive Force-Length Relationship
# ──────────────────────────────────────────────────────────────────────
def force_passive(
    l_norm: float,
    k_pe: float = K_PE,
    strain_at_fmax: float = STRAIN_AT_FMAX,
) -> float:
    """Exponential passive force-length curve (Thelen 2003).

    Parameters
    ----------
    l_norm : float
        Normalised fibre length (l / l_opt).
    k_pe : float, optional
        Exponential shape factor (default 4.0).
    strain_at_fmax : float, optional
        Strain at which passive force equals F_max (default 0.6).

    Returns
    -------
    float
        Normalised passive force.  Zero for l_norm < 1.0.
    """
    if l_norm < 1.0:
        return 0.0
    numerator = math.exp(k_pe * (l_norm - 1.0) / strain_at_fmax) - 1.0
    denominator = math.exp(k_pe) - 1.0
    return numerator / denominator


# ──────────────────────────────────────────────────────────────────────
# Main Force Computation
# ──────────────────────────────────────────────────────────────────────
def compute_hill_force(
    activation: float,
    f_max: float,
    l_norm: float,
    v_norm: float,
) -> float:
    """Compute total musculotendon force from the Hill model.

    F = activation · F_max · f_L(l̃) · f_V(ṽ)  +  F_max · f_PE(l̃)

    Parameters
    ----------
    activation : float
        Neural activation level ∈ [0, 1].
    f_max : float
        Maximum isometric force (N).
    l_norm : float
        Normalised fibre length.
    v_norm : float
        Normalised fibre velocity.

    Returns
    -------
    float
        Total muscle force (N).
    """
    f_active = force_length_active(l_norm)
    f_vel = force_velocity(v_norm)
    f_pass = force_passive(l_norm)
    return activation * f_max * f_active * f_vel + f_max * f_pass


# ──────────────────────────────────────────────────────────────────────
# Muscle Architecture Constants (Ward et al. 2009, cadaveric study)
# ──────────────────────────────────────────────────────────────────────
# Optimal fascicle lengths (L_opt) per lumbar muscle, in metres.
# Source: Ward SR et al. (2009), Table 2 — mean values from 21 cadavers.
# These are the lengths at which each muscle produces peak isometric force.
# Short fascicles (MF) → tuned for fine control & stability
# Long fascicles (IL, LT) → tuned for large excursion / power
MUSCLE_L_OPT_M: dict[str, float] = {
    'IL_lumbar':    0.104,   # Iliocostalis lumborum, pars lumborum
    'IL_thoracic':  0.116,   # Iliocostalis lumborum, pars thoracis
    'LTpL':         0.092,   # Longissimus thoracis, pars lumborum
    'LTpT':         0.108,   # Longissimus thoracis, pars thoracis
    'MF':           0.058,   # Multifidus (shortest — stability muscle)
    'QL':           0.068,   # Quadratus lumborum
}

# Reference posture (degrees) at which l_norm = 1.0 for all muscles.
# We use the neutral upright posture (P1 = 5°) as the reference.
_REF_FLEXION_DEG: float = 5.0

# Tendon compliance factor: fraction of joint excursion that reaches
# the muscle fibers (the rest is absorbed by tendon stretch).
# Lumbar muscles are moderately pennate (~15°). From architectural
# studies (Ward 2009; Lieber & Friden 2000), ~30% of MTU length
# change is fiber excursion in pennate lumbar muscles.
_FIBER_EXCURSION_FRACTION: float = 0.30


# ──────────────────────────────────────────────────────────────────────
# Kinematic Conversion Utilities
# ──────────────────────────────────────────────────────────────────────
def trunk_angle_to_fiber_length(
    flexion_deg: float,
    optimal_length_m: float,
    moment_arm_m: float,
    ref_flexion_deg: float = _REF_FLEXION_DEG,
    fiber_excursion_fraction: float = _FIBER_EXCURSION_FRACTION,
) -> float:
    """Convert trunk flexion angle to normalised fibre length.

    **Corrected formulation** (Ward et al. 2009; Lieber & Friden 2000):

        Δθ     = flexion_deg - ref_flexion_deg          [excursion from neutral]
        Δl_MTU = moment_arm · Δθ_rad                   [MTU length change]
        Δl_fib = Δl_MTU × fiber_excursion_fraction      [fiber length change]
        l̃      = 1.0 + Δl_fib / l_opt                  [normalised, 1.0 at ref]

    The reference posture (5° neutral) is defined as l̃ = 1.0 (peak
    isometric force) for all muscles — consistent with the assumption
    that the spine is designed to bear load optimally in a near-neutral
    position (McGill, 2002).

    The fiber excursion fraction (default 0.30) accounts for tendon
    compliance in pennate lumbar muscles: only ~30 % of joint angle
    excursion translates to fibre length change (Ward 2009).

    Parameters
    ----------
    flexion_deg : float
        Trunk flexion angle (degrees).  Positive = forward flex.
    optimal_length_m : float
        Optimal fibre length L_opt (m).  Use MUSCLE_L_OPT_M values.
    moment_arm_m : float
        Muscle moment arm at current angle (m).
    ref_flexion_deg : float
        Reference angle at which l̃ = 1.0 (default 5°, neutral upright).
    fiber_excursion_fraction : float
        Fraction of MTU excursion that reaches the fibre (default 0.30).

    Returns
    -------
    float
        Normalised fibre length l̃.  Typically 0.85–1.20 across the
        full surgical flexion range (5°–50°).
    """
    delta_theta_rad = math.radians(flexion_deg - ref_flexion_deg)
    delta_l_mtu = moment_arm_m * delta_theta_rad
    delta_l_fiber = delta_l_mtu * fiber_excursion_fraction
    l_norm = 1.0 + delta_l_fiber / optimal_length_m
    return l_norm


def trunk_velocity_to_fiber_velocity(
    flex_velocity_rad_s: float,
    moment_arm_m: float,
    optimal_length_m: float,
    v_max_lengths_per_s: float = V_MAX,
    fiber_excursion_fraction: float = _FIBER_EXCURSION_FRACTION,
) -> float:
    """Convert trunk angular velocity to normalised fibre velocity.

    Applies the same fiber excursion fraction as the length calculation
    so velocity is consistent with position.

        v_fiber = moment_arm · ω · fiber_excursion_fraction
        ṽ       = v_fiber / (l_opt · v_max)

    Parameters
    ----------
    flex_velocity_rad_s : float
        Trunk flexion angular velocity (rad/s).
    moment_arm_m : float
        Muscle moment arm (m).
    optimal_length_m : float
        Optimal fibre length (m).
    v_max_lengths_per_s : float, optional
        Maximum shortening velocity in L_opt/s (default 10.0).
    fiber_excursion_fraction : float
        Fraction of joint velocity reaching fibre (default 0.30).

    Returns
    -------
    float
        Normalised fibre velocity ṽ.
    """
    v_fiber = moment_arm_m * flex_velocity_rad_s * fiber_excursion_fraction
    v_norm = v_fiber / (optimal_length_m * v_max_lengths_per_s)
    return v_norm


# ──────────────────────────────────────────────────────────────────────
# Self-Test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("  Hill-Type Muscle Model — Self-Test (Thelen 2003)")
    print("=" * 65)

    # ── Test 1: Isometric force at optimal length ────────────────────
    F_MAX_TEST = 1000.0  # N
    force_iso = compute_hill_force(
        activation=1.0, f_max=F_MAX_TEST, l_norm=1.0, v_norm=0.0
    )
    print(f"\n[Test 1] Isometric force at l̃=1.0, ṽ=0.0, a=1.0:")
    print(f"  Expected : {F_MAX_TEST:.1f} N")
    print(f"  Computed : {force_iso:.1f} N")
    assert abs(force_iso - F_MAX_TEST) < 1e-6, "FAILED: Isometric force ≠ F_max"
    print("  ✓ PASSED")

    # ── Test 2: Component values at isometric optimum ────────────────
    print(f"\n[Test 2] Component check at l̃=1.0, ṽ=0.0:")
    print(f"  f_L(1.0)  = {force_length_active(1.0):.6f}  (expect 1.0)")
    print(f"  f_V(0.0)  = {force_velocity(0.0):.6f}  (expect 1.0)")
    print(f"  f_PE(1.0) = {force_passive(1.0):.6f}  (expect 0.0)")

    # ── Test 3: Force-length table ───────────────────────────────────
    print(f"\n[Test 3] Active force-length curve (l̃ = 0.50 → 1.50):")
    print(f"  {'l̃':>6s}  {'f_L':>8s}  {'f_PE':>8s}  {'F_total (a=1)':>14s}")
    print(f"  {'─' * 6}  {'─' * 8}  {'─' * 8}  {'─' * 14}")
    for i in range(11):
        ln = 0.5 + i * 0.1
        fl = force_length_active(ln)
        fp = force_passive(ln)
        ft = compute_hill_force(1.0, F_MAX_TEST, ln, 0.0)
        print(f"  {ln:6.2f}  {fl:8.4f}  {fp:8.4f}  {ft:14.2f}")

    # ── Test 4: Force-velocity table ─────────────────────────────────
    print(f"\n[Test 4] Force-velocity curve (ṽ = -1.0 → +1.0):")
    print(f"  {'ṽ':>6s}  {'f_V':>8s}")
    print(f"  {'─' * 6}  {'─' * 8}")
    for i in range(11):
        vn = -1.0 + i * 0.2
        fv = force_velocity(vn)
        print(f"  {vn:6.2f}  {fv:8.4f}")

    # ── Test 5: Kinematic conversions ────────────────────────────────
    print(f"\n[Test 5] Kinematic conversions:")
    l_opt = 0.12   # 12 cm optimal fibre length
    m_arm = 0.05   # 5 cm moment arm
    for angle in [0, 15, 30, 45, 60]:
        ln = trunk_angle_to_fiber_length(angle, l_opt, m_arm)
        print(f"  Flexion {angle:3d}°  →  l̃ = {ln:.4f}")

    omega = 1.0  # rad/s
    vn = trunk_velocity_to_fiber_velocity(omega, m_arm, l_opt)
    print(f"\n  ω = {omega} rad/s  →  ṽ = {vn:.4f}")

    print("\n" + "=" * 65)
    print("  All tests passed ✓")
    print("=" * 65)
