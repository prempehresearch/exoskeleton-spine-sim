"""
body_params.py
--------------
Anthropometric parameters for musculoskeletal simulation of surgical postures.

Supports:
  - Default 50th-percentile male/female cohorts (static model, backward compat)
  - Custom anthropometrics via compute_subject_params() (dynamic model + web tool)
  - Extensor muscles (literature values)
  - Antagonist muscles for co-contraction (rectus abdominis, obliques)
  - Angle-dependent moment arms (Jorgensen et al. 2003)
  - Segment moments of inertia for dynamic simulation
  - Optimal fiber lengths for Hill-type muscle model

Sources:
  - de Leva (1996) – segment mass fractions (male & female)
  - Winter (2009)  – segment centre-of-mass ratios
  - Macintosh & Bogduk (1987) – lumbar extensor PCSA & moment arms
  - McGill et al. (1996) – trunk muscle force estimation
  - Granata & Marras (2000) – co-contraction levels during trunk loading
  - Jorgensen et al. (2003) – angle-dependent extensor moment arms
  - Thelen (2003) – muscle fiber parameters for Hill model
"""

import os
import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Global constants (backward compatible)
# ══════════════════════════════════════════════════════════════════════════════

BODY_MASS_KG = 80.0          # kg  (50th percentile male)
G = 9.81                     # m/s²

# ── Segment mass fractions ────────────────────────────────────────────────────
# de Leva (1996) – male values (female values in SEX_PARAMS below)
TRUNK_FRACTION = 0.497       # combined HAT
HEAD_FRACTION = 0.0694
UPPER_ARM_FRACTION = 0.0280 * 2
FOREARM_FRACTION = 0.0160 * 2
HAND_FRACTION = 0.0061 * 2

THORAX_ABDOMEN_FRACTION = (TRUNK_FRACTION - HEAD_FRACTION
                           - UPPER_ARM_FRACTION - FOREARM_FRACTION
                           - HAND_FRACTION)

TRUNK_MASS      = BODY_MASS_KG * THORAX_ABDOMEN_FRACTION
HEAD_MASS       = BODY_MASS_KG * HEAD_FRACTION
ARMS_MASS       = BODY_MASS_KG * (UPPER_ARM_FRACTION + FOREARM_FRACTION + HAND_FRACTION)
INSTRUMENT_MASS = 1.0        # kg (retractors, tools)

# ── Segment centre-of-mass positions from L4-L5 joint (m) ────────────────────
# Reference height: 1.77 m (50th percentile male, CDC)
TRUNK_COM_DIST      = 0.30
HEAD_COM_DIST       = 0.58
ARMS_COM_DIST       = 0.45
INSTRUMENT_COM_DIST = 0.55

# L4-L5 disc area for pressure calculation
DISC_AREA_L4L5 = 18.0e-4    # m² (~18 cm²) – Sato et al. (1999)

# ── Second-level (L5-S1) parameters ─────────────────────────────────────────
# L5-S1 is one vertebral level below L4-L5, so the superior-segment lever arms
# are ~3.5 cm longer (mean lumbar vertebral body + disc height); it is the
# spine-to-pelvis transfer point and carries higher load. Its endplate is
# inclined at the sacral slope (~40°, Legaye/standing radiographic norms),
# which redirects a large fraction of the trunk load into ANTERIOR SHEAR — the
# hallmark biomechanical difference from the near-horizontal L4-L5 disc.
LEVEL_PARAMS = {
    'L4L5': dict(com_offset_m=0.000, disc_area_m2=18.0e-4, endplate_tilt_deg=0.0),
    'L5S1': dict(com_offset_m=0.035, disc_area_m2=18.0e-4, endplate_tilt_deg=40.0),
}
SACRAL_SLOPE_DEG = 40.0     # S1 endplate inclination, standing neutral (40.6 ± 8.5°)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Exoskeleton
# ══════════════════════════════════════════════════════════════════════════════

EXO_ACTIVATION_ANGLE_DEG = 15.0
EXO_PEAK_TORQUE_NM = 25.0
EXO_PEAK_ANGLE_DEG = 45.0


def compute_exo_torque(flexion_deg: float,
                       peak_torque_nm: float = EXO_PEAK_TORQUE_NM,
                       activation_deg: float = EXO_ACTIVATION_ANGLE_DEG,
                       peak_angle_deg: float = EXO_PEAK_ANGLE_DEG) -> float:
    """Return assistive torque [Nm] from a passive exoskeleton.

    Parameters are configurable for the web tool (different exo devices).
    Default signature is backward compatible.
    """
    if flexion_deg <= activation_deg:
        return 0.0
    slope = peak_torque_nm / (peak_angle_deg - activation_deg)
    return min(slope * (flexion_deg - activation_deg), peak_torque_nm)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Extensor muscles (backward compatible — unchanged API)
# ══════════════════════════════════════════════════════════════════════════════

def _fallback_params():
    """Literature-based fallback (Macintosh & Bogduk 1987; McGill et al. 1996)."""
    MAX_STRESS = 0.60e6  # Pa

    moment_arms = {
        'iliocostalis_lumborum':     0.060,
        'longissimus_thoracis':      0.052,
        'multifidus_L4':             0.032,
        'multifidus_L5':             0.030,
        'multifidus_L3':             0.034,
        'quadratus_lumborum':        0.055,
        'iliocostalis_thoracis':     0.080,
        'longissimus_thoracis_pars': 0.068,
    }
    pcsa = {
        'iliocostalis_lumborum':     8.52e-4,
        'longissimus_thoracis':      7.93e-4,
        'multifidus_L4':             4.70e-4,
        'multifidus_L5':             5.10e-4,
        'multifidus_L3':             3.80e-4,
        'quadratus_lumborum':        3.50e-4,
        'iliocostalis_thoracis':     6.20e-4,
        'longissimus_thoracis_pars': 5.80e-4,
    }
    max_forces = {m: pcsa[m] * MAX_STRESS for m in pcsa}
    return moment_arms, max_forces, None


MOMENT_ARMS, MAX_MUSCLE_FORCES, _ = _fallback_params()
MUSCLE_SOURCE = 'Macintosh & Bogduk (1987); McGill et al. (1996)'


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3B: Full 3D muscle architecture (NEW — 22 bilateral muscles)
# ══════════════════════════════════════════════════════════════════════════════
# Sources:
#   McGill SM (1991) Electromyographic activity of the abdominal and low back
#     musculature during the generation of isometric and dynamic axial trunk
#     torque. J Orthop Res 9(1):91-103.
#   Stokes IAF, Gardner-Morse M (1999) Quantitative anatomy of the lumbar
#     musculature. J Biomech 32(3):311-316.
#   Bogduk N, Macintosh JE, Pearcy MJ (1992) A universal model of the lumbar
#     back muscles in the upright position. Spine 17(8):897-913.
#   Macintosh JE, Bogduk N (1987) The morphology of the lumbar erector spinae.
#     Spine 12(7):658-668.
#
# Convention:
#   Sagittal:   positive = extension moment arm (extensor muscles)
#   Frontal:    positive = left lateral bend (left-side muscles)
#   Transverse: positive = left axial rotation
#
# Each muscle has a '_L' (left) and '_R' (right) variant.
# Frontal and transverse arms are mirrored (sign-flipped) for R vs L.

MAX_STRESS_PA = 0.46e6  # Pa — specific tension for all muscles (Bogduk et al., 1992)

# 3D moment arms: (sagittal_m, frontal_m, transverse_m)
# Sign convention: extensors have positive sagittal arm,
#                  left-side muscles have positive frontal arm.
_MUSCLE_3D_TEMPLATE = {
    # ── Extensors ──────────────────────────────────────────────────────────
    # Source: Macintosh & Bogduk (1987); Stokes & Gardner-Morse (1999)
    'iliocostalis_lumborum': {
        'r_sag': 0.060, 'r_fro': 0.065, 'r_trans': 0.015,
        'pcsa': 8.52e-4, 'role': 'extensor',
    },
    'longissimus_thoracis': {
        'r_sag': 0.052, 'r_fro': 0.030, 'r_trans': 0.010,
        'pcsa': 7.93e-4, 'role': 'extensor',
    },
    'multifidus_L3': {
        'r_sag': 0.034, 'r_fro': 0.015, 'r_trans': 0.020,
        'pcsa': 3.80e-4, 'role': 'extensor',
    },
    'multifidus_L4': {
        'r_sag': 0.032, 'r_fro': 0.015, 'r_trans': 0.020,
        'pcsa': 4.70e-4, 'role': 'extensor',
    },
    'multifidus_L5': {
        'r_sag': 0.030, 'r_fro': 0.015, 'r_trans': 0.020,
        'pcsa': 5.10e-4, 'role': 'extensor',
    },
    'quadratus_lumborum': {
        'r_sag': 0.055, 'r_fro': 0.070, 'r_trans': 0.005,
        'pcsa': 3.50e-4, 'role': 'extensor',
    },
    'iliocostalis_thoracis': {
        'r_sag': 0.080, 'r_fro': 0.065, 'r_trans': 0.015,
        'pcsa': 6.20e-4, 'role': 'extensor',
    },
    'longissimus_thoracis_pars': {
        'r_sag': 0.068, 'r_fro': 0.035, 'r_trans': 0.012,
        'pcsa': 5.80e-4, 'role': 'extensor',
    },
    # ── Flexors / Obliques ─────────────────────────────────────────────────
    # Source: McGill (1991); Stokes & Gardner-Morse (1999)
    'rectus_abdominis': {
        'r_sag': -0.100, 'r_fro': 0.000, 'r_trans': 0.000,
        'pcsa': 5.40e-4, 'role': 'flexor',
    },
    'external_oblique': {
        'r_sag': -0.045, 'r_fro': 0.040, 'r_trans': 0.035,
        'pcsa': 5.70e-4, 'role': 'oblique',   # per side (bilateral total = 11.4 cm²)
    },
    'internal_oblique': {
        'r_sag': -0.043, 'r_fro': 0.038, 'r_trans': -0.030,
        'pcsa': 5.50e-4, 'role': 'oblique',   # per side (bilateral total = 11.0 cm²)
    },
    # ── Psoas (hip flexor with lateral stabilization) ─────────────────────
    # Source: Bogduk et al. (1992)
    'psoas_major': {
        'r_sag': -0.025, 'r_fro': 0.030, 'r_trans': 0.000,
        'pcsa': 4.50e-4, 'role': 'flexor',
    },
}


def _build_bilateral_muscles():
    """Expand unilateral template into bilateral (L/R) muscle dict.

    Left-side muscles get the template values directly.
    Right-side muscles get mirrored frontal and transverse arms.
    Rectus abdominis is midline — no L/R split.

    Returns
    -------
    dict : {muscle_name: {'r_3d': (sag, fro, trans), 'F_max': float, 'role': str}}
    """
    muscles = {}
    for name, props in _MUSCLE_3D_TEMPLATE.items():
        r_sag = props['r_sag']
        r_fro = props['r_fro']
        r_trans = props['r_trans']
        f_max = props['pcsa'] * MAX_STRESS_PA
        role = props['role']

        if name == 'rectus_abdominis':
            # Midline muscle — no bilateral split
            muscles[name] = {
                'r_3d': (r_sag, r_fro, r_trans),
                'F_max': f_max * 2,  # both sides combined
                'role': role,
            }
        else:
            # Left side
            muscles[f'{name}_L'] = {
                'r_3d': (r_sag, r_fro, r_trans),
                'F_max': f_max,
                'role': role,
            }
            # Right side — mirror frontal and transverse
            muscles[f'{name}_R'] = {
                'r_3d': (r_sag, -r_fro, -r_trans),
                'F_max': f_max,
                'role': role,
            }
    return muscles


MUSCLE_3D = _build_bilateral_muscles()
"""Complete 3D muscle architecture: 23 muscles (11 bilateral pairs + 1 midline).

Each entry: {'r_3d': (sag, fro, trans), 'F_max': float, 'role': str}
"""

# Convenience accessors for the 3D model
MUSCLE_3D_NAMES = list(MUSCLE_3D.keys())
N_MUSCLES_3D = len(MUSCLE_3D_NAMES)
MOMENT_ARMS_3D = {m: v['r_3d'] for m, v in MUSCLE_3D.items()}
MAX_FORCES_3D = {m: v['F_max'] for m, v in MUSCLE_3D.items()}
MUSCLE_ROLES_3D = {m: v['role'] for m, v in MUSCLE_3D.items()}

# Name mapping: full bilateral name → base name (for Hill model lookups)
MUSCLE_3D_TO_BASE = {}
for name in MUSCLE_3D_NAMES:
    for suffix in ('_L', '_R'):
        if name.endswith(suffix):
            MUSCLE_3D_TO_BASE[name] = name[:-len(suffix)]
            break
    else:
        MUSCLE_3D_TO_BASE[name] = name  # midline (rectus_abdominis)


def get_extensor_names_3d():
    """Return names of all extensor muscles in the 3D model."""
    return [m for m, v in MUSCLE_3D.items() if v['role'] == 'extensor']


def get_all_muscle_names_3d():
    """Return names of all muscles in the 3D model."""
    return list(MUSCLE_3D.keys())


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Antagonist muscles for co-contraction (LEGACY — backward compat)
# ══════════════════════════════════════════════════════════════════════════════
# NOTE: The antagonists are now fully integrated into MUSCLE_3D above.
# These dicts are kept for backward compatibility with the 2D pipeline.
# Sources: McGill (1991); Granata & Marras (2000); Stokes & Gardner-Morse (2001)

ANTAGONIST_MOMENT_ARMS = {
    'rectus_abdominis':     0.100,    # m — anterior to L4-L5 (McGill 1991)
    'external_oblique':     0.045,    # m — bilateral (Stokes & Gardner-Morse 2001)
    'internal_oblique':     0.043,    # m — bilateral (Stokes & Gardner-Morse 2001)
}

ANTAGONIST_MAX_FORCES = {
    'rectus_abdominis':     324.0,    # N — PCSA 5.4 cm² × 0.6 MPa max stress
    'external_oblique':     684.0,    # N — PCSA 11.4 cm² × 0.6 MPa, bilateral
    'internal_oblique':     660.0,    # N — PCSA 11.0 cm² × 0.6 MPa, bilateral
}

# Co-contraction level as fraction of MVC — increases with task demands
# Based on Granata & Marras (2000): 5–15% of MVC during sustained flexion
CO_CONTRACTION_BASE_PCT = 5.0       # % MVC at low flexion angles
CO_CONTRACTION_MAX_PCT = 15.0       # % MVC at high flexion / fast movements
CO_CONTRACTION_VELOCITY_GAIN = 0.5  # additional % per deg/s of trunk velocity


def compute_cocontraction_level(flexion_deg: float,
                                flex_velocity_deg_s: float = 0.0,
                                s_cc: float = 1.0) -> float:
    """Compute antagonist co-contraction as fraction of MVC [0–1].

    Co-contraction increases linearly with flexion angle and trunk velocity,
    clamped between base (5%) and max (15%) of MVC.

    References:
        Granata KP, Marras WS (2000) Cost-benefit of muscle cocontraction
        in protecting against spinal instability. Spine 25(11):1398–1404.

    Parameters
    ----------
    s_cc : float, optional
        Per-subject co-contraction scale multiplier (recruitment-strategy
        nuisance parameter, see nested_monte_carlo_spec.md Section 1a).
        Default 1.0 reproduces the original behavior exactly, including
        the original 15% MVC ceiling. When s_cc > 1.0 the ceiling is
        raised to 25% MVC to allow representing the "high co-contraction
        responder" subgroup documented in EMG classification studies,
        without altering the neutral-default code path at all.
    """
    # Angle contribution: scales linearly from 5° (low) to 50° (high)
    angle_factor = np.clip((flexion_deg - 5.0) / 45.0, 0.0, 1.0)
    angle_pct = CO_CONTRACTION_BASE_PCT + angle_factor * (
        CO_CONTRACTION_MAX_PCT - CO_CONTRACTION_BASE_PCT)

    # Velocity contribution
    velocity_pct = abs(flex_velocity_deg_s) * CO_CONTRACTION_VELOCITY_GAIN

    total_pct = angle_pct + velocity_pct
    total_pct_scaled = total_pct * s_cc

    # Ceiling: unchanged (15%) at neutral default; raised to 25% only when
    # s_cc scales activation upward, per spec Section 1a.
    ceiling = CO_CONTRACTION_MAX_PCT if s_cc <= 1.0 else 25.0
    total_pct_scaled = np.clip(total_pct_scaled, 0.0, ceiling)
    return total_pct_scaled / 100.0


def compute_cocontraction_forces(flexion_deg: float,
                                 flex_velocity_deg_s: float = 0.0) -> dict:
    """Compute antagonist muscle forces [N] due to co-contraction.

    Returns dict of {muscle_name: force_N}.
    """
    cc_level = compute_cocontraction_level(flexion_deg, flex_velocity_deg_s)
    return {m: cc_level * ANTAGONIST_MAX_FORCES[m]
            for m in ANTAGONIST_MAX_FORCES}


def compute_cocontraction_compression(flexion_deg: float,
                                      flex_velocity_deg_s: float = 0.0) -> float:
    """Total additional compressive force [N] from antagonist co-contraction.

    Antagonist muscles pull anteriorly but their line of action is nearly
    vertical, so ~92% of their force adds to disc compression (same
    muscle_shear_fraction = 0.08 as extensors).
    """
    forces = compute_cocontraction_forces(flexion_deg, flex_velocity_deg_s)
    return sum(forces.values()) * 0.92


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Angle-dependent moment arms (NEW)
# ══════════════════════════════════════════════════════════════════════════════
# Source: Jorgensen MJ et al. (2003) Sagittal plane moment arms of the
# trunk extensor muscles as a function of lumbar flexion. In: Proc. HFES.
#
# Moment arms change ~10-15% across the range of motion. Modeled as a
# second-order polynomial fit.

def compute_moment_arm_at_angle(base_moment_arm_m: float,
                                flexion_deg: float) -> float:
    """Adjust a muscle's moment arm for the current trunk flexion angle.

    Based on Jorgensen et al. (2003): extensor moment arms increase slightly
    with flexion up to ~30°, then decrease at higher angles.

    The polynomial coefficients are normalized so that at 0° the multiplier
    is 1.0 (returns the base moment arm unchanged).

    Parameters
    ----------
    base_moment_arm_m : float
        The reference moment arm at neutral (0°) position [m]
    flexion_deg : float
        Current trunk flexion angle [degrees]

    Returns
    -------
    float : adjusted moment arm [m]
    """
    # Normalized polynomial: peaks at ~25° with +12% gain, drops to -8% at 60°
    # Fit from Jorgensen et al. (2003) Fig 3
    theta = np.clip(flexion_deg, 0.0, 70.0)
    multiplier = 1.0 + 0.0096 * theta - 0.000192 * theta**2
    return base_moment_arm_m * multiplier


def get_angle_dependent_moment_arms(flexion_deg: float) -> dict:
    """Return all extensor moment arms adjusted for current flexion angle."""
    return {m: compute_moment_arm_at_angle(r, flexion_deg)
            for m, r in MOMENT_ARMS.items()}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Segment inertia for dynamic simulation (NEW)
# ══════════════════════════════════════════════════════════════════════════════
# Source: de Leva (1996) – segment radii of gyration
# Moment of inertia = mass × (radius_of_gyration × segment_length)²

# Radii of gyration as fraction of segment length (de Leva 1996, male)
ROG_TRUNK = 0.44        # thorax+abdomen about proximal end
ROG_HEAD  = 0.36        # head about C7-T1
ROG_ARMS  = 0.37        # upper arm about shoulder (simplified)

# Reference segment lengths for 1.77 m male (m)
REF_TRUNK_LENGTH = 0.42
REF_HEAD_LENGTH  = 0.24
REF_ARM_LENGTH   = 0.28


def compute_segment_inertias(body_mass_kg: float = BODY_MASS_KG,
                             height_m: float = 1.77) -> dict:
    """Compute segment moments of inertia [kg·m²] about L4-L5.

    Uses the parallel axis theorem: I_L4L5 = I_com + m × d²
    where d is the distance from the segment CoM to L4-L5.

    Scaled by body mass and height relative to reference (1.77 m male).
    """
    height_scale = height_m / 1.77

    trunk_length = REF_TRUNK_LENGTH * height_scale
    head_length = REF_HEAD_LENGTH * height_scale
    arm_length = REF_ARM_LENGTH * height_scale

    thorax_abdomen_frac = (TRUNK_FRACTION - HEAD_FRACTION
                           - UPPER_ARM_FRACTION - FOREARM_FRACTION
                           - HAND_FRACTION)
    trunk_mass = body_mass_kg * thorax_abdomen_frac
    head_mass = body_mass_kg * HEAD_FRACTION
    arms_mass = body_mass_kg * (UPPER_ARM_FRACTION + FOREARM_FRACTION
                                + HAND_FRACTION)

    trunk_com_d = TRUNK_COM_DIST * height_scale
    head_com_d = HEAD_COM_DIST * height_scale
    arms_com_d = ARMS_COM_DIST * height_scale

    # I_com for each segment
    I_trunk_com = trunk_mass * (ROG_TRUNK * trunk_length) ** 2
    I_head_com = head_mass * (ROG_HEAD * head_length) ** 2
    I_arms_com = arms_mass * (ROG_ARMS * arm_length) ** 2

    # Parallel axis theorem to L4-L5
    I_trunk = I_trunk_com + trunk_mass * trunk_com_d ** 2
    I_head = I_head_com + head_mass * head_com_d ** 2
    I_arms = I_arms_com + arms_mass * arms_com_d ** 2

    I_total = I_trunk + I_head + I_arms

    return {
        'I_trunk_kgm2': I_trunk,
        'I_head_kgm2':  I_head,
        'I_arms_kgm2':  I_arms,
        'I_total_kgm2': I_total,
    }


# Viscous damping coefficient at L4-L5 [Nm·s/rad]
# Source: McGill SM, Seguin JP, Bennett G (1994) Passive stiffness of the
# lumbar torso. J Biomechanics 27(12):1423-1441.
VISCOUS_DAMPING_NMS_RAD = 1.5


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: Optimal fiber lengths for Hill muscle model (NEW)
# ══════════════════════════════════════════════════════════════════════════════
# Source: Thelen (2003); Delp et al. (1990); Ward et al. (2009)
# Optimal fiber length = fiber length at which the muscle produces peak
# isometric force (plateau of the force-length curve).

OPTIMAL_FIBER_LENGTHS = {
    'iliocostalis_lumborum':     0.100,    # m – Ward et al. (2009)
    'longissimus_thoracis':      0.098,    # m
    'multifidus_L3':             0.066,    # m
    'multifidus_L4':             0.058,    # m
    'multifidus_L5':             0.052,    # m
    'quadratus_lumborum':        0.087,    # m
    'iliocostalis_thoracis':     0.130,    # m
    'longissimus_thoracis_pars': 0.112,    # m
}

ANTAGONIST_OPTIMAL_FIBER_LENGTHS = {
    'rectus_abdominis':     0.306,    # m – long muscle (Ward et al. 2009)
    'external_oblique':     0.138,    # m – bilateral effective length
    'internal_oblique':     0.100,    # m – bilateral effective length
}

# Unified fiber lengths for 3D model (combines extensors + antagonists)
OPTIMAL_FIBER_LENGTHS_ALL = {
    **OPTIMAL_FIBER_LENGTHS,
    **ANTAGONIST_OPTIMAL_FIBER_LENGTHS,
    'psoas_major':              0.104,    # m – Ward et al. (2009)
}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: Custom subject parameterization (NEW — for web tool)
# ══════════════════════════════════════════════════════════════════════════════

# Sex-specific mass fractions from de Leva (1996)
SEX_PARAMS = {
    'male': {
        'trunk_fraction':     0.497,
        'head_fraction':      0.0694,
        'upper_arm_fraction': 0.0280 * 2,
        'forearm_fraction':   0.0160 * 2,
        'hand_fraction':      0.0061 * 2,
        'ref_height_m':       1.77,
        'ref_mass_kg':        80.0,
        'rog_trunk':          0.44,
        'rog_head':           0.36,
        'rog_arms':           0.37,
    },
    'female': {
        'trunk_fraction':     0.493,
        'head_fraction':      0.0668,
        'upper_arm_fraction': 0.0255 * 2,
        'forearm_fraction':   0.0138 * 2,
        'hand_fraction':      0.0056 * 2,
        'ref_height_m':       1.63,
        'ref_mass_kg':        65.0,
        'rog_trunk':          0.44,
        'rog_head':           0.36,
        'rog_arms':           0.37,
    },
}


def compute_subject_params(body_mass_kg: float,
                           height_m: float,
                           sex: str = 'male') -> dict:
    """Compute all anthropometric parameters for a custom subject.

    This is the main entry point for the web tool. Given a surgeon's
    body mass, height, and sex, it returns a complete parameter dict
    that can be passed to the simulation pipeline.

    Parameters
    ----------
    body_mass_kg : float
        Subject body mass [kg]
    height_m : float
        Subject standing height [m]
    sex : str
        'male' or 'female' — selects sex-specific mass fractions

    Returns
    -------
    dict with keys:
        'body_mass_kg', 'height_m', 'sex',
        'trunk_mass', 'head_mass', 'arms_mass',
        'trunk_com_dist', 'head_com_dist', 'arms_com_dist',
        'instrument_com_dist',
        'segment_inertias' (dict),
        'disc_area_m2',
        'muscle_force_scale' (float — scales max forces for body size),
    """
    sp = SEX_PARAMS[sex]
    height_scale = height_m / sp['ref_height_m']

    thorax_abd_frac = (sp['trunk_fraction'] - sp['head_fraction']
                       - sp['upper_arm_fraction'] - sp['forearm_fraction']
                       - sp['hand_fraction'])

    trunk_mass = body_mass_kg * thorax_abd_frac
    head_mass = body_mass_kg * sp['head_fraction']
    arms_mass = body_mass_kg * (sp['upper_arm_fraction']
                                + sp['forearm_fraction']
                                + sp['hand_fraction'])

    # Scale CoM distances by height ratio
    trunk_com_d = TRUNK_COM_DIST * height_scale
    head_com_d = HEAD_COM_DIST * height_scale
    arms_com_d = ARMS_COM_DIST * height_scale
    instr_com_d = INSTRUMENT_COM_DIST * height_scale

    # Muscle force scaling: larger subjects have proportionally stronger muscles
    # Approximation: force ~ body_mass^(2/3) (allometric scaling)
    mass_scale = (body_mass_kg / sp['ref_mass_kg']) ** (2.0 / 3.0)

    # Disc area scales with body size (Natarajan et al. 1999)
    disc_area = DISC_AREA_L4L5 * (body_mass_kg / sp['ref_mass_kg']) ** 0.4

    # Segment inertias
    inertias = compute_segment_inertias(body_mass_kg, height_m)

    return {
        'body_mass_kg':        body_mass_kg,
        'height_m':            height_m,
        'sex':                 sex,
        'trunk_mass':          trunk_mass,
        'head_mass':           head_mass,
        'arms_mass':           arms_mass,
        'trunk_com_dist':      trunk_com_d,
        'head_com_dist':       head_com_d,
        'arms_com_dist':       arms_com_d,
        'instrument_com_dist': instr_com_d,
        'segment_inertias':    inertias,
        'disc_area_m2':        disc_area,
        'muscle_force_scale':  mass_scale,
    }
