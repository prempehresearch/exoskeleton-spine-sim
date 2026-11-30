"""
joint_reactions.py
------------------
Computes L4-L5 joint reaction forces (compressive and shear)
from muscle forces and external loads.

Reference frame: disc (intervertebral) coordinate system.
  - Axial direction  = along the spine (L4-L5 disc normal)
  - Shear direction  = perpendicular to spine axis (anterior)

2D mode (legacy):
  Uses total muscle force with a fixed shear fraction.

3D mode (NEW):
  Each muscle's force is decomposed into axial, AP-shear, and ML-shear
  components based on its individual line-of-action angles derived from
  the 3D moment arm geometry.

Key insight (McGill 1997; Norman et al. 1998):
  The erector spinae muscles run nearly parallel to the spine axis.
  Their primary contribution is COMPRESSIVE (axial) loading.

  The weight of superior segments creates BOTH compressive (axial)
  AND shear (transverse) components, projected into the disc frame:
    W_axial  = W_superior × cos(θ)   ← compresses disc
    W_shear  = W_superior × sin(θ)   ← anterior sliding tendency

NIOSH thresholds (1994 revised):
    Action Limit (AL):               3,400 N compressive
    Maximum Permissible Limit (MPL): 6,400 N compressive

References:
  McGill SM. (1997) The biomechanics of low back injury.
  Norman et al. (1998) Cumulative low back trauma.
  Granata & Marras (1995) Trunk loading during asymmetric extensions.
  NIOSH (1994) Applications Manual for the Revised Lifting Equation.
"""

import numpy as np
from model.body_params import (
    TRUNK_FRACTION, HEAD_FRACTION, UPPER_ARM_FRACTION, FOREARM_FRACTION, HAND_FRACTION,
    G, DISC_AREA_L4L5, INSTRUMENT_MASS,
    MUSCLE_3D, MUSCLE_3D_NAMES,
)

# NIOSH thresholds
NIOSH_ACTION_LIMIT_N = 3400.0
NIOSH_MAX_PERMISSIBLE_N = 6400.0

# Fraction of muscle force acting as shear (erector spinae ~5-10° off spine axis)
MUSCLE_SHEAR_FRACTION = 0.08
LINE_OF_ACTION_MODE = 'literature'   # primary; 'moment_arm' = lower bound; 'all_axial' = upper bound
OBLIQUE_COS = float(np.cos(np.radians(45.0)))


def compute_joint_reactions(
    muscle_forces: dict,
    trunk_flexion_deg: float,
    lateral_bend_deg: float = 0.0,
    body_mass_kg: float = 80.0,
) -> dict:
    """
    Compute L4-L5 joint reaction forces in the disc coordinate frame (legacy 2D).

    Parameters
    ----------
    muscle_forces : dict
        {muscle_name: force_N} from static_optimization
    trunk_flexion_deg : float
        Trunk flexion angle from vertical [degrees]
    lateral_bend_deg : float
        Lateral bending angle [degrees]

    Returns
    -------
    dict with compression, shear (anterior + lateral), disc pressure,
         body-weight ratio, NIOSH zone, and total muscle force.
    """
    theta_f = np.radians(trunk_flexion_deg)
    theta_l = np.radians(lateral_bend_deg)

    # Total muscle force (all lumbar extensors)
    F_muscle_total = sum(muscle_forces.values())

    # Compute dynamic segment masses based on the provided body_mass_kg
    thorax_abdomen_fraction = (TRUNK_FRACTION - HEAD_FRACTION - UPPER_ARM_FRACTION - FOREARM_FRACTION - HAND_FRACTION)
    trunk_mass = body_mass_kg * thorax_abdomen_fraction
    head_mass  = body_mass_kg * HEAD_FRACTION
    arms_mass  = body_mass_kg * (UPPER_ARM_FRACTION + FOREARM_FRACTION + HAND_FRACTION)

    # Weight of superior segments above L4-L5
    W_superior = (trunk_mass + head_mass + arms_mass + INSTRUMENT_MASS) * G

    # ── Compressive force (axial, along disc normal) ──────────────────────────
    # Muscles are nearly axial → (1 - shear_fraction) compresses disc
    # Weight axial component → W × cos(θ_flex) × cos(θ_lat)
    F_compression = (F_muscle_total * (1.0 - MUSCLE_SHEAR_FRACTION)
                     + W_superior * np.cos(theta_f) * np.cos(theta_l))

    # ── Anterior shear (perpendicular to disc, sagittal plane) ───────────────
    # Weight shear − opposing muscle shear component
    F_shear_sagittal = abs(W_superior * np.sin(theta_f)
                           - F_muscle_total * MUSCLE_SHEAR_FRACTION * np.cos(theta_f))

    # ── Lateral shear (perpendicular to disc, frontal plane) ─────────────────
    F_shear_lateral = W_superior * np.sin(theta_l)

    # ── Resultant shear ───────────────────────────────────────────────────────
    F_shear_resultant = np.sqrt(F_shear_sagittal**2 + F_shear_lateral**2)

    # ── Intradiscal pressure (Nachemson simplified) ───────────────────────────
    disc_pressure_mpa = F_compression / DISC_AREA_L4L5 / 1e6

    # ── Body weight ratio ─────────────────────────────────────────────────────
    bw_ratio = F_compression / (body_mass_kg * G)

    # ── NIOSH zone ────────────────────────────────────────────────────────────
    if F_compression < NIOSH_ACTION_LIMIT_N:
        niosh_zone = 'GREEN (Below Action Limit)'
    elif F_compression < NIOSH_MAX_PERMISSIBLE_N:
        niosh_zone = 'YELLOW (Action–MPL Range)'
    else:
        niosh_zone = 'RED (Exceeds Max Permissible Limit)'

    return {
        'F_compression_N':      F_compression,
        'F_shear_sagittal_N':   F_shear_sagittal,
        'F_shear_lateral_N':    F_shear_lateral,
        'F_shear_resultant_N':  F_shear_resultant,
        'disc_pressure_MPa':    disc_pressure_mpa,
        'BW_ratio':             bw_ratio,
        'NIOSH_zone':           niosh_zone,
        'F_muscle_total_N':     F_muscle_total,
    }


def compute_joint_reactions_3d(
    muscle_forces: dict,
    trunk_flexion_deg: float,
    lateral_bend_deg: float = 0.0,
    axial_rotation_deg: float = 0.0,
    body_mass_kg: float = 80.0,
    level: str = 'L4L5',
) -> dict:
    """
    Compute L4-L5 joint reaction forces using the full 3D muscle model.

    Each muscle's force is decomposed into disc-frame components based on
    its individual line-of-action geometry (from 3D moment arm vectors).
    This captures the true compressive cost of oblique muscles that the
    legacy model approximated with a fixed 8% shear fraction.

    Parameters
    ----------
    muscle_forces : dict
        {muscle_name: force_N} from run_optimization_3d (all 23 muscles)
    trunk_flexion_deg : float
        Trunk flexion from vertical [degrees]
    lateral_bend_deg : float
        Lateral bend [degrees]
    axial_rotation_deg : float
        Axial rotation [degrees]
    body_mass_kg : float
        Subject body mass [kg]

    Returns
    -------
    dict with:
        'F_compression_N'    : Total axial compression on L4-L5 disc [N]
        'F_shear_AP_N'       : Anterior-posterior shear [N]
        'F_shear_ML_N'       : Medio-lateral shear [N]
        'F_shear_resultant_N': Resultant shear [N]
        'F_torsion_Nm'       : Axial torsion about disc normal [Nm]
        'disc_pressure_MPa'  : Intradiscal pressure [MPa]
        'BW_ratio'           : Compression / body weight
        'NIOSH_zone'         : Traffic-light classification
        'F_muscle_total_N'   : Sum of all muscle forces
        'F_cocontraction_N'  : Total co-contraction force (flexors+obliques)
    """
    theta_f = np.radians(trunk_flexion_deg)
    theta_l = np.radians(lateral_bend_deg)
    theta_r = np.radians(axial_rotation_deg)

    # ── Segment weights ──────────────────────────────────────────────────────
    thorax_abd_frac = (TRUNK_FRACTION - HEAD_FRACTION
                       - UPPER_ARM_FRACTION - FOREARM_FRACTION - HAND_FRACTION)
    trunk_mass = body_mass_kg * thorax_abd_frac
    head_mass  = body_mass_kg * HEAD_FRACTION
    arms_mass  = body_mass_kg * (UPPER_ARM_FRACTION + FOREARM_FRACTION + HAND_FRACTION)
    W_superior = (trunk_mass + head_mass + arms_mass + INSTRUMENT_MASS) * G

    # ── Weight components in disc frame ──────────────────────────────────────
    # The disc normal tilts with flexion and lateral bend.
    # W_axial    = W × cos(θ_f) × cos(θ_l)
    # W_shear_AP = W × sin(θ_f)
    # W_shear_ML = W × sin(θ_l)
    W_compression = W_superior * np.cos(theta_f) * np.cos(theta_l)
    W_shear_AP    = W_superior * np.sin(theta_f)
    W_shear_ML    = W_superior * np.sin(theta_l)

    # Level geometry: L5-S1 endplate is inclined at the sacral slope (~40°),
    # which adds a large baseline ANTERIOR shear (the vertical trunk load
    # resolved along the tilted endplate) — the hallmark load difference from
    # the near-horizontal L4-L5 disc. First-order geometric term; compression
    # remains muscle-dominated. Disc area for pressure is level-specific.
    from model.body_params import LEVEL_PARAMS, DISC_AREA_L4L5 as _DA_DEFAULT
    _lp = LEVEL_PARAMS.get(level, LEVEL_PARAMS['L4L5'])
    _disc_area = _lp['disc_area_m2']
    _tilt = np.radians(_lp['endplate_tilt_deg'])
    if _tilt > 0:
        W_shear_AP = W_shear_AP + W_superior * np.sin(_tilt) * np.cos(theta_f)

    # ── Per-muscle force decomposition ───────────────────────────────────────
    # Each muscle's moment arm vector tells us its line of action.
    # The ratio of frontal/transverse to sagittal arm gives the muscle's
    # angular offset from the spine axis:
    #   cos(α) ≈ 1 / √(1 + (r_fro/r_sag)² + (r_trans/r_sag)²)
    # For near-axial muscles (extensors), this is ~0.92-0.98.
    # For obliques, it can be much lower.
    F_muscle_compression = 0.0
    F_comp_lower = 0.0      # sensitivity: axial share from moment arms (pre-Nov 2026 model)
    F_comp_upper = 0.0    # sensitivity: every muscle along the disc axis
    F_muscle_shear_AP = 0.0
    F_muscle_shear_ML = 0.0
    F_muscle_torsion = 0.0
    F_muscle_total = 0.0
    F_cocontraction = 0.0

    for m_name, m_force in muscle_forces.items():
        if m_force <= 0:
            continue

        F_muscle_total += m_force

        # Get muscle geometry
        if m_name in MUSCLE_3D:
            r_sag, r_fro, r_trans = MUSCLE_3D[m_name]['r_3d']
            role = MUSCLE_3D[m_name]['role']
        else:
            # Fallback for legacy muscle names
            r_sag = 0.05
            r_fro = 0.0
            r_trans = 0.0
            role = 'extensor'

        if role in ('flexor', 'oblique'):
            F_cocontraction += m_force

        # Compute line-of-action angles from moment arms
        r_mag = np.sqrt(r_sag**2 + r_fro**2 + r_trans**2)
        if r_mag < 1e-6:
            cos_axial = 0.92  # fallback
            sin_AP = 0.0
            sin_ML = 0.0
        else:
            # Fraction of force in each direction
            cos_axial = abs(r_sag) / r_mag
            sin_AP = r_fro / r_mag
            sin_ML = r_trans / r_mag
        # Axial (compressive) share from the muscle's line of action, which is
        # independent of its moment arms. Longitudinal muscles act along the disc
        # axis and the obliques at 45 degrees to it (Schultz & Andersson 1981).
        if LINE_OF_ACTION_MODE == 'literature':
            cos_axial = OBLIQUE_COS if role == 'oblique' else 1.0
        elif LINE_OF_ACTION_MODE == 'all_axial':
            cos_axial = 1.0

        # Muscle contributes to compression (axial component)
        F_muscle_compression += m_force * cos_axial
        _lower_cos = (abs(r_sag) / r_mag) if r_mag >= 1e-6 else 0.92
        F_comp_lower += m_force * _lower_cos
        F_comp_upper += m_force

        # AP and ML shear components
        F_muscle_shear_AP += m_force * abs(sin_AP)
        F_muscle_shear_ML += m_force * abs(sin_ML)

        # Torsion contribution: F × r_transverse
        F_muscle_torsion += m_force * abs(r_trans)

    # ── Total joint reactions ────────────────────────────────────────────────
    F_compression = F_muscle_compression + W_compression
    F_shear_AP = abs(W_shear_AP - F_muscle_shear_AP * np.cos(theta_f))
    F_shear_ML = abs(W_shear_ML - F_muscle_shear_ML)
    F_shear_resultant = np.sqrt(F_shear_AP**2 + F_shear_ML**2)

    # ── Intradiscal pressure (level-specific disc area) ──────────────────────
    disc_pressure_mpa = F_compression / _disc_area / 1e6

    # ── Body weight ratio ────────────────────────────────────────────────────
    bw_ratio = F_compression / (body_mass_kg * G)

    # ── NIOSH zone ───────────────────────────────────────────────────────────
    if F_compression < NIOSH_ACTION_LIMIT_N:
        niosh_zone = 'GREEN (Below Action Limit)'
    elif F_compression < NIOSH_MAX_PERMISSIBLE_N:
        niosh_zone = 'YELLOW (Action–MPL Range)'
    else:
        niosh_zone = 'RED (Exceeds Max Permissible Limit)'

    return {
        'F_compression_N':       F_compression,
        'F_compression_lower_N':   F_comp_lower + W_compression,
        'F_compression_upper_N': F_comp_upper + W_compression,
        'F_shear_AP_N':          F_shear_AP,
        'F_shear_ML_N':          F_shear_ML,
        'F_shear_resultant_N':   F_shear_resultant,
        'F_torsion_Nm':          F_muscle_torsion,
        'disc_pressure_MPa':     disc_pressure_mpa,
        'BW_ratio':              bw_ratio,
        'NIOSH_zone':            niosh_zone,
        'F_muscle_total_N':      F_muscle_total,
        'F_cocontraction_N':     F_cocontraction,
    }
