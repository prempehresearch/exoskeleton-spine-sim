"""
inverse_dynamics.py
-------------------
Computes the net extensor moment at the L4-L5 intervertebral joint
using a quasi-static (static equilibrium) inverse dynamics approach.

Physics:
  Σ M_external = Σ (segment_weight × horizontal_distance_to_L4L5)
  M_net = sum of gravitational moments from trunk, head, arms, instruments

The 3D extension: moments are resolved into sagittal (flexion), frontal
(lateral bend), and transverse (axial rotation) components independently.

References:
  McGill & Norman (1986) – Partitioning of the L4-L5 dynamic moment.
  Chaffin & Andersson (1991) – Occupational biomechanics.
  NIOSH (1994) – Manual Materials Handling guidelines.
  McGill SM (1991) – 3D trunk torque analysis.
"""

import numpy as np
from model.body_params import (
    TRUNK_FRACTION, HEAD_FRACTION, UPPER_ARM_FRACTION, FOREARM_FRACTION, HAND_FRACTION,
    G, TRUNK_COM_DIST, HEAD_COM_DIST, ARMS_COM_DIST, INSTRUMENT_COM_DIST, INSTRUMENT_MASS,
    compute_exo_torque,
)


def compute_net_moment(
    trunk_flexion_deg: float,
    lateral_bend_deg: float = 0.0,
    axial_rotation_deg: float = 0.0,
    with_exo: bool = False,
    body_mass_kg: float = 80.0,
) -> dict:
    """
    Compute the net moment at L4-L5 (legacy 2D interface).

    Parameters
    ----------
    trunk_flexion_deg : float
        Trunk forward flexion angle (degrees, positive = flex forward)
    lateral_bend_deg : float
        Trunk lateral bending angle (degrees, positive = right bend)
    axial_rotation_deg : float
        Trunk axial rotation angle (degrees, positive = right rotation)
    with_exo : bool
        Whether the surgeon is wearing the passive back exoskeleton

    Returns
    -------
    dict with:
        'M_sagittal'   : Net sagittal plane moment [Nm] (flexion direction)
        'M_frontal'    : Net frontal plane moment [Nm] (lateral bend direction)
        'M_resultant'  : Resultant moment magnitude [Nm]
        'M_exo'        : Exoskeleton assistive torque [Nm]
        'M_net_after_exo' : Net moment the muscles must generate [Nm]
    """
    theta_f = np.radians(trunk_flexion_deg)
    theta_l = np.radians(lateral_bend_deg)

    # Compute dynamic segment masses based on the provided body_mass_kg
    thorax_abdomen_fraction = (TRUNK_FRACTION - HEAD_FRACTION - UPPER_ARM_FRACTION - FOREARM_FRACTION - HAND_FRACTION)
    trunk_mass = body_mass_kg * thorax_abdomen_fraction
    head_mass  = body_mass_kg * HEAD_FRACTION
    arms_mass  = body_mass_kg * (UPPER_ARM_FRACTION + FOREARM_FRACTION + HAND_FRACTION)

    # Sagittal moments (flexion) – each segment contributes weight × CoM × sin(θ)
    M_trunk_sag   = trunk_mass      * G * TRUNK_COM_DIST      * np.sin(theta_f)
    M_head_sag    = head_mass       * G * HEAD_COM_DIST        * np.sin(theta_f)
    M_arms_sag    = arms_mass       * G * ARMS_COM_DIST        * np.sin(theta_f)
    M_instr_sag   = INSTRUMENT_MASS * G * INSTRUMENT_COM_DIST  * np.sin(theta_f)
    M_sagittal = M_trunk_sag + M_head_sag + M_arms_sag + M_instr_sag

    # Frontal moments (lateral bend) – same segments contribute via lateral CoM offset
    # Approximate: lateral lever arm ≈ CoM_dist × sin(θ_lateral)
    M_trunk_front  = trunk_mass      * G * TRUNK_COM_DIST      * np.sin(theta_l)
    M_head_front   = head_mass       * G * HEAD_COM_DIST        * np.sin(theta_l)
    M_arms_front   = arms_mass       * G * ARMS_COM_DIST        * np.sin(theta_l)
    M_instr_front  = INSTRUMENT_MASS * G * INSTRUMENT_COM_DIST  * np.sin(theta_l)
    M_frontal = M_trunk_front + M_head_front + M_arms_front + M_instr_front

    # Resultant moment
    M_resultant = np.sqrt(M_sagittal**2 + M_frontal**2)

    # Exoskeleton torque (acts in sagittal plane only)
    M_exo = compute_exo_torque(trunk_flexion_deg) if with_exo else 0.0

    # Net moment the back muscles must generate
    M_net_sag = max(M_sagittal - M_exo, 0.0)
    M_net_resultant = np.sqrt(M_net_sag**2 + M_frontal**2)

    return {
        'M_sagittal':           M_sagittal,
        'M_frontal':            M_frontal,
        'M_resultant':          M_resultant,
        'M_exo':                M_exo,
        'M_net_after_exo':      M_net_resultant,
        'M_net_sag_after_exo':  M_net_sag,     # sagittal only (exo-relieved)
    }


def compute_net_moment_3d(
    trunk_flexion_deg: float,
    lateral_bend_deg: float = 0.0,
    axial_rotation_deg: float = 0.0,
    with_exo: bool = False,
    body_mass_kg: float = 80.0,
    level: str = 'L4L5',
) -> dict:
    """
    Compute full 3D net moments at L4-L5 in all three planes.

    The transverse (axial rotation) moment arises from the gravitational
    coupling when the trunk is both flexed and rotated — the CoM offset
    has a component that creates a twisting moment about the spine axis.

    This moment is small compared to sagittal/frontal at typical surgical
    rotation angles (5–10°), but it forces oblique muscle activation,
    adding to disc compression via co-contraction.

    Parameters
    ----------
    trunk_flexion_deg : float
        Trunk forward flexion from vertical [degrees]
    lateral_bend_deg : float
        Trunk lateral bend [degrees, positive = right]
    axial_rotation_deg : float
        Trunk axial rotation [degrees, positive = right]
    with_exo : bool
        Passive exoskeleton worn (sagittal assistance only)
    body_mass_kg : float
        Subject body mass [kg]

    Returns
    -------
    dict with:
        'M_sagittal'        : Gross sagittal moment [Nm]
        'M_frontal'         : Gross frontal moment [Nm]
        'M_transverse'      : Gross transverse moment [Nm]
        'M_exo'             : Exoskeleton torque [Nm]
        'M_req_sagittal'    : Net sagittal moment after exo [Nm]
        'M_req_frontal'     : Net frontal moment [Nm]
        'M_req_transverse'  : Net transverse moment [Nm]

    References
    ----------
    McGill SM (1991) Electromyographic activity of the abdominal and low back
      musculature during the generation of isometric and dynamic axial trunk
      torque. J Orthop Res 9(1):91-103.
    """
    theta_f = np.radians(trunk_flexion_deg)
    theta_l = np.radians(lateral_bend_deg)
    theta_r = np.radians(axial_rotation_deg)

    # Segment masses
    thorax_abd_frac = (TRUNK_FRACTION - HEAD_FRACTION
                       - UPPER_ARM_FRACTION - FOREARM_FRACTION - HAND_FRACTION)
    trunk_mass = body_mass_kg * thorax_abd_frac
    head_mass  = body_mass_kg * HEAD_FRACTION
    arms_mass  = body_mass_kg * (UPPER_ARM_FRACTION + FOREARM_FRACTION + HAND_FRACTION)

    # Segment weights × CoM distances (lever arms lengthened by the level
    # offset for L5-S1, which sits one vertebral level below L4-L5).
    from model.body_params import LEVEL_PARAMS
    _off = LEVEL_PARAMS.get(level, LEVEL_PARAMS['L4L5'])['com_offset_m']
    segments = [
        (trunk_mass, TRUNK_COM_DIST + _off),
        (head_mass,  HEAD_COM_DIST + _off),
        (arms_mass,  ARMS_COM_DIST + _off),
        (INSTRUMENT_MASS, INSTRUMENT_COM_DIST + _off),
    ]

    # ── Sagittal moment (flexion/extension) ─────────────────────────────────
    M_sagittal = sum(m * G * d * np.sin(theta_f) for m, d in segments)

    # ── Frontal moment (lateral bend) ───────────────────────────────────────
    M_frontal = sum(m * G * d * np.sin(theta_l) for m, d in segments)

    # ── Transverse moment (axial rotation) ──────────────────────────────────
    # When the trunk is both flexed and rotated, the CoM is displaced
    # laterally relative to the spine axis. This creates a twisting moment:
    #   M_trans ≈ Σ(m_i * g * d_i * sin(θ_flex) * sin(θ_rot))
    # The sin(θ_flex) factor means transverse moments are negligible at
    # upright postures and grow with flexion angle — consistent with
    # McGill (1991) who showed oblique activation increases with combined
    # flexion + rotation.
    M_transverse = sum(
        m * G * d * np.sin(theta_f) * np.sin(theta_r)
        for m, d in segments
    )

    # ── Exoskeleton (sagittal plane only) ───────────────────────────────────
    M_exo = compute_exo_torque(trunk_flexion_deg) if with_exo else 0.0

    # ── Net moments the muscles must produce ────────────────────────────────
    M_req_sagittal   = max(M_sagittal - M_exo, 0.0)
    M_req_frontal    = M_frontal      # no exo assistance in frontal plane
    M_req_transverse = M_transverse   # no exo assistance in transverse plane

    return {
        'M_sagittal':       M_sagittal,
        'M_frontal':        M_frontal,
        'M_transverse':     M_transverse,
        'M_exo':            M_exo,
        'M_req_sagittal':   M_req_sagittal,
        'M_req_frontal':    M_req_frontal,
        'M_req_transverse': M_req_transverse,
    }


def compute_dynamic_moment(
    trunk_flexion_deg: float,
    flex_velocity_deg_s: float,
    flex_acceleration_deg_s2: float,
    lateral_bend_deg: float = 0.0,
    axial_rotation_deg: float = 0.0,
    with_exo: bool = False,
    body_mass_kg: float = 80.0,
    height_m: float = 1.77,
    sex: str = 'male'
) -> dict:
    """
    Compute the net dynamic moment at L4-L5 including inertial and viscous terms.
    
    M_net(t) = M_gravity(t) + I * alpha(t) + B * omega(t)
    
    Parameters
    ----------
    trunk_flexion_deg : float
        Trunk forward flexion angle [deg]
    flex_velocity_deg_s : float
        Trunk flexion angular velocity [deg/s]
    flex_acceleration_deg_s2 : float
        Trunk flexion angular acceleration [deg/s^2]
    ...
    """
    from model.body_params import compute_subject_params, VISCOUS_DAMPING_NMS_RAD
    
    # 1. Static gravitational moment
    static_result = compute_net_moment(
        trunk_flexion_deg, lateral_bend_deg, axial_rotation_deg, with_exo, body_mass_kg
    )
    
    # 2. Inertial moment: I * alpha
    params = compute_subject_params(body_mass_kg, height_m, sex)
    I_total = params['segment_inertias']['I_total_kgm2']
    
    alpha_rad_s2 = np.radians(flex_acceleration_deg_s2)
    M_inertial = I_total * alpha_rad_s2
    
    # 3. Viscous damping moment: B * omega
    omega_rad_s = np.radians(flex_velocity_deg_s)
    M_viscous = VISCOUS_DAMPING_NMS_RAD * omega_rad_s
    
    # Combine (Sagittal plane)
    M_sag_total = static_result['M_sagittal'] + M_inertial + M_viscous
    
    # Exoskeleton applies torque opposite to flexion
    M_exo = static_result['M_exo']
    M_net_sag_after_exo = max(M_sag_total - M_exo, 0.0)
    
    M_frontal = static_result['M_frontal']
    M_net_resultant = np.sqrt(M_net_sag_after_exo**2 + M_frontal**2)
    
    return {
        'M_sagittal':           M_sag_total,
        'M_frontal':            M_frontal,
        'M_resultant':          np.sqrt(M_sag_total**2 + M_frontal**2),
        'M_exo':                M_exo,
        'M_net_after_exo':      M_net_resultant,
        'M_net_sag_after_exo':  M_net_sag_after_exo,
        'M_inertial':           M_inertial,
        'M_viscous':            M_viscous,
        'M_static':             static_result['M_sagittal'],
    }


def compute_dynamic_moment_3d(
    trunk_flexion_deg: float,
    flex_velocity_deg_s: float,
    flex_acceleration_deg_s2: float,
    lateral_bend_deg: float = 0.0,
    lat_velocity_deg_s: float = 0.0,
    lat_acceleration_deg_s2: float = 0.0,
    axial_rotation_deg: float = 0.0,
    rot_velocity_deg_s: float = 0.0,
    rot_acceleration_deg_s2: float = 0.0,
    with_exo: bool = False,
    body_mass_kg: float = 80.0,
    height_m: float = 1.77,
    sex: str = 'male',
    exo_fit_factor: float = 1.0,
    level: str = 'L4L5',
) -> dict:
    """
    Compute full 3D dynamic moments at the target lumbar level with
    inertial/viscous terms in all three planes.

    level : 'L4L5' (default) or 'L5S1'. L5-S1 uses ~3.5 cm longer superior-
    segment lever arms (one vertebral level lower), raising the sagittal
    moment demand — the first-order reason L5-S1 bears higher load.

    Parameters
    ----------
    trunk_flexion_deg, flex_velocity_deg_s, flex_acceleration_deg_s2 :
        Sagittal plane kinematics
    lateral_bend_deg, lat_velocity_deg_s, lat_acceleration_deg_s2 :
        Frontal plane kinematics
    axial_rotation_deg, rot_velocity_deg_s, rot_acceleration_deg_s2 :
        Transverse plane kinematics
    with_exo : bool
        Passive exoskeleton worn
    body_mass_kg, height_m, sex :
        Subject anthropometrics
    exo_fit_factor : float, optional
        Multiplier on the nominal exo torque representing realized
        transmission efficiency (garment fit, slippage, and/or
        compliance/doffing). Default 1.0 = full nominal torque delivered,
        exactly matching the original model. A value of 0.0 means the exo
        is fully ineffective for this timestep (e.g. doffed).
        See nested_monte_carlo_spec.md Section 1b–1c for the sampling
        distributions used to set this parameter.

    Returns
    -------
    dict with M_req_sagittal, M_req_frontal, M_req_transverse (net moments
    the muscles must produce after exo), plus all intermediate values.
    """
    from model.body_params import compute_subject_params, VISCOUS_DAMPING_NMS_RAD

    # 1. Static 3D gravitational moments (level-specific lever arms)
    static = compute_net_moment_3d(
        trunk_flexion_deg, lateral_bend_deg, axial_rotation_deg,
        with_exo, body_mass_kg, level=level
    )

    # 2. Subject-specific inertia
    params = compute_subject_params(body_mass_kg, height_m, sex)
    I_total = params['segment_inertias']['I_total_kgm2']
    # Transverse inertia is smaller (~60% of sagittal for trunk rotation)
    I_transverse = I_total * 0.6

    # 3. Inertial moments: I * α
    M_inertial_sag   = I_total     * np.radians(flex_acceleration_deg_s2)
    M_inertial_fro   = I_total     * np.radians(lat_acceleration_deg_s2)
    M_inertial_trans  = I_transverse * np.radians(rot_acceleration_deg_s2)

    # 4. Viscous damping moments: B * ω
    M_viscous_sag   = VISCOUS_DAMPING_NMS_RAD * np.radians(flex_velocity_deg_s)
    M_viscous_fro   = VISCOUS_DAMPING_NMS_RAD * np.radians(lat_velocity_deg_s)
    M_viscous_trans  = VISCOUS_DAMPING_NMS_RAD * 0.5 * np.radians(rot_velocity_deg_s)

    # 5. Total moments per plane
    M_total_sag   = static['M_sagittal']   + M_inertial_sag   + M_viscous_sag
    M_total_fro   = static['M_frontal']    + M_inertial_fro   + M_viscous_fro
    M_total_trans = static['M_transverse'] + M_inertial_trans  + M_viscous_trans

    # 6. Exoskeleton (sagittal only)
    # exo_fit_factor defaults to 1.0, reproducing the original behavior
    # (M_exo = static['M_exo']) exactly.
    M_exo = static['M_exo'] * exo_fit_factor
    M_req_sag   = max(M_total_sag - M_exo, 0.0)
    M_req_fro   = M_total_fro
    M_req_trans = M_total_trans

    return {
        'M_req_sagittal':     M_req_sag,
        'M_req_frontal':      M_req_fro,
        'M_req_transverse':   M_req_trans,
        'M_sagittal':         M_total_sag,
        'M_frontal':          M_total_fro,
        'M_transverse':       M_total_trans,
        'M_exo':              M_exo,
        'M_inertial_sag':     M_inertial_sag,
        'M_inertial_fro':     M_inertial_fro,
        'M_inertial_trans':   M_inertial_trans,
        'M_viscous_sag':      M_viscous_sag,
        'M_viscous_fro':      M_viscous_fro,
        'M_viscous_trans':    M_viscous_trans,
        'M_static_sag':       static['M_sagittal'],
        'M_static_fro':       static['M_frontal'],
        'M_static_trans':     static['M_transverse'],
    }
