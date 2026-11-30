"""
dynamic_simulation.py
---------------------
Core execution pipeline for the 3D dynamic musculoskeletal model.
Integrates:
- Surgery Library (posture chunking)
- Kinematic Trajectory (smooth spline interpolation with postural sway)
- Hill-type Muscle Dynamics (force-length-velocity bounds)
- Dynamic 3D Inverse Dynamics (inertial & viscous forces, all 3 planes)
- 3D Static Optimization (3-constraint muscle force distribution)
- 3D Joint Reactions (per-muscle force decomposition)

Supports both legacy 2D and full 3D modes.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any

from model.surgery_library import get_surgery_by_id, get_surgery_chunks
from simulation.kinematic_trajectory import generate_surgical_trajectory, DEFAULT_POSTURE_ANGLES
from simulation.inverse_dynamics import (
    compute_dynamic_moment,
    compute_dynamic_moment_3d,
)
from model.body_params import (
    compute_subject_params,
    get_angle_dependent_moment_arms,
    compute_cocontraction_compression,
    MAX_MUSCLE_FORCES,
    MUSCLE_3D, MUSCLE_3D_NAMES, MOMENT_ARMS_3D, MAX_FORCES_3D,
    MUSCLE_3D_TO_BASE,
    OPTIMAL_FIBER_LENGTHS, OPTIMAL_FIBER_LENGTHS_ALL,
    G,
)
from simulation.hill_muscle import (
    trunk_angle_to_fiber_length,
    trunk_velocity_to_fiber_velocity,
    force_length_active,
    force_velocity,
    force_passive,
    MUSCLE_L_OPT_M,
)
from simulation.optimization import run_optimization, run_optimization_3d
from simulation.joint_reactions import compute_joint_reactions_3d
from simulation.activation_dynamics import compute_steady_state_activation


# ── Bug fix: mapping between MUSCLE_L_OPT_M short keys and body_params full names ──
# MUSCLE_L_OPT_M keys: 'IL_lumbar', 'IL_thoracic', 'LTpL', 'LTpT', 'MF', 'QL'
# MAX_MUSCLE_FORCES keys: 'iliocostalis_lumborum', 'longissimus_thoracis', etc.
_FULL_TO_SHORT_LOPT = {
    'iliocostalis_lumborum':     'IL_lumbar',
    'iliocostalis_thoracis':     'IL_thoracic',
    'longissimus_thoracis':      'LTpL',
    'longissimus_thoracis_pars': 'LTpT',
    'multifidus_L3':             'MF',
    'multifidus_L4':             'MF',
    'multifidus_L5':             'MF',
    'quadratus_lumborum':        'QL',
}


def _get_l_opt(muscle_name: str) -> float:
    """Get optimal fiber length for a muscle, resolving key naming.

    Handles:
    - Direct lookup in OPTIMAL_FIBER_LENGTHS_ALL (body_params canonical names)
    - 3D bilateral names (strip _L/_R suffix)
    - Legacy short names from MUSCLE_L_OPT_M (hill_muscle.py)
    """
    # Try direct lookup in the unified dict
    if muscle_name in OPTIMAL_FIBER_LENGTHS_ALL:
        return OPTIMAL_FIBER_LENGTHS_ALL[muscle_name]

    # Strip bilateral suffix for 3D names
    base = MUSCLE_3D_TO_BASE.get(muscle_name, muscle_name)
    if base in OPTIMAL_FIBER_LENGTHS_ALL:
        return OPTIMAL_FIBER_LENGTHS_ALL[base]

    # Fall back to hill_muscle short names
    short = _FULL_TO_SHORT_LOPT.get(base)
    if short and short in MUSCLE_L_OPT_M:
        return MUSCLE_L_OPT_M[short]

    # Ultimate fallback: generic 8 cm
    return 0.080


def run_dynamic_simulation(
    surgery_id: str,
    duration_min: int = None,
    dt_seconds: float = 1.0,
    body_mass_kg: float = 80.0,
    height_m: float = 1.77,
    sex: str = 'male',
    with_exo: bool = False,
    surgery_chunks: list = None,
    mode: str = '3d',
    opt_exponent: float = 2.0,
    cc_scale: float = 1.0,
    exo_fit0: float = 1.0,
    exo_k_decay: float = 0.0,
    phase_exo_worn: list = None,
    angle_jitters: tuple = (0.0, 0.0, 0.0),
    sway_amp: float = 2.0,
    phase_duration_multipliers: list = None,
    level: str = 'L4L5',
) -> pd.DataFrame:
    """
    Run the full dynamic musculoskeletal simulation.

    level : 'L4L5' (default) or 'L5S1' — target intervertebral level.

    Parameters
    ----------
    surgery_id : str
        ID from surgery_library (used if surgery_chunks is None).
    surgery_chunks : list of (duration_min, posture_id), optional
        Pre-built chunk list from ortho_surgery_library. If provided,
        surgery_id is ignored and chunks are used directly.
    mode : str
        '2d' for legacy sagittal-plane model, '3d' for full 3D model.
        Default is '3d'.
    """
    # 1. Subject Params
    params = compute_subject_params(body_mass_kg, height_m, sex)
    upper_body_mass = body_mass_kg * 0.6  # approx 60% of mass above L5

    # 2. Surgery Trajectory
    if surgery_chunks is not None:
        chunks = surgery_chunks
        if duration_min is None:
            total_duration_min = int(sum(c[0] for c in chunks))
        else:
            total_duration_min = duration_min
    else:
        surgery = get_surgery_by_id(surgery_id)
        total_duration_min = duration_min if duration_min is not None else surgery.default_duration_min
        chunks = get_surgery_chunks(surgery_id, total_duration_min)
        
    trajectory_df = generate_surgical_trajectory(
        chunks,
        duration_minutes=total_duration_min,
        dt_seconds=dt_seconds,
        angle_jitters=angle_jitters,
        sway_amp=sway_amp,
        phase_duration_multipliers=phase_duration_multipliers,
    )
    
    total_time_min_actual = trajectory_df['time_min'].iloc[-1]

    results = []
    cum_compression_mns = 0.0

    if mode == '3d':
        return _run_3d_loop(
            trajectory_df, dt_seconds, body_mass_kg, height_m, sex,
            with_exo, upper_body_mass, opt_exponent, cc_scale,
            exo_fit0, exo_k_decay, phase_exo_worn, chunks, total_duration_min,
            phase_duration_multipliers, level,
        )
    else:
        return _run_2d_loop(trajectory_df, dt_seconds, body_mass_kg, height_m, sex,
                            with_exo, upper_body_mass)


def _run_3d_loop(
    df_kin: pd.DataFrame,
    dt_seconds: float,
    body_mass_kg: float,
    height_m: float,
    sex: str,
    with_exo: bool,
    upper_body_mass: float,
    opt_exponent: float = 2.0,
    cc_scale: float = 1.0,
    exo_fit0: float = 1.0,
    exo_k_decay: float = 0.0,
    phase_exo_worn: list = None,
    chunks: list = None,
    total_duration_min: float = 240.0,
    phase_duration_multipliers: list = None,
    level: str = 'L4L5',
) -> pd.DataFrame:
    """Full 3D simulation loop with 3-constraint optimization."""
    results = []
    _cum_lower = 0.0
    _cum_upper = 0.0
    cum_compression_mns = 0.0

    # Precompute phase boundaries ONCE, using the same (possibly jittered)
    # per-phase duration multipliers that were used to build the trajectory
    # itself (see generate_surgical_trajectory -> _build_waypoints_from_chunks).
    # Bug fix: this previously used the raw, un-jittered `chunk[0]` durations
    # to find phase boundaries, which only matched the actual trajectory
    # timing when phase_duration_multipliers was None/neutral. Whenever
    # duration jitter was active, the compliance mask silently misaligned
    # with the real phase timing.
    phase_boundaries_min = None
    if chunks is not None:
        phase_boundaries_min = []
        acc = 0.0
        for i, chunk in enumerate(chunks):
            mult = phase_duration_multipliers[i] if phase_duration_multipliers else 1.0
            acc += chunk[0] * mult
            phase_boundaries_min.append(acc)

    for row in df_kin.itertuples():
        t = row.time_s
        time_min = row.time_min

        # Calculate Exo Fit Factor
        shift_fraction = time_min / max(total_duration_min, 1.0)
        fit_t = max(exo_fit0 * (1.0 - exo_k_decay * shift_fraction), 0.0)

        # Calculate compliance (worn or doffed for this phase)
        if phase_exo_worn is not None and phase_boundaries_min is not None:
            current_phase_idx = len(phase_boundaries_min) - 1
            for i, acc_time in enumerate(phase_boundaries_min):
                if time_min <= acc_time:
                    current_phase_idx = i
                    break
            if current_phase_idx < len(phase_exo_worn) and not phase_exo_worn[current_phase_idx]:
                fit_t = 0.0
        
        flex_deg = row.flexion_deg
        lat_deg = row.lateral_deg
        rot_deg = row.rotation_deg
        flex_vel = row.flex_velocity_deg_s
        flex_acc = row.flex_acceleration_deg_s2
        lat_vel = getattr(row, 'lat_velocity_deg_s', 0.0)
        lat_acc = getattr(row, 'lat_acceleration_deg_s2', 0.0)
        rot_vel = getattr(row, 'rot_velocity_deg_s', 0.0)
        rot_acc = getattr(row, 'rot_acceleration_deg_s2', 0.0)

        # A. 3D Inverse Dynamics
        dyn = compute_dynamic_moment_3d(
            trunk_flexion_deg=flex_deg,
            flex_velocity_deg_s=flex_vel,
            flex_acceleration_deg_s2=flex_acc,
            lateral_bend_deg=lat_deg,
            lat_velocity_deg_s=lat_vel,
            lat_acceleration_deg_s2=lat_acc,
            axial_rotation_deg=rot_deg,
            rot_velocity_deg_s=rot_vel,
            rot_acceleration_deg_s2=rot_acc,
            with_exo=with_exo,
            body_mass_kg=body_mass_kg,
            height_m=height_m,
            sex=sex,
            exo_fit_factor=fit_t,
            level=level,
        )
        M_req_sag = dyn['M_req_sagittal']
        M_req_fro = dyn['M_req_frontal']
        M_req_trans = dyn['M_req_transverse']

        # B. Hill-type muscle bounds for 3D muscles
        muscle_bounds = {}
        for m_name in MUSCLE_3D_NAMES:
            f_max = MAX_FORCES_3D[m_name]
            r_sag = abs(MOMENT_ARMS_3D[m_name][0])
            l_opt = _get_l_opt(m_name)

            # Fiber states (based on sagittal kinematics — primary excursion axis)
            l_norm = trunk_angle_to_fiber_length(
                flex_deg, optimal_length_m=l_opt, moment_arm_m=r_sag
            )
            v_norm = trunk_velocity_to_fiber_velocity(
                np.radians(flex_vel), moment_arm_m=r_sag, optimal_length_m=l_opt
            )

            # Hill force components
            fl = force_length_active(l_norm)
            fv = force_velocity(v_norm)
            fp = force_passive(l_norm)

            f_pass = f_max * fp
            f_act_max = f_max * fl * fv
            muscle_bounds[m_name] = (float(f_pass), float(f_pass + f_act_max))

        # B2. Physiological co-contraction minimum bounds
        # Granata & Marras (2000): antagonist muscles maintain 5-15% MVC during
        # trunk loading for spinal stability. The equilibrium optimizer cannot
        # capture this stability-driven activation — we enforce it as minimum
        # force bounds on flexor/oblique muscles.
        from model.body_params import compute_cocontraction_level, MUSCLE_ROLES_3D
        cc_level = compute_cocontraction_level(flex_deg, flex_vel)
        cc_scaled = np.clip(cc_scale * cc_level, 0.0, 0.25)
        for m_name in MUSCLE_3D_NAMES:
            role = MUSCLE_ROLES_3D.get(m_name, 'extensor')
            if role in ('flexor', 'oblique'):
                f_max_m = MAX_FORCES_3D[m_name]
                cc_force = cc_scaled * f_max_m
                lo, hi = muscle_bounds[m_name]
                muscle_bounds[m_name] = (max(lo, cc_force), max(hi, cc_force))

        # C. 3D Static Optimization
        if abs(M_req_sag) > 0.5 or abs(M_req_fro) > 0.5 or abs(M_req_trans) > 0.5:
            muscle_forces = run_optimization_3d(
                M_req_sag, M_req_fro, M_req_trans,
                muscle_bounds=muscle_bounds,
                exponent=opt_exponent,
            )
        else:
            muscle_forces = {m: muscle_bounds[m][0] for m in MUSCLE_3D_NAMES}

        # D. 3D Joint Reactions
        reactions = compute_joint_reactions_3d(
            muscle_forces, flex_deg, lat_deg, rot_deg, body_mass_kg, level=level
        )

        compression_N = reactions['F_compression_N']
        cum_compression_mns += (compression_N / 1e6) * dt_seconds
        _cum_lower += (reactions['F_compression_lower_N'] / 1e6) * dt_seconds
        _cum_upper += (reactions['F_compression_upper_N'] / 1e6) * dt_seconds

        results.append({
            'time_min': row.time_min,
            'flexion_deg': flex_deg,
            'lateral_deg': lat_deg,
            'rotation_deg': rot_deg,
            'flex_velocity_deg_s': flex_vel,
            'M_req_sag': M_req_sag,
            'M_req_fro': M_req_fro,
            'M_req_trans': M_req_trans,
            'M_exo': dyn['M_exo'],
            'compression_N': compression_N,
            'shear_AP_N': reactions['F_shear_AP_N'],
            'shear_ML_N': reactions['F_shear_ML_N'],
            'disc_pressure_MPa': reactions['disc_pressure_MPa'],
            'NIOSH_zone': reactions['NIOSH_zone'],
            'muscle_total_N': reactions['F_muscle_total_N'],
            'cocontraction_N': reactions['F_cocontraction_N'],
            'cumulative_dose_MNs': cum_compression_mns,
            'compression_lower_N': reactions['F_compression_lower_N'],
            'compression_upper_N': reactions['F_compression_upper_N'],
            'cumulative_dose_lower_MNs': _cum_lower,
            'cumulative_dose_upper_MNs': _cum_upper,
        })

    return pd.DataFrame(results)


def _run_2d_loop(
    df_kin: pd.DataFrame,
    dt_seconds: float,
    body_mass_kg: float,
    height_m: float,
    sex: str,
    with_exo: bool,
    upper_body_mass: float,
) -> pd.DataFrame:
    """Legacy 2D simulation loop (backward compatible)."""
    results = []
    cum_compression_mns = 0.0

    for row in df_kin.itertuples():
        t = row.time_s
        flex_deg = row.flexion_deg
        lat_deg = row.lateral_deg
        rot_deg = row.rotation_deg
        flex_vel = row.flex_velocity_deg_s
        flex_acc = row.flex_acceleration_deg_s2

        # A. Inverse Dynamics (legacy)
        dyn_moments = compute_dynamic_moment(
            trunk_flexion_deg=flex_deg,
            flex_velocity_deg_s=flex_vel,
            flex_acceleration_deg_s2=flex_acc,
            lateral_bend_deg=lat_deg,
            axial_rotation_deg=rot_deg,
            with_exo=with_exo,
            body_mass_kg=body_mass_kg,
            height_m=height_m,
            sex=sex
        )
        M_req_sag = dyn_moments['M_net_sag_after_exo']
        M_req_fro = dyn_moments['M_frontal']

        # B. Co-contraction
        F_cocontraction = compute_cocontraction_compression(flex_deg, flex_vel)

        # C. Hill-type Muscle Bounds & Angle-dependent Moment Arms
        moment_arms = get_angle_dependent_moment_arms(flex_deg)
        muscle_bounds = {}

        for m, f_max in MAX_MUSCLE_FORCES.items():
            r = moment_arms[m]
            l_opt = _get_l_opt(m)  # Fixed: uses unified resolver instead of MUSCLE_L_OPT_M[m]

            l_norm = trunk_angle_to_fiber_length(flex_deg, optimal_length_m=l_opt, moment_arm_m=r)
            v_norm = trunk_velocity_to_fiber_velocity(np.radians(flex_vel), moment_arm_m=r, optimal_length_m=l_opt)

            fl = force_length_active(l_norm)
            fv = force_velocity(v_norm)
            fp = force_passive(l_norm)

            f_pass = f_max * fp
            f_act_max = f_max * fl * fv
            muscle_bounds[m] = (float(f_pass), float(f_pass + f_act_max))

        # D. Static Optimization
        if M_req_sag > 1.0 or M_req_fro > 1.0:
            muscle_forces = run_optimization(
                M_req_sag, M_req_fro, moment_arms=moment_arms, muscle_bounds=muscle_bounds
            )
        else:
            muscle_forces = {m: muscle_bounds[m][0] for m in MAX_MUSCLE_FORCES.keys()}

        # E. Joint Compression
        total_muscle_force = sum(muscle_forces.values())
        gravity_compression = upper_body_mass * G * np.cos(np.radians(flex_deg))
        total_compression_N = total_muscle_force + gravity_compression + F_cocontraction

        cum_compression_mns += (total_compression_N / 1e6) * dt_seconds

        results.append({
            'time_min': row.time_min,
            'flexion_deg': flex_deg,
            'flex_velocity_deg_s': flex_vel,
            'M_sag_total': dyn_moments['M_sagittal'],
            'M_exo': dyn_moments['M_exo'],
            'M_inertial': dyn_moments['M_inertial'],
            'M_viscous': dyn_moments['M_viscous'],
            'total_muscle_force_N': total_muscle_force,
            'cocontraction_force_N': F_cocontraction,
            'compression_N': total_compression_N,
            'cumulative_dose_MNs': cum_compression_mns,
        })

    return pd.DataFrame(results)


if __name__ == '__main__':
    print("Running 60-min 3D Dynamic Simulation test for OPEN_SPINE...")
    df = run_dynamic_simulation('OPEN_SPINE', duration_min=60, dt_seconds=2.0, mode='3d')
    print("=" * 60)
    print(f"Final Cumulative Dose (60 min): {df['cumulative_dose_MNs'].iloc[-1]:.2f} MN·s")
    print(f"Peak Compression: {df['compression_N'].max():.1f} N")
    print(f"Mean Compression: {df['compression_N'].mean():.1f} N")
    print("=" * 60)
