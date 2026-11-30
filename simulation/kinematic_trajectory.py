"""Kinematic trajectory generation for trunk motion during surgery.

Generates smooth, continuous kinematic trajectories using cubic-spline
interpolation between posture waypoints, replacing discrete posture jumps
with physiologically realistic transitions.  A low-frequency sinusoidal
micro-movement layer simulates natural postural sway observed in
sustained-posture studies.

References
----------
* Szeto, G. P., Straker, L., & Raine, S. (2009). A field comparison of
  neck and shoulder postures in symptomatic and asymptomatic office workers.
  *Applied Ergonomics*, 40(3), 495-504.
* Park, A., Lee, G., Seagull, F. J., Meenaghan, N., & Dexter, D. (2010).
  Patients benefit while surgeons suffer: An impending epidemic.
  *Journal of the American College of Surgeons*, 210(3), 306-313.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from typing import Dict, List, Sequence, Tuple

# ── Default posture angle lookup ────────────────────────────────────────────
# Each entry maps a posture ID to (flexion_deg, lateral_deg, rotation_deg).
DEFAULT_POSTURE_ANGLES: Dict[str, Tuple[float, float, float]] = {
    "P1": (5.0, 0.0, 0.0),     # Neutral
    "P2": (20.0, 3.0, 5.0),    # Mild Flexion
    "P3": (35.0, 5.0, 5.0),    # Moderate Flexion
    "P4": (50.0, 10.0, 10.0),  # Severe Flexion
    "P5": (30.0, 20.0, 10.0),  # Lateral-Dominant
}


def _build_waypoints_from_chunks(
    surgery_chunks: List[Tuple[float, str]],
    posture_angles: Dict[str, Tuple[float, float, float]],
    transition_seconds: float = 4.0,
    angle_jitters: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    phase_duration_multipliers: List[float] = None,
) -> List[Tuple[float, float, float, float]]:
    """Convert surgery chunks into a list of time-stamped waypoints.

    Parameters
    ----------
    surgery_chunks : list of (duration_min, posture_id)
        Sequential surgical phases with duration and posture identifier.
    posture_angles : dict
        Maps posture IDs to (flexion_deg, lateral_deg, rotation_deg).
    transition_seconds : float
        Duration in seconds allocated for each posture transition.

    Returns
    -------
    list of (time_s, flexion_deg, lateral_deg, rotation_deg)
        Waypoints suitable for spline interpolation.
    """
    waypoints: List[Tuple[float, float, float, float]] = []
    current_time_s: float = 0.0

    for i, (duration_min, posture_id) in enumerate(surgery_chunks):
        base_angles = posture_angles[posture_id]
        
        # Apply jitter and clip to physiological ranges
        # Flex [0, 70], Lat [-30, 30], Rot [-40, 40]
        flex_j = np.clip(base_angles[0] + angle_jitters[0], 0.0, 70.0)
        lat_j  = np.clip(base_angles[1] + angle_jitters[1], -30.0, 30.0)
        rot_j  = np.clip(base_angles[2] + angle_jitters[2], -40.0, 40.0)
        angles = (flex_j, lat_j, rot_j)
        # Start of this chunk
        waypoints.append((current_time_s, *angles))

        dur_mult = phase_duration_multipliers[i] if phase_duration_multipliers else 1.0
        chunk_duration_s = duration_min * 60.0 * dur_mult
        end_time_s = current_time_s + chunk_duration_s

        # If not the last chunk, add a "hold" waypoint just before transition
        if i < len(surgery_chunks) - 1:
            hold_time = end_time_s - transition_seconds
            if hold_time > current_time_s:
                waypoints.append((hold_time, *angles))

        current_time_s = end_time_s

    # Final hold at end
    last_base_angles = posture_angles[surgery_chunks[-1][1]]
    flex_j = np.clip(last_base_angles[0] + angle_jitters[0], 0.0, 70.0)
    lat_j  = np.clip(last_base_angles[1] + angle_jitters[1], -30.0, 30.0)
    rot_j  = np.clip(last_base_angles[2] + angle_jitters[2], -40.0, 40.0)
    last_angles = (flex_j, lat_j, rot_j)
    waypoints.append((current_time_s, *last_angles))

    return waypoints


def interpolate_trajectory(
    waypoints: Sequence[Tuple[float, float, float, float]],
    dt_seconds: float = 1.0,
    add_micro_movement: bool = True,
    sway_amplitude_deg: float = 2.0,
    sway_freq_range_hz: Tuple[float, float] = (0.05, 0.1),
    rng_seed: int = 42,
) -> pd.DataFrame:
    """Interpolate posture waypoints into a smooth continuous trajectory.

    Parameters
    ----------
    waypoints : sequence of (time_s, flexion_deg, lateral_deg, rotation_deg)
        Ordered time-stamped posture targets.
    dt_seconds : float
        Sampling interval in seconds.
    add_micro_movement : bool
        If True, overlay sinusoidal postural-sway noise (Szeto et al., 2009).
    sway_amplitude_deg : float
        Peak amplitude of micro-movement oscillation in degrees.
    sway_freq_range_hz : tuple of (float, float)
        Frequency range for sway oscillation in Hz.
    rng_seed : int
        Random seed for reproducible micro-movement phase offsets.

    Returns
    -------
    pd.DataFrame
        Columns: time_s, time_min, flexion_deg, lateral_deg, rotation_deg,
        flex_velocity_deg_s, flex_acceleration_deg_s2,
        lat_velocity_deg_s, lat_acceleration_deg_s2.
    """
    wp = np.array(waypoints)
    t_wp = wp[:, 0]
    flexion_wp = wp[:, 1]
    lateral_wp = wp[:, 2]
    rotation_wp = wp[:, 3]

    # Time vector
    t_end = t_wp[-1]
    t = np.arange(0.0, t_end + dt_seconds, dt_seconds)

    # PCHIP interpolation (prevents overshoot between waypoints)
    from scipy.interpolate import PchipInterpolator
    
    cs_flex = PchipInterpolator(t_wp, flexion_wp)
    cs_lat = PchipInterpolator(t_wp, lateral_wp)
    cs_rot = PchipInterpolator(t_wp, rotation_wp)

    flexion = cs_flex(t)
    lateral = cs_lat(t)
    rotation = cs_rot(t)

    # Derivatives from spline (all three channels)
    flex_vel = cs_flex(t, 1)
    flex_acc = cs_flex(t, 2)
    lat_vel = cs_lat(t, 1)
    lat_acc = cs_lat(t, 2)
    rot_vel = cs_rot(t, 1)
    rot_acc = cs_rot(t, 2)

    # ── Micro-movement noise (sinusoidal postural sway) ─────────────────
    if add_micro_movement:
        rng = np.random.default_rng(rng_seed)
        freq_lo, freq_hi = sway_freq_range_hz

        for signal, vel_arr, acc_arr in [
            (flexion, flex_vel, flex_acc),
            (lateral, lat_vel, lat_acc),
            (rotation, rot_vel, rot_acc),
        ]:
            freq = rng.uniform(freq_lo, freq_hi)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            omega = 2.0 * np.pi * freq

            sway = sway_amplitude_deg * np.sin(omega * t + phase)
            signal += sway

            if vel_arr is not None:
                vel_arr += sway_amplitude_deg * omega * np.cos(omega * t + phase)
            if acc_arr is not None:
                acc_arr += -sway_amplitude_deg * omega**2 * np.sin(omega * t + phase)

    df = pd.DataFrame(
        {
            "time_s": t,
            "time_min": t / 60.0,
            "flexion_deg": flexion,
            "lateral_deg": lateral,
            "rotation_deg": rotation,
            "flex_velocity_deg_s": flex_vel,
            "flex_acceleration_deg_s2": flex_acc,
            "lat_velocity_deg_s": lat_vel,
            "lat_acceleration_deg_s2": lat_acc,
            "rot_velocity_deg_s": rot_vel,
            "rot_acceleration_deg_s2": rot_acc,
        }
    )
    return df


def generate_surgical_trajectory(
    surgery_chunks: List[Tuple[float, str]],
    duration_minutes: float = 240.0,
    dt_seconds: float = 1.0,
    transition_seconds: float = 4.0,
    posture_angles: Dict[str, Tuple[float, float, float]] | None = None,
    angle_jitters: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    sway_amp: float = 2.0,
    phase_duration_multipliers: List[float] = None,
) -> pd.DataFrame:
    """Generate a smooth surgical kinematic trajectory from phase chunks.

    Parameters
    ----------
    surgery_chunks : list of (duration_min, posture_id)
        Sequential surgical phases.  Same format used by ``temporal_fatigue.py``.
    duration_minutes : float
        Total expected surgery duration (used for validation only).
    dt_seconds : float
        Output time step in seconds.
    transition_seconds : float
        Smooth-transition window between consecutive postures.
    posture_angles : dict or None
        Custom posture-angle lookup; defaults to ``DEFAULT_POSTURE_ANGLES``.

    Returns
    -------
    pd.DataFrame
        Continuous kinematic trajectory (see ``interpolate_trajectory``).
    """
    if posture_angles is None:
        posture_angles = DEFAULT_POSTURE_ANGLES

    waypoints = _build_waypoints_from_chunks(
        surgery_chunks, posture_angles, transition_seconds,
        angle_jitters=angle_jitters,
        phase_duration_multipliers=phase_duration_multipliers
    )
    df = interpolate_trajectory(waypoints, dt_seconds=dt_seconds, sway_amplitude_deg=sway_amp)
    return df


# ── Standalone test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Example surgery chunks (must sum to ~240 min)
    sample_chunks: List[Tuple[float, str]] = [
        (30.0, "P1"),   # Setup – neutral
        (45.0, "P3"),   # Exposure – moderate flexion
        (60.0, "P4"),   # Core procedure – severe flexion
        (20.0, "P5"),   # Lateral work
        (45.0, "P3"),   # Continued work
        (25.0, "P2"),   # Closure – mild flexion
        (15.0, "P1"),   # Wrap-up – neutral
    ]

    df = generate_surgical_trajectory(sample_chunks, duration_minutes=240)

    print("=" * 60)
    print("Kinematic Trajectory Summary  (240-min sample surgery)")
    print("=" * 60)
    print(f"  Samples        : {len(df)}")
    print(f"  Duration       : {df['time_min'].iloc[-1]:.1f} min")
    print()
    print("  Flexion (deg)  : [{:.1f}, {:.1f}]".format(
        df["flexion_deg"].min(), df["flexion_deg"].max()))
    print("  Lateral (deg)  : [{:.1f}, {:.1f}]".format(
        df["lateral_deg"].min(), df["lateral_deg"].max()))
    print("  Rotation (deg) : [{:.1f}, {:.1f}]".format(
        df["rotation_deg"].min(), df["rotation_deg"].max()))
    print()
    print("  Peak flex velocity       : {:.3f} deg/s".format(
        df["flex_velocity_deg_s"].abs().max()))
    print("  Peak flex acceleration   : {:.4f} deg/s²".format(
        df["flex_acceleration_deg_s2"].abs().max()))
    print("  Peak lat velocity        : {:.3f} deg/s".format(
        df["lat_velocity_deg_s"].abs().max()))
    print("  Peak lat acceleration    : {:.4f} deg/s²".format(
        df["lat_acceleration_deg_s2"].abs().max()))
    print("=" * 60)
