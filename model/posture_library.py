"""
posture_library.py
------------------
Defines representative surgeon operating postures based on:
  - Berguer & Matern (2008) – surgeon ergonomics review
  - Davis et al. (2017) – OR posture analysis
  - Park et al. (2010) – trunk kinematics during open surgery
  - Szeto et al. (2009) – surgical posture EMG study
  
All angles in degrees.  Positive flexion = forward lean.
"""

import numpy as np
from dataclasses import dataclass

@dataclass
class SurgeonPosture:
    id: str
    label: str
    description: str
    trunk_flexion_deg: float     # Sagittal plane forward flex
    lateral_bend_deg: float      # Frontal plane side bend
    axial_rotation_deg: float    # Transverse plane twist
    duration_fraction: float     # Fraction of a 4-hr procedure in this posture

# Representative postures observed in OR ergonomics literature
POSTURES = [
    SurgeonPosture(
        id='P1',
        label='Neutral / Upright',
        description='Brief rest / preparation posture, near-neutral spine',
        trunk_flexion_deg=5.0,
        lateral_bend_deg=0.0,
        axial_rotation_deg=0.0,
        duration_fraction=0.10,
    ),
    SurgeonPosture(
        id='P2',
        label='Mild Flexion',
        description='Light inspection / suturing far field',
        trunk_flexion_deg=20.0,
        lateral_bend_deg=3.0,
        axial_rotation_deg=5.0,
        duration_fraction=0.20,
    ),
    SurgeonPosture(
        id='P3',
        label='Moderate Flexion (Typical)',
        description='Most common open-surgery posture: sustained forward lean',
        trunk_flexion_deg=35.0,
        lateral_bend_deg=5.0,
        axial_rotation_deg=5.0,
        duration_fraction=0.40,
    ),
    SurgeonPosture(
        id='P4',
        label='Severe Flexion',
        description='Deep wound access, max forward flex',
        trunk_flexion_deg=50.0,
        lateral_bend_deg=10.0,
        axial_rotation_deg=10.0,
        duration_fraction=0.20,
    ),
    SurgeonPosture(
        id='P5',
        label='Lateral-Dominant',
        description='Contralateral reach across the patient',
        trunk_flexion_deg=30.0,
        lateral_bend_deg=20.0,
        axial_rotation_deg=10.0,
        duration_fraction=0.10,
    ),
]

# Also generate a fine-grained flexion sweep for plotting
def flexion_sweep(min_deg=0, max_deg=60, n=61):
    """Return array of trunk flexion angles for continuous plots."""
    return np.linspace(min_deg, max_deg, n)

def get_posture_by_id(posture_id: str) -> SurgeonPosture:
    for p in POSTURES:
        if p.id == posture_id:
            return p
    raise ValueError(f"Posture '{posture_id}' not found.")
