"""
Surgery Profile Library
========================

Defines posture-time profiles for 8 surgical specialties commonly
studied in surgeon ergonomics and lumbar loading research.

Each profile includes:
  - Phased breakdown with posture IDs and duration fractions
  - Typical duration ranges and defaults
  - Transition frequency estimates
  - Literature sources

Posture ID convention (matches the simulation posture library):
  P1 — Upright / neutral seated
  P2 — Slight forward lean (10-20° flexion)
  P3 — Moderate flexion (20-35°)
  P4 — Deep flexion (35-50°+)
  P5 — Lateral bend / asymmetric posture
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ──────────────────────────────────────────────────────────────────────
# Data Model
# ──────────────────────────────────────────────────────────────────────
@dataclass
class SurgeryProfile:
    """Posture-time profile for a surgical specialty."""

    id: str
    name: str
    specialty: str
    typical_duration_range_min: tuple[int, int]
    default_duration_min: int
    phases: list[tuple[float, str, str]]  # (duration_fraction, posture_id, phase_name)
    transitions_per_hour: float
    description: str
    sources: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        total = sum(frac for frac, _, _ in self.phases)
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Phase fractions for '{self.id}' sum to {total:.4f}, expected 1.0"
            )


# ──────────────────────────────────────────────────────────────────────
# Surgery Profile Definitions
# ──────────────────────────────────────────────────────────────────────

OPEN_SPINE = SurgeryProfile(
    id="OPEN_SPINE",
    name="Open Spine Surgery",
    specialty="Spine / Neurosurgery",
    typical_duration_range_min=(180, 480),
    default_duration_min=240,
    phases=[
        (0.0625, "P2", "Prep & Positioning"),
        (0.1875, "P3", "Dissection & Exposure"),
        (0.1875, "P4", "Deep Decompression"),
        (0.1250, "P3", "Instrumentation & Pedicle Screws"),
        (0.0625, "P1", "Micro-break / Imaging Check"),
        (0.1667, "P5", "Lateral Correction & Rod Placement"),
        (0.0833, "P4", "Final Deep Work & Inspection"),
        (0.1250, "P2", "Closure & Dressing"),
    ],
    transitions_per_hour=3.5,
    description=(
        "Multi-level lumbar decompression and fusion requiring sustained "
        "deep flexion with periods of lateral bending for rod contouring "
        "and correction manoeuvres."
    ),
    sources=[
        "Park, A. et al. (2010). Intraoperative posture in spine surgery.",
        "Auerbach, J.D. et al. (2011). Musculoskeletal disorders among spine surgeons.",
    ],
)

TKA_THA = SurgeryProfile(
    id="TKA_THA",
    name="Total Knee / Hip Arthroplasty",
    specialty="Orthopaedic Surgery",
    typical_duration_range_min=(90, 180),
    default_duration_min=120,
    phases=[
        (0.10, "P2", "Draping & Approach"),
        (0.20, "P3", "Bone Exposure & Preparation"),
        (0.15, "P5", "Lateral Retraction & Reaming"),
        (0.20, "P3", "Component Implantation"),
        (0.10, "P5", "Trial Reduction & Assessment"),
        (0.10, "P2", "Cement Application & Seating"),
        (0.05, "P1", "Range-of-Motion Check"),
        (0.10, "P2", "Closure"),
    ],
    transitions_per_hour=5.0,
    description=(
        "Joint replacement surgery with frequent posture shifts between "
        "moderate flexion for bone work and lateral bending for retraction. "
        "Involves significant upper-body force application during impaction."
    ),
    sources=[
        "Esposito, C.I. et al. (2018). Surgeon ergonomics in total joint arthroplasty.",
    ],
)

LAPAROSCOPIC = SurgeryProfile(
    id="LAPAROSCOPIC",
    name="Laparoscopic / Minimally Invasive Surgery",
    specialty="General Surgery",
    typical_duration_range_min=(60, 240),
    default_duration_min=150,
    phases=[
        (0.10, "P1", "Port Placement & Insufflation"),
        (0.25, "P1", "Initial Exploration & Dissection"),
        (0.30, "P2", "Primary Operative Phase"),
        (0.10, "P1", "Haemostasis & Inspection"),
        (0.15, "P2", "Specimen Extraction & Secondary Work"),
        (0.10, "P1", "Port Closure & Deflation"),
    ],
    transitions_per_hour=2.5,
    description=(
        "Upright to slightly flexed posture with arms elevated at monitor "
        "level. Ergonomic advantage of near-neutral spine, but sustained "
        "static upper-extremity loading and neck extension toward monitors."
    ),
    sources=[
        "Berguer, R. & Matern, U. (2008). Ergonomics in laparoscopic surgery.",
    ],
)

OPEN_ABDOMINAL = SurgeryProfile(
    id="OPEN_ABDOMINAL",
    name="Open Abdominal Surgery",
    specialty="General Surgery",
    typical_duration_range_min=(120, 360),
    default_duration_min=180,
    phases=[
        (0.08, "P2", "Incision & Entry"),
        (0.22, "P3", "Exploration & Mobilisation"),
        (0.30, "P3", "Primary Resection / Repair"),
        (0.05, "P1", "Brief Pause & Assessment"),
        (0.15, "P3", "Anastomosis / Reconstruction"),
        (0.10, "P2", "Haemostasis & Drain Placement"),
        (0.10, "P2", "Fascial & Skin Closure"),
    ],
    transitions_per_hour=3.0,
    description=(
        "Sustained moderate trunk flexion over the operative field. "
        "The deep abdominal cavity requires prolonged forward lean "
        "with limited opportunity for postural variation."
    ),
    sources=[
        "Kant, I.J. et al. (1992). Surgeon posture during abdominal surgery.",
    ],
)

MICROSURGERY = SurgeryProfile(
    id="MICROSURGERY",
    name="Microsurgery (Neuro / Plastic)",
    specialty="Neurosurgery / Plastic Surgery",
    typical_duration_range_min=(180, 600),
    default_duration_min=300,
    phases=[
        (0.06, "P2", "Setup & Microscope Positioning"),
        (0.20, "P4", "Initial Micro-dissection"),
        (0.25, "P4", "Primary Microsurgical Repair"),
        (0.04, "P1", "Micro-break & Re-positioning"),
        (0.20, "P4", "Secondary Vessel / Nerve Anastomosis"),
        (0.10, "P3", "Perfusion Check & Revision"),
        (0.05, "P1", "Micro-break"),
        (0.10, "P3", "Closure & Flap Inset"),
    ],
    transitions_per_hour=1.5,
    description=(
        "Prolonged deep flexion under the operating microscope with "
        "extremely limited postural variation. Highest sustained spinal "
        "loading among surgical specialties due to static head-down posture."
    ),
    sources=[
        "Davis, W.T. et al. (2017). Musculoskeletal health in microsurgeons.",
    ],
)

ORTHO_TRAUMA = SurgeryProfile(
    id="ORTHO_TRAUMA",
    name="Orthopaedic Trauma Surgery",
    specialty="Orthopaedic Surgery / Trauma",
    typical_duration_range_min=(60, 240),
    default_duration_min=120,
    phases=[
        (0.10, "P2", "Fracture Assessment & Prep"),
        (0.15, "P3", "Reduction & Alignment"),
        (0.15, "P5", "Lateral Fluoroscopy Positioning"),
        (0.20, "P3", "Hardware Insertion (Plates/Nails)"),
        (0.10, "P4", "Deep Work Around Neurovascular Structures"),
        (0.10, "P5", "Final Imaging & Adjustment"),
        (0.10, "P3", "Wound Irrigation & Closure"),
        (0.10, "P2", "Splint / Cast Application"),
    ],
    transitions_per_hour=6.0,
    description=(
        "Highly variable postures with frequent transitions between "
        "moderate flexion, deep flexion, and lateral bending. Physical "
        "force demands are high during fracture reduction manoeuvres."
    ),
    sources=[
        "Orthopaedic trauma ergonomics — composite from clinical practice.",
    ],
)

ROBOTIC = SurgeryProfile(
    id="ROBOTIC",
    name="Robotic-Assisted Surgery",
    specialty="Urology / Gynaecology / General Surgery",
    typical_duration_range_min=(120, 300),
    default_duration_min=180,
    phases=[
        (0.10, "P2", "Patient Positioning & Docking"),
        (0.10, "P1", "Console Setup & Port Placement"),
        (0.30, "P1", "Primary Console Operation"),
        (0.05, "P1", "Brief Console Break"),
        (0.25, "P1", "Secondary Console Operation"),
        (0.10, "P2", "Undocking & Specimen Extraction"),
        (0.10, "P1", "Port Closure"),
    ],
    transitions_per_hour=1.0,
    description=(
        "Seated at the da Vinci console with near-neutral spinal posture. "
        "Lowest lumbar loading among surgical specialties, but prolonged "
        "static seated position can still cause discomfort and fatigue."
    ),
    sources=[
        "Lee, G.I. et al. (2014). Ergonomics and surgeon comfort in robotic surgery.",
    ],
)

CARDIAC = SurgeryProfile(
    id="CARDIAC",
    name="Open Cardiac Surgery",
    specialty="Cardiothoracic Surgery",
    typical_duration_range_min=(180, 480),
    default_duration_min=270,
    phases=[
        (0.07, "P2", "Sternotomy & Cannulation"),
        (0.18, "P3", "Cardiopulmonary Bypass Initiation & Exposure"),
        (0.25, "P3", "Primary Repair / Grafting (On-Pump)"),
        (0.05, "P2", "Cross-clamp Adjustment & Assessment"),
        (0.20, "P3", "Secondary Grafting / Valve Work"),
        (0.05, "P1", "Brief Pause & Team Communication"),
        (0.10, "P2", "Weaning from Bypass & Decannulation"),
        (0.10, "P2", "Chest Closure & Wiring"),
    ],
    transitions_per_hour=2.0,
    description=(
        "Sustained moderate flexion leaning over a deep sternal wound. "
        "Long case durations combined with limited postural freedom "
        "produce significant cumulative spinal loading."
    ),
    sources=[
        "Cardiac surgery ergonomics — composite from clinical literature.",
    ],
)


# ──────────────────────────────────────────────────────────────────────
# Registry
# ──────────────────────────────────────────────────────────────────────
_SURGERY_REGISTRY: dict[str, SurgeryProfile] = {
    sp.id: sp
    for sp in [
        OPEN_SPINE,
        TKA_THA,
        LAPAROSCOPIC,
        OPEN_ABDOMINAL,
        MICROSURGERY,
        ORTHO_TRAUMA,
        ROBOTIC,
        CARDIAC,
    ]
}


# ──────────────────────────────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────────────────────────────
def get_surgery_by_id(surgery_id: str) -> SurgeryProfile:
    """Look up a surgery profile by its ID (case-insensitive).

    Parameters
    ----------
    surgery_id : str
        Profile identifier (e.g. ``"OPEN_SPINE"``).

    Returns
    -------
    SurgeryProfile

    Raises
    ------
    KeyError
        If *surgery_id* is not found in the registry.
    """
    key = surgery_id.upper()
    if key not in _SURGERY_REGISTRY:
        available = ", ".join(sorted(_SURGERY_REGISTRY.keys()))
        raise KeyError(
            f"Surgery profile '{surgery_id}' not found. "
            f"Available profiles: {available}"
        )
    return _SURGERY_REGISTRY[key]


def list_all_surgeries() -> list[SurgeryProfile]:
    """Return all registered surgery profiles.

    Returns
    -------
    list[SurgeryProfile]
        Ordered list of all profiles.
    """
    return list(_SURGERY_REGISTRY.values())


def get_surgery_chunks(
    surgery_id: str,
    duration_min: Optional[int] = None,
) -> list[tuple[float, str]]:
    """Generate (duration_minutes, posture_id) chunks for a surgery.

    If *duration_min* is provided, each phase is scaled proportionally
    to that total duration.  Otherwise the profile's default duration
    is used.

    Parameters
    ----------
    surgery_id : str
        Profile identifier.
    duration_min : int, optional
        Custom total surgery duration in minutes.

    Returns
    -------
    list[tuple[float, str]]
        List of ``(duration_minutes, posture_id)`` for each phase.
    """
    profile = get_surgery_by_id(surgery_id)
    total = duration_min if duration_min is not None else profile.default_duration_min
    return [
        (round(frac * total, 2), posture_id)
        for frac, posture_id, _ in profile.phases
    ]


# ──────────────────────────────────────────────────────────────────────
# Self-Test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SEP = "─"

    print("=" * 100)
    print("  Surgery Profile Library — Overview")
    print("=" * 100)

    # ── Summary table ────────────────────────────────────────────────
    header = (
        f"{'ID':<18s}  {'Name':<38s}  {'Default':>7s}  "
        f"{'Range':>11s}  {'Trans/hr':>8s}  {'Phases':>6s}"
    )
    print(f"\n{header}")
    print(SEP * len(header))
    for sp in list_all_surgeries():
        lo, hi = sp.typical_duration_range_min
        print(
            f"{sp.id:<18s}  {sp.name:<38s}  {sp.default_duration_min:>5d} m  "
            f"{lo:>4d}-{hi:<4d} m  {sp.transitions_per_hour:>6.1f}/h  "
            f"{len(sp.phases):>6d}"
        )

    # ── Detailed phase breakdown for each surgery ────────────────────
    for sp in list_all_surgeries():
        print(f"\n{'─' * 80}")
        print(f"  {sp.name}  ({sp.id})")
        print(f"  Specialty: {sp.specialty}")
        print(f"  Duration : {sp.default_duration_min} min (range: {sp.typical_duration_range_min})")
        print(f"  Transitions/hr: {sp.transitions_per_hour}")
        print(f"  {sp.description}")
        print(f"  Sources: {'; '.join(sp.sources)}")
        print(f"{'─' * 80}")
        ph_header = f"  {'#':>2s}  {'Phase':<38s}  {'Posture':>7s}  {'Frac':>6s}  {'Min':>6s}"
        print(ph_header)
        print(f"  {'─' * 2}  {'─' * 38}  {'─' * 7}  {'─' * 6}  {'─' * 6}")
        chunks = get_surgery_chunks(sp.id)
        for i, ((frac, posture, name), (dur, _)) in enumerate(
            zip(sp.phases, chunks), 1
        ):
            print(
                f"  {i:>2d}  {name:<38s}  {posture:>7s}  "
                f"{frac:>6.1%}  {dur:>6.1f}"
            )
        total_check = sum(d for d, _ in chunks)
        print(f"  {'':>2s}  {'TOTAL':<38s}  {'':>7s}  {'1.000':>6s}  {total_check:>6.1f}")

    # ── Quick chunk test with custom duration ────────────────────────
    print(f"\n{'=' * 80}")
    print("  Chunk Test — OPEN_SPINE scaled to 180 min")
    print(f"{'=' * 80}")
    for dur, posture in get_surgery_chunks("OPEN_SPINE", duration_min=180):
        print(f"    {posture}  —  {dur:6.1f} min")

    print(f"\n{'=' * 100}")
    print("  Library loaded successfully ✓")
    print(f"{'=' * 100}")
