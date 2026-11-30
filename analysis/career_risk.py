"""
career_risk.py
--------------
Maps cumulative spinal loading to disc herniation risk using the
Seidler et al. (2009) EPILIFT dose-response model.

Converts daily simulation output (MN·s) to career cumulative load (Nh),
then maps to odds ratios (OR) for lumbar disc herniation.

Unit conversions:
    1 MN·s = 10⁶ N·s
    1 Nh   = 3600 N·s
    1 MN·s = 277.78 Nh

References:
    Seidler A, et al. (2009) Cumulative occupational lumbar load and lumbar
        disc disease — results of a German multi-center case-control study
        (EPILIFT). BMC Musculoskelet Disord 10:48.
    Seidler A, et al. (2001) Occupational risk factors for symptomatic lumbar
        disc herniation. Occup Environ Med 58(10):641-648.
    Norman R, et al. (1998) A comparison of peak vs cumulative physical work
        exposure risk factors. Clin Biomech 13(8):561-573.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


# ══════════════════════════════════════════════════════════════════════════════
# Unit conversion
# ══════════════════════════════════════════════════════════════════════════════

def mns_to_nh(mns: float) -> float:
    """Convert MN·s to Newton-hours."""
    return mns * 1e6 / 3600.0


def nh_to_mns(nh: float) -> float:
    """Convert Newton-hours to MN·s."""
    return nh * 3600.0 / 1e6


# ══════════════════════════════════════════════════════════════════════════════
# Seidler EPILIFT dose-response data
# ══════════════════════════════════════════════════════════════════════════════
# Source: Seidler et al. (2009) Table 2 (men) and Table 3 (women)
# Cumulative lumbar load categories and adjusted ORs for disc herniation.
#
# The EPILIFT study used compressive force at the lumbosacral disc integrated
# over working life in Newton-hours (Nh). Categories and ORs below are the
# reported midpoints from the published tables.
#
# For interpolation, we use the upper boundary of each category as the x-axis
# and fit a log-linear dose-response curve.

# Format: (upper_bound_Nh, OR, 95%CI_lower, 95%CI_upper)
SEIDLER_DOSE_RESPONSE_MALE = [
    (0.0,             1.00, 1.00, 1.00),   # Reference (no exposure)
    (4.79e6,          1.24, 0.72, 2.13),   # Low exposure
    (21.51e6,         1.72, 1.00, 2.97),   # Medium exposure
    (96.80e6,         2.03, 1.14, 3.61),   # High exposure
    (200.0e6,         2.78, 1.51, 5.11),   # Very high (extrapolated)
]

SEIDLER_DOSE_RESPONSE_FEMALE = [
    (0.0,             1.00, 1.00, 1.00),   # Reference
    (2.07e6,          1.43, 0.78, 2.63),   # Low
    (14.47e6,         2.39, 1.19, 4.80),   # Medium
    (50.0e6,          3.15, 1.55, 6.40),   # High
    (100.0e6,         4.10, 1.90, 8.80),   # Very high (extrapolated)
]

# Seidler 2001 — osteochondrosis/spondylosis (more aggressive curve)
# Used for sensitivity analysis (broader disc disease definition)
SEIDLER_2001_BROAD_DISC_DISEASE = [
    (0.0,             1.00, 1.00, 1.00),
    (3.5e6,           2.40, 1.20, 4.90),
    (9.0e6,           8.50, 4.10, 17.5),
]


def _interpolate_dose_response(
    dose_nh: float,
    table: List[Tuple[float, float, float, float]],
) -> Tuple[float, float, float]:
    """Log-linear interpolation of dose-response curve.

    Parameters
    ----------
    dose_nh : float
        Cumulative dose in Newton-hours.
    table : list of (dose_Nh, OR, CI_lo, CI_hi)

    Returns
    -------
    (OR, CI_lower, CI_upper)
    """
    if dose_nh <= 0:
        return (1.0, 1.0, 1.0)

    # Find bounding interval
    for i in range(len(table) - 1):
        d_lo, or_lo, ci_lo_lo, ci_hi_lo = table[i]
        d_hi, or_hi, ci_lo_hi, ci_hi_hi = table[i + 1]

        if dose_nh <= d_hi or i == len(table) - 2:
            # Log-linear interpolation in dose space
            if d_hi <= d_lo:
                frac = 1.0
            else:
                frac = (dose_nh - d_lo) / (d_hi - d_lo)
                frac = np.clip(frac, 0.0, 1.0)

            # Interpolate in log(OR) space for smooth dose-response
            log_or = np.log(or_lo) + frac * (np.log(or_hi) - np.log(or_lo))
            log_ci_lo = np.log(max(ci_lo_lo, 0.01)) + frac * (np.log(max(ci_lo_hi, 0.01)) - np.log(max(ci_lo_lo, 0.01)))
            log_ci_hi = np.log(ci_hi_lo) + frac * (np.log(ci_hi_hi) - np.log(ci_hi_lo))

            return (np.exp(log_or), np.exp(log_ci_lo), np.exp(log_ci_hi))

    # Beyond table — extrapolate from last two points
    return (table[-1][1], table[-1][2], table[-1][3])


def compute_herniation_risk(
    cumulative_dose_nh: float,
    sex: str = 'male',
) -> Dict[str, float]:
    """Compute disc herniation odds ratio from cumulative dose.

    Parameters
    ----------
    cumulative_dose_nh : float
        Career cumulative lumbar compression in Newton-hours.
    sex : str
        'male' or 'female'

    Returns
    -------
    dict with 'OR', 'CI_lower', 'CI_upper', 'risk_category'
    """
    table = SEIDLER_DOSE_RESPONSE_MALE if sex == 'male' else SEIDLER_DOSE_RESPONSE_FEMALE
    or_val, ci_lo, ci_hi = _interpolate_dose_response(cumulative_dose_nh, table)

    if or_val < 1.25:
        cat = 'Low (baseline)'
    elif or_val < 1.75:
        cat = 'Moderate'
    elif or_val < 2.50:
        cat = 'High'
    else:
        cat = 'Very High'

    return {
        'OR': or_val,
        'CI_lower': ci_lo,
        'CI_upper': ci_hi,
        'risk_category': cat,
        'cumulative_dose_Nh': cumulative_dose_nh,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Career dose projection
# ══════════════════════════════════════════════════════════════════════════════

# Career parameters by subspecialty
CAREER_PARAMS = {
    'Sports Med': {
        'or_days_per_year': 220,
        'career_years': 25,
        'description': 'Sports medicine surgeon',
    },
    'Joints / Arthroplasty': {
        'or_days_per_year': 230,
        'career_years': 25,
        'description': 'Total joint arthroplasty surgeon',
    },
    'Spine': {
        'or_days_per_year': 240,
        'career_years': 25,
        'description': 'Spine surgeon',
    },
    'Trauma': {
        'or_days_per_year': 250,
        'career_years': 25,
        'description': 'Trauma / acute care orthopaedic surgeon',
    },
}


def compute_career_projection(
    daily_dose_mns: float,
    specialty: str = 'Spine',
    sex: str = 'male',
    career_years: Optional[int] = None,
    or_days_per_year: Optional[int] = None,
) -> Dict:
    """Project daily dose to career cumulative load and herniation risk.

    Parameters
    ----------
    daily_dose_mns : float
        Daily OR spinal dose in MN·s (from simulation).
    specialty : str
        Orthopaedic subspecialty (for default career params).
    sex : str
        'male' or 'female'
    career_years : int, optional
        Override default career length.
    or_days_per_year : int, optional
        Override default OR days/year.

    Returns
    -------
    dict with career projection, cumulative dose, and risk assessment.
    """
    params = CAREER_PARAMS.get(specialty, CAREER_PARAMS['Spine'])
    years = career_years or params['career_years']
    days = or_days_per_year or params['or_days_per_year']

    daily_nh = mns_to_nh(daily_dose_mns)
    yearly_nh = daily_nh * days
    career_nh = yearly_nh * years

    risk = compute_herniation_risk(career_nh, sex)

    # Find year at which key OR thresholds are crossed
    thresholds = {}
    for target_or in [1.5, 2.0, 2.5, 3.0]:
        for yr in range(1, years + 1):
            cum = daily_nh * days * yr
            r = compute_herniation_risk(cum, sex)
            if r['OR'] >= target_or:
                thresholds[f'years_to_OR_{target_or:.1f}'] = yr
                break
        else:
            thresholds[f'years_to_OR_{target_or:.1f}'] = None

    return {
        'specialty': specialty,
        'sex': sex,
        'daily_dose_MNs': daily_dose_mns,
        'daily_dose_Nh': daily_nh,
        'or_days_per_year': days,
        'career_years': years,
        'yearly_dose_Nh': yearly_nh,
        'career_dose_Nh': career_nh,
        'career_dose_MNh': career_nh / 1e6,
        **risk,
        **thresholds,
    }


def compute_exo_risk_reduction(
    daily_dose_no_exo_mns: float,
    daily_dose_exo_mns: float,
    specialty: str = 'Spine',
    sex: str = 'male',
    career_years: Optional[int] = None,
) -> Dict:
    """Compare career risk with and without exoskeleton.

    Returns
    -------
    dict with both projections and the risk reduction metrics.
    """
    proj_no = compute_career_projection(
        daily_dose_no_exo_mns, specialty, sex, career_years)
    proj_exo = compute_career_projection(
        daily_dose_exo_mns, specialty, sex, career_years)

    or_reduction = proj_no['OR'] - proj_exo['OR']
    or_reduction_pct = (or_reduction / (proj_no['OR'] - 1.0)) * 100 if proj_no['OR'] > 1.0 else 0.0

    # Years of protection: how many extra years before hitting OR=2.0
    yr_no = proj_no.get('years_to_OR_2.0')
    yr_exo = proj_exo.get('years_to_OR_2.0')
    years_gained = None
    if yr_no is not None and yr_exo is not None:
        years_gained = yr_exo - yr_no
    elif yr_no is not None and yr_exo is None:
        years_gained = f'>{proj_no["career_years"] - yr_no}'

    return {
        'no_exo': proj_no,
        'with_exo': proj_exo,
        'OR_reduction': or_reduction,
        'OR_reduction_pct': or_reduction_pct,
        'excess_risk_reduction_pct': or_reduction_pct,
        'dose_reduction_pct': (1 - daily_dose_exo_mns / daily_dose_no_exo_mns) * 100,
        'years_gained_to_OR_2': years_gained,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Self-test
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 70)
    print("  Career Risk Projection — Seidler EPILIFT Dose-Response Model")
    print("=" * 70)

    # Example: Spine surgeon, daily dose from 3D simulation
    specialties = {
        'Sports Med':             (37.33, 34.23),
        'Joints / Arthroplasty':  (34.70, 31.94),
        'Spine':                  (42.99, 39.11),
        'Trauma':                 (39.37, 36.02),
    }

    for spec, (dose_no, dose_exo) in specialties.items():
        result = compute_exo_risk_reduction(dose_no, dose_exo, spec)
        no = result['no_exo']
        exo = result['with_exo']

        print(f"\n{'─' * 70}")
        print(f"  {spec}")
        print(f"{'─' * 70}")
        print(f"  Daily dose:       {no['daily_dose_MNs']:.1f} → {exo['daily_dose_MNs']:.1f} MN·s  "
              f"({result['dose_reduction_pct']:.1f}% ↓)")
        print(f"  Career dose:      {no['career_dose_MNh']:.2f} → {exo['career_dose_MNh']:.2f} ×10⁶ Nh  "
              f"({no['career_years']}yr, {no['or_days_per_year']}d/yr)")
        print(f"  Herniation OR:    {no['OR']:.2f} → {exo['OR']:.2f}  "
              f"(excess risk ↓ {result['OR_reduction_pct']:.1f}%)")
        print(f"  95% CI:           ({no['CI_lower']:.2f}–{no['CI_upper']:.2f}) → "
              f"({exo['CI_lower']:.2f}–{exo['CI_upper']:.2f})")
        print(f"  Risk category:    {no['risk_category']} → {exo['risk_category']}")

        yr_no = no.get('years_to_OR_2.0', '—')
        yr_exo = exo.get('years_to_OR_2.0', '—')
        print(f"  Years to OR≥2.0:  {yr_no} → {yr_exo}  "
              f"(+{result['years_gained_to_OR_2']} years protection)")

    print(f"\n{'=' * 70}")
    print("  Done.")
    print(f"{'=' * 70}")

