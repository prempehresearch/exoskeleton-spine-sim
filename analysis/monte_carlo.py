"""
monte_carlo.py
--------------
Monte Carlo uncertainty analysis for the exoskeleton dose reduction.

Samples from population distributions of body mass, height, posture
variability, and surgery duration to generate distributions of daily
dose with and without exoskeleton. Computes paired statistics including
p-values, confidence intervals, and effect sizes.

Supports nested variance models: Anthropometric, Recruitment Strategy,
Exoskeleton Fit, Compliance, and Kinematic Jitter.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Optional, Tuple, List
from model.surgery_library import get_surgery_chunks
from analysis.dynamic_simulation import run_dynamic_simulation
from analysis.career_risk import (
    compute_career_projection,
    compute_herniation_risk,
    mns_to_nh,
)


# ══════════════════════════════════════════════════════════════════════════════
# Population distributions
# ══════════════════════════════════════════════════════════════════════════════

POPULATION_PARAMS = {
    'male': {
        'mass_mean': 82.0, 'mass_sd': 12.0,
        'mass_range': (60.0, 120.0),
        'height_mean': 1.77, 'height_sd': 0.07,
        'height_range': (1.60, 1.95),
    },
    'female': {
        'mass_mean': 68.0, 'mass_sd': 14.0,
        'mass_range': (48.0, 100.0),
        'height_mean': 1.63, 'height_sd': 0.06,
        'height_range': (1.48, 1.80),
    },
}

DURATION_SD_FRACTION = 0.15   # 15% SD on surgery duration


# ══════════════════════════════════════════════════════════════════════════════
# Core Monte Carlo engine
# ══════════════════════════════════════════════════════════════════════════════

def draw_truncnorm(rng, mean, sd, bounds):
    """Helper to draw from a truncated normal distribution."""
    a, b = bounds
    # using simple rejection sampling for speed/simplicity on small arrays
    while True:
        val = rng.normal(mean, sd)
        if a <= val <= b:
            return val

def run_monte_carlo(
    surgery_profile: str = 'OPEN_SPINE',
    n_simulations: int = 500,
    sex: str = 'male',
    duration_min: int = 60,
    dt_seconds: float = 5.0,
    seed: int = 42,
    specialty: str = 'Spine',
    verbose: bool = True,
    variance_groups: List[str] = None,
    fixed_mass_kg: float = None,
    fixed_height_m: float = None,
    fixed_duration_min: int = None,
) -> Dict:
    """Run Monte Carlo uncertainty analysis with toggleable variance groups.

    Variance groups:
        'anthropometric': Mass, Height, Overall Duration (±15%)
        'recruitment':    Opt exponent (n), Co-contraction scaling (s_cc)
        'fit':            Exo initial fit (fit0), decay rate (k_decay)
        'compliance':     Exo worn per-phase (p_wear=0.8)
        'jitter':         Angle jitter, Sway amplitude, Per-phase duration (±10%)
    """
    if variance_groups is None:
        variance_groups = ['anthropometric']
        
    rng = np.random.default_rng(seed)
    pop = POPULATION_PARAMS[sex]

    results = []
    
    # Pre-fetch chunks to know how many phases there are for jitter/compliance
    # We use a dummy duration just to count phases
    dummy_chunks = get_surgery_chunks(surgery_profile, duration_min)
    n_phases = len(dummy_chunks)

    for i in range(n_simulations):
        # -- 1. Anthropometric --
        if 'anthropometric' in variance_groups:
            mass = np.clip(rng.normal(pop['mass_mean'], pop['mass_sd']), *pop['mass_range'])
            height = np.clip(rng.normal(pop['height_mean'], pop['height_sd']), *pop['height_range'])
            dur_factor = np.clip(rng.normal(1.0, DURATION_SD_FRACTION), 0.7, 1.4)
        else:
            mass = pop['mass_mean']
            height = pop['height_mean']
            dur_factor = 1.0
        dur = int(duration_min * dur_factor)

        # -- 1b. Explicit overrides for regression testing against a known
        #         ground-truth point (e.g. a specific row from an original
        #         results CSV). Takes precedence over anything sampled above.
        if fixed_mass_kg is not None:
            mass = fixed_mass_kg
        if fixed_height_m is not None:
            height = fixed_height_m
        if fixed_duration_min is not None:
            dur = fixed_duration_min
        
        # -- 2. Recruitment Strategy --
        if 'recruitment' in variance_groups:
            opt_n = draw_truncnorm(rng, 2.5, 0.7, (2.0, 5.0))
            s_cc = draw_truncnorm(rng, 1.0, 0.25, (0.4, 2.0))
        else:
            opt_n = 2.0
            s_cc = 1.0
            
        # -- 3. Exo Fit & Slippage --
        if 'fit' in variance_groups:
            fit0 = draw_truncnorm(rng, 0.8, 0.15, (0.4, 1.0))
            k_decay = rng.uniform(0.0, 0.3)
        else:
            fit0 = 1.0
            k_decay = 0.0
            
        # -- 4. Compliance --
        if 'compliance' in variance_groups:
            # 80% chance to wear the exo per phase
            phase_exo_worn = [bool(rng.binomial(1, 0.8)) for _ in range(n_phases)]
        else:
            phase_exo_worn = [True for _ in range(n_phases)]
            
        # -- 5. Kinematic Jitter --
        if 'jitter' in variance_groups:
            angle_jitters = (
                rng.normal(0, 3.0),  # Flexion
                rng.normal(0, 1.5),  # Lateral
                rng.normal(0, 1.5),  # Rotation
            )
            sway_amp = max(0.5, rng.normal(2.0, 0.5))
            phase_duration_multipliers = [rng.uniform(0.9, 1.1) for _ in range(n_phases)]
        else:
            angle_jitters = (0.0, 0.0, 0.0)
            sway_amp = 2.0
            phase_duration_multipliers = [1.0 for _ in range(n_phases)]

        # Run simulations
        try:
            df_no = run_dynamic_simulation(
                surgery_profile, duration_min=dur, dt_seconds=dt_seconds,
                mode='3d', body_mass_kg=mass, height_m=height, sex=sex,
                with_exo=False,
                opt_exponent=opt_n, cc_scale=s_cc,
                angle_jitters=angle_jitters, sway_amp=sway_amp,
                phase_duration_multipliers=phase_duration_multipliers
            )
            
            df_exo = run_dynamic_simulation(
                surgery_profile, duration_min=dur, dt_seconds=dt_seconds,
                mode='3d', body_mass_kg=mass, height_m=height, sex=sex,
                with_exo=True,
                opt_exponent=opt_n, cc_scale=s_cc,
                exo_fit0=fit0, exo_k_decay=k_decay, phase_exo_worn=phase_exo_worn,
                angle_jitters=angle_jitters, sway_amp=sway_amp,
                phase_duration_multipliers=phase_duration_multipliers
            )

            dose_no = df_no['cumulative_dose_MNs'].iloc[-1]
            dose_exo = df_exo['cumulative_dose_MNs'].iloc[-1]
            peak_no = df_no['compression_N'].max()
            peak_exo = df_exo['compression_N'].max()
            mean_no = df_no['compression_N'].mean()
            mean_exo = df_exo['compression_N'].mean()

        except Exception as e:
            if verbose:
                print(f"  [!] Iteration {i+1} failed: {e}")
            continue

        results.append({
            'iteration': i + 1,
            'mass_kg': mass,
            'height_m': height,
            'duration_min': dur,
            'dose_no_exo_MNs': dose_no,
            'dose_exo_MNs': dose_exo,
            'dose_reduction_MNs': dose_no - dose_exo,
            'dose_reduction_pct': (dose_no - dose_exo) / dose_no * 100,
            'peak_no_exo_N': peak_no,
            'peak_exo_N': peak_exo,
            'peak_reduction_pct': (peak_no - peak_exo) / peak_no * 100,
            'mean_no_exo_N': mean_no,
            'mean_exo_N': mean_exo,
        })

        if verbose and (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_simulations}] completed...")

    df = pd.DataFrame(results)

    if len(df) < min(10, n_simulations):
        raise ValueError(f"Too few successful iterations ({len(df)})")

    if n_simulations == 1:
        diff = df['dose_reduction_MNs']
        peak_diff = df['peak_no_exo_N'] - df['peak_exo_N']
        statistics = {
            'n_simulations': 1,
            'dose_reduction_mean_pct': df['dose_reduction_pct'].iloc[0],
            'peak_reduction_mean_pct': df['peak_reduction_pct'].iloc[0],
            'dose_reduction_mean_MNs': diff.iloc[0],
            'dose_reduction_sd_MNs': 0.0,
        }
        return {
            'results_df': df,
            'statistics': statistics,
            'career_risk': {},
        }

    # ── Statistical tests ────────────────────────────────────────────────────

    # Paired t-test on dose
    t_stat, p_ttest = stats.ttest_rel(
        df['dose_no_exo_MNs'], df['dose_exo_MNs'])

    # Wilcoxon signed-rank (non-parametric alternative)
    w_stat, p_wilcoxon = stats.wilcoxon(
        df['dose_no_exo_MNs'], df['dose_exo_MNs'],
        alternative='greater')

    # Cohen's d (paired)
    diff = df['dose_no_exo_MNs'] - df['dose_exo_MNs']
    cohens_d = diff.mean() / diff.std()

    # 95% CI on mean dose reduction (bootstrap)
    n_boot = 10000
    boot_means = np.empty(n_boot)
    diff_arr = diff.values
    for b in range(n_boot):
        sample = rng.choice(diff_arr, size=len(diff_arr), replace=True)
        boot_means[b] = sample.mean()
    ci_95_lo = np.percentile(boot_means, 2.5)
    ci_95_hi = np.percentile(boot_means, 97.5)

    # 95% CI on percentage reduction
    pct_diff = df['dose_reduction_pct'].values
    boot_pct = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(pct_diff, size=len(pct_diff), replace=True)
        boot_pct[b] = sample.mean()
    pct_ci_lo = np.percentile(boot_pct, 2.5)
    pct_ci_hi = np.percentile(boot_pct, 97.5)

    # Same for peak compression
    t_peak, p_peak = stats.ttest_rel(
        df['peak_no_exo_N'], df['peak_exo_N'])
    peak_diff = df['peak_no_exo_N'] - df['peak_exo_N']
    cohens_d_peak = peak_diff.mean() / peak_diff.std()

    statistics = {
        # Dose
        'n_simulations': len(df),
        'dose_no_exo_mean': df['dose_no_exo_MNs'].mean(),
        'dose_no_exo_sd': df['dose_no_exo_MNs'].std(),
        'dose_exo_mean': df['dose_exo_MNs'].mean(),
        'dose_exo_sd': df['dose_exo_MNs'].std(),
        'dose_reduction_mean_MNs': diff.mean(),
        'dose_reduction_sd_MNs': diff.std(),
        'dose_reduction_mean_pct': df['dose_reduction_pct'].mean(),
        'dose_reduction_ci95_lo_pct': pct_ci_lo,
        'dose_reduction_ci95_hi_pct': pct_ci_hi,
        'dose_reduction_ci95_lo_MNs': ci_95_lo,
        'dose_reduction_ci95_hi_MNs': ci_95_hi,
        'dose_t_statistic': t_stat,
        'dose_p_value_ttest': p_ttest,
        'dose_p_value_wilcoxon': p_wilcoxon,
        'dose_cohens_d': cohens_d,
        # Peak
        'peak_no_exo_mean': df['peak_no_exo_N'].mean(),
        'peak_no_exo_sd': df['peak_no_exo_N'].std(),
        'peak_exo_mean': df['peak_exo_N'].mean(),
        'peak_exo_sd': df['peak_exo_N'].std(),
        'peak_reduction_mean_pct': df['peak_reduction_pct'].mean(),
        'peak_t_statistic': t_peak,
        'peak_p_value': p_peak,
        'peak_cohens_d': cohens_d_peak,
    }

    # ── Career risk projections with uncertainty ─────────────────────────────
    career_or_no = []
    career_or_exo = []
    for _, row in df.iterrows():
        proj_no = compute_career_projection(row['dose_no_exo_MNs'], specialty, sex)
        proj_exo = compute_career_projection(row['dose_exo_MNs'], specialty, sex)
        career_or_no.append(proj_no['OR'])
        career_or_exo.append(proj_exo['OR'])

    career_or_no = np.array(career_or_no)
    career_or_exo = np.array(career_or_exo)
    or_diff = career_or_no - career_or_exo

    t_or, p_or = stats.ttest_rel(career_or_no, career_or_exo)

    career_risk = {
        'OR_no_exo_mean': career_or_no.mean(),
        'OR_no_exo_sd': career_or_no.std(),
        'OR_no_exo_ci95': (np.percentile(career_or_no, 2.5), np.percentile(career_or_no, 97.5)),
        'OR_exo_mean': career_or_exo.mean(),
        'OR_exo_sd': career_or_exo.std(),
        'OR_exo_ci95': (np.percentile(career_or_exo, 2.5), np.percentile(career_or_exo, 97.5)),
        'OR_reduction_mean': or_diff.mean(),
        'OR_reduction_sd': or_diff.std(),
        'OR_reduction_ci95': (np.percentile(or_diff, 2.5), np.percentile(or_diff, 97.5)),
        'OR_p_value': p_or,
        'excess_risk_reduction_pct': (or_diff.mean() / (career_or_no.mean() - 1.0)) * 100
            if career_or_no.mean() > 1.0 else 0.0,
    }

    return {
        'results_df': df,
        'statistics': statistics,
        'career_risk': career_risk,
    }


def print_results(result: Dict, label: str = "") -> None:
    """Pretty-print Monte Carlo results."""
    s = result['statistics']
    cr = result['career_risk']

    print("\n" + "=" * 72)
    print(f"  MONTE CARLO UNCERTAINTY ANALYSIS {label}")
    print("=" * 72)
    print(f"  Simulations: {s['n_simulations']}")

    print(f"\n  {'CUMULATIVE DOSE (MN·s)'}")
    print(f"  {'─' * 50}")
    print(f"  No exo:    {s['dose_no_exo_mean']:.2f} ± {s['dose_no_exo_sd']:.2f}")
    print(f"  With exo:  {s['dose_exo_mean']:.2f} ± {s['dose_exo_sd']:.2f}")
    print(f"  Reduction: {s['dose_reduction_mean_MNs']:.2f} ± {s['dose_reduction_sd_MNs']:.2f} MN·s")
    print(f"             {s['dose_reduction_mean_pct']:.1f}% "
          f"(95% CI: {s['dose_reduction_ci95_lo_pct']:.1f}–{s['dose_reduction_ci95_hi_pct']:.1f}%)")
    print(f"  Cohen's d: {s['dose_cohens_d']:.2f}")

    print(f"\n  {'PEAK COMPRESSION (N)'}")
    print(f"  {'─' * 50}")
    print(f"  Reduction: {s['peak_reduction_mean_pct']:.1f}%")
    print(f"  Cohen's d: {s['peak_cohens_d']:.2f}")

    print(f"\n  {'CAREER DISC HERNIATION RISK (Seidler EPILIFT)'}")
    print(f"  {'─' * 50}")
    print(f"  OR no exo:  {cr['OR_no_exo_mean']:.3f} ± {cr['OR_no_exo_sd']:.3f}")
    print(f"  OR w/ exo:  {cr['OR_exo_mean']:.3f} ± {cr['OR_exo_sd']:.3f}")
    print(f"  Excess risk ↓: {cr['excess_risk_reduction_pct']:.1f}%")

    print(f"\n{'=' * 72}")


def run_regression_test():
    """Deterministic regression check at a fixed reference iteration.

    Inputs: open-spine reference profile, 85.6566 kg, 1.6972 m, 66 minutes,
    all variability groups neutral, maximum muscle stress 0.46 MPa
    (Bogduk et al. 1992). The check is run under the primary muscle
    line-of-action assumption and under the lower-bound assumption
    (axial share from moment arms). Muscle force solutions do not depend on
    the line-of-action setting, so both targets must hold at the same time.

    If this test fails, find the cause (a parameter or formula change)
    before running any analysis. Do not edit the targets to match new output.
    """
    import simulation.joint_reactions as jr
    ROW1_MASS_KG = 85.65660495705318
    ROW1_HEIGHT_M = 1.6972011125631654
    ROW1_DURATION_MIN = 66
    TARGETS = {'literature': (10.2167, 11.5599), 'moment_arm': (9.7413, 11.1573)}
    saved = jr.LINE_OF_ACTION_MODE
    try:
        for mode, (t_dose, t_peak) in TARGETS.items():
            jr.LINE_OF_ACTION_MODE = mode
            res = run_monte_carlo(
                surgery_profile='OPEN_SPINE', n_simulations=1, sex='male',
                duration_min=60, dt_seconds=5.0, variance_groups=[],
                fixed_mass_kg=ROW1_MASS_KG, fixed_height_m=ROW1_HEIGHT_M,
                fixed_duration_min=ROW1_DURATION_MIN, verbose=False,
            )
            dose_pct = res['statistics']['dose_reduction_mean_pct']
            peak_pct = res['statistics']['peak_reduction_mean_pct']
            print(f"  [{mode}] dose reduction {dose_pct:.4f}% (target {t_dose:.4f}%), "
                  f"peak reduction {peak_pct:.4f}% (target {t_peak:.4f}%)")
            if abs(dose_pct - t_dose) >= 0.01 or abs(peak_pct - t_peak) >= 0.01:
                raise AssertionError(f"Regression test failed for line-of-action mode '{mode}'.")
    finally:
        jr.LINE_OF_ACTION_MODE = saved
    print("Regression test passed.")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # 1. Verification
    run_regression_test()
    
    # 2. Ensemble A (Anthropometrics Only - Original)
    print("Starting Ensemble A (Anthropometrics Only, n=200)...")
    res_A = run_monte_carlo(
        surgery_profile='OPEN_SPINE',
        n_simulations=200,
        variance_groups=['anthropometric'],
        verbose=True
    )
    print_results(res_A, label="— Ensemble A (Anthros Only)")
    
    # 3. Ablation 1 (Recruitment Only)
    print("Starting Ablation 1 (Recruitment Only, n=200)...")
    res_ab1 = run_monte_carlo(n_simulations=200, variance_groups=['recruitment'], verbose=False)
    print_results(res_ab1, label="— Ablation 1 (Recruitment Only)")
    
    # 4. Ablation 2 (Fit Only)
    print("Starting Ablation 2 (Fit Only, n=200)...")
    res_ab2 = run_monte_carlo(n_simulations=200, variance_groups=['fit'], verbose=False)
    print_results(res_ab2, label="— Ablation 2 (Fit Only)")
    
    # 5. Ablation 3 (Compliance Only)
    print("Starting Ablation 3 (Compliance Only, n=200)...")
    res_ab3 = run_monte_carlo(n_simulations=200, variance_groups=['compliance'], verbose=False)
    print_results(res_ab3, label="— Ablation 3 (Compliance Only)")
    
    # 6. Ablation 4 (Jitter Only)
    print("Starting Ablation 4 (Jitter Only, n=200)...")
    res_ab4 = run_monte_carlo(n_simulations=200, variance_groups=['jitter'], verbose=False)
    print_results(res_ab4, label="— Ablation 4 (Jitter Only)")
    
    # 7. Ensemble B (All Sources)
    print("Starting Ensemble B (All Variables, n=200)...")
    res_B = run_monte_carlo(
        surgery_profile='OPEN_SPINE',
        n_simulations=200,
        variance_groups=['anthropometric', 'recruitment', 'fit', 'compliance', 'jitter'],
        verbose=True
    )
    print_results(res_B, label="— Ensemble B (All Variables)")
