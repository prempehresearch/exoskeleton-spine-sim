"""
run_variance_parallel.py
------------------------
Checkpointed, parallel variance-decomposition runner at sigma_max=0.46 MPa.

Why this exists (not just calling run_monte_carlo): the execution sandbox
kills all processes when each shell call returns (bwrap --die-with-parent)
and caps each call at ~45s. A single ensemble takes ~7 min even on 4 cores.
So this runner is RESUMABLE: each invocation works for a fixed wall-time
budget, appends every completed iteration to a per-ensemble CSV in the
(persistent) results/ folder, and exits. Re-invoke until all ensembles
reach N. Progress and final summary are recomputed from the CSVs each time.

Reproducibility: instead of one shared sequential RNG stream (as in
analysis/monte_carlo.py), each iteration i gets an INDEPENDENT child RNG
via SeedSequence(MASTER_SEED).spawn(). This is deterministic given the
master seed, makes iterations embarrassingly parallel, and makes each
iteration statistically independent. The per-iteration DISTRIBUTIONS and
draw order are identical to analysis/monte_carlo.py's inner loop, so this
is the same statistical model, just parallelizable. (The regression test
in analysis/monte_carlo.py is untouched and still guards the physics.)

Run repeatedly:  python3 run_variance_parallel.py
"""
import sys, os, json, time, csv
# Pin BLAS/OpenMP to 1 thread/process BEFORE importing numpy, so the
# multiprocessing Pool(4) gets true 4x parallelism instead of 4 processes
# each spawning 4 BLAS threads (oversubscription -> no speedup).
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
sys.path.insert(0, '.')
import warnings
warnings.filterwarnings('ignore')
import numpy as np
from multiprocessing import Pool

from analysis.monte_carlo import POPULATION_PARAMS, DURATION_SD_FRACTION, draw_truncnorm
from analysis.dynamic_simulation import run_dynamic_simulation
from model.surgery_library import get_surgery_chunks

# NOTE: An earlier version of this runner monkeypatched the SLSQP solver to
# ftol=1e-9/maxiter=200 for speed. That was REMOVED: capping maxiter caused
# the optimizer to fail at near-capacity postures and (via the old bug)
# return a non-physical low-force fallback, corrupting the no-exo dose and
# producing spurious negative exo benefit. optimization.py now handles this
# correctly (bounded least-squares best-effort on failure, never a garbage
# guess) and bounds its own worst-case time (maxiter=500 primary + fast lsq
# fallback), so no runner-side solver tampering is needed.

MASTER_SEED = 42
N_TARGET = 100
# Fixed spawn count, decoupled from N_TARGET, so each iteration's child
# seed is stable regardless of how many iterations we ultimately run.
SPAWN_COUNT = 256
# Per-invocation caps. A hard iteration cap AND an internal wall-clock
# guard: stop launching new batches once elapsed exceeds SOFT_WALL_S, so
# the in-flight batch finishes well before the 45s shell-call limit
# regardless of timing variance.
ITERS_PER_CALL = 20
# Fixed optimizer: fast ensembles ~2-3s/iter, Ensemble B ~7s/iter (up to ~29s
# per 4-wide batch). Soft wall 10s: after a fast batch (<10s) launch another;
# a slow B batch (~29s) runs one-per-call. Worst mixed case ~9s+29s+import
# stays under the 45s shell-call limit.
SOFT_WALL_S = 10.0
N_WORKERS = 4
SURGERY = 'OPEN_SPINE'
DURATION_MIN = 60
DT = 5.0
SEX = 'male'

# ── Device-fit scenario ───────────────────────────────────────────────────
# "generic"  : off-the-shelf / imperfectly-adhered device (original run):
#              fit0 ~ N(0.80,0.15) bounds[0.4,1.0], k_decay U(0,0.30), p_wear 0.80
# "fitted"   : custom-fitted, consistently-worn device (this run):
#              fit0 ~ N(0.95,0.03) bounds[0.85,1.0], k_decay U(0,0.10), p_wear 0.95
SCENARIO = 'fitted'
_SCEN = {
    'generic': dict(fit0_mean=0.80, fit0_sd=0.15, fit0_bounds=(0.40, 1.0),
                    k_decay_max=0.30, p_wear=0.80),
    'fitted':  dict(fit0_mean=0.95, fit0_sd=0.03, fit0_bounds=(0.85, 1.0),
                    k_decay_max=0.10, p_wear=0.95),
}[SCENARIO]

# Final scenario: fit held at 95%, device ALWAYS worn (compliance/doffing
# dropped entirely — 'compliance' omitted so phase_exo_worn defaults to all
# True). All other realistic variability (anthropometrics, recruitment, fit
# slippage, movement) retained.
CONFIGS = [
    ('EnsembleB_fitted_worn', ['anthropometric', 'recruitment', 'fit', 'jitter']),
]

FIELDS = ['iteration', 'mass_kg', 'height_m', 'duration_min',
          'dose_no_exo_MNs', 'dose_exo_MNs', 'dose_reduction_pct',
          'peak_no_exo_N', 'peak_exo_N', 'peak_reduction_pct']


def sample_iteration(iteration, groups, n_phases):
    """Draw all per-iteration params from an independent child RNG.
    Distributions/draw-order match analysis/monte_carlo.py's inner loop."""
    ss = np.random.SeedSequence(MASTER_SEED).spawn(SPAWN_COUNT)[iteration]
    rng = np.random.default_rng(ss)
    pop = POPULATION_PARAMS[SEX]

    if 'anthropometric' in groups:
        mass = float(np.clip(rng.normal(pop['mass_mean'], pop['mass_sd']), *pop['mass_range']))
        height = float(np.clip(rng.normal(pop['height_mean'], pop['height_sd']), *pop['height_range']))
        dur_factor = float(np.clip(rng.normal(1.0, DURATION_SD_FRACTION), 0.7, 1.4))
    else:
        mass, height, dur_factor = pop['mass_mean'], pop['height_mean'], 1.0
    dur = int(DURATION_MIN * dur_factor)

    if 'recruitment' in groups:
        opt_n = draw_truncnorm(rng, 2.5, 0.7, (2.0, 5.0))
        s_cc = draw_truncnorm(rng, 1.0, 0.25, (0.4, 2.0))
    else:
        opt_n, s_cc = 2.0, 1.0

    if 'fit' in groups:
        fit0 = draw_truncnorm(rng, _SCEN['fit0_mean'], _SCEN['fit0_sd'], _SCEN['fit0_bounds'])
        k_decay = float(rng.uniform(0.0, _SCEN['k_decay_max']))
    else:
        fit0, k_decay = 1.0, 0.0

    if 'compliance' in groups:
        phase_exo_worn = [bool(rng.binomial(1, _SCEN['p_wear'])) for _ in range(n_phases)]
    else:
        phase_exo_worn = [True] * n_phases

    if 'jitter' in groups:
        angle_jitters = (float(rng.normal(0, 3.0)), float(rng.normal(0, 1.5)), float(rng.normal(0, 1.5)))
        sway_amp = float(max(0.5, rng.normal(2.0, 0.5)))
        phase_dur_mults = [float(rng.uniform(0.9, 1.1)) for _ in range(n_phases)]
    else:
        angle_jitters = (0.0, 0.0, 0.0)
        sway_amp = 2.0
        phase_dur_mults = [1.0] * n_phases

    return dict(iteration=iteration, mass=mass, height=height, dur=dur,
                opt_n=opt_n, s_cc=s_cc, fit0=fit0, k_decay=k_decay,
                phase_exo_worn=phase_exo_worn, angle_jitters=angle_jitters,
                sway_amp=sway_amp, phase_dur_mults=phase_dur_mults)


def run_one(args):
    """Worker: run one paired (no-exo / exo) iteration. Top-level for pickling."""
    iteration, groups, n_phases = args
    p = sample_iteration(iteration, groups, n_phases)
    df_no = run_dynamic_simulation(
        SURGERY, duration_min=p['dur'], dt_seconds=DT, mode='3d',
        body_mass_kg=p['mass'], height_m=p['height'], sex=SEX, with_exo=False,
        opt_exponent=p['opt_n'], cc_scale=p['s_cc'],
        angle_jitters=p['angle_jitters'], sway_amp=p['sway_amp'],
        phase_duration_multipliers=p['phase_dur_mults'])
    df_exo = run_dynamic_simulation(
        SURGERY, duration_min=p['dur'], dt_seconds=DT, mode='3d',
        body_mass_kg=p['mass'], height_m=p['height'], sex=SEX, with_exo=True,
        opt_exponent=p['opt_n'], cc_scale=p['s_cc'],
        exo_fit0=p['fit0'], exo_k_decay=p['k_decay'], phase_exo_worn=p['phase_exo_worn'],
        angle_jitters=p['angle_jitters'], sway_amp=p['sway_amp'],
        phase_duration_multipliers=p['phase_dur_mults'])
    dose_no = float(df_no['cumulative_dose_MNs'].iloc[-1])
    dose_exo = float(df_exo['cumulative_dose_MNs'].iloc[-1])
    peak_no = float(df_no['compression_N'].max())
    peak_exo = float(df_exo['compression_N'].max())
    return dict(iteration=iteration, mass_kg=p['mass'], height_m=p['height'],
                duration_min=p['dur'], dose_no_exo_MNs=dose_no, dose_exo_MNs=dose_exo,
                dose_reduction_pct=(dose_no - dose_exo) / dose_no * 100,
                peak_no_exo_N=peak_no, peak_exo_N=peak_exo,
                peak_reduction_pct=(peak_no - peak_exo) / peak_no * 100)


def done_iters(path):
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path) as f:
        for r in csv.DictReader(f):
            out.add(int(r['iteration']))
    return out


def append_rows(path, rows):
    new = (not os.path.exists(path)) or os.path.getsize(path) == 0
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize_all():
    import pandas as pd
    summaries = []
    for name, _ in CONFIGS:
        path = f'results/variance_{name}.csv'
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if len(df) < N_TARGET:
            continue
        d = df['dose_reduction_pct'].values
        pk = df['peak_reduction_pct'].values
        dose_diff = (df['dose_no_exo_MNs'] - df['dose_exo_MNs']).values
        peak_diff = (df['peak_no_exo_N'] - df['peak_exo_N']).values
        summaries.append(dict(
            name=name, n=len(df),
            dose_mean=float(np.mean(d)), dose_sd=float(np.std(d, ddof=1)),
            dose_ci_lo=float(np.percentile(d, 2.5)), dose_ci_hi=float(np.percentile(d, 97.5)),
            dose_cohens_d=float(np.mean(dose_diff) / np.std(dose_diff, ddof=1)),
            peak_mean=float(np.mean(pk)), peak_sd=float(np.std(pk, ddof=1)),
            peak_ci_lo=float(np.percentile(pk, 2.5)), peak_ci_hi=float(np.percentile(pk, 97.5)),
            peak_cohens_d=float(np.mean(peak_diff) / np.std(peak_diff, ddof=1)),
        ))
    if summaries:
        with open('results/variance_summary.json', 'w') as f:
            json.dump(summaries, f, indent=2)
    return summaries


def main():
    t0 = time.time()
    os.makedirs('results', exist_ok=True)
    n_phases = len(get_surgery_chunks(SURGERY, DURATION_MIN))

    # Build a flat queue of (ensemble_path, ensemble_name, groups, iter) for
    # every not-yet-done iteration across ALL ensembles, then process up to
    # ITERS_PER_CALL of them this invocation (in worker-sized batches,
    # checkpointing after each batch).
    queue = []
    for name, groups in CONFIGS:
        path = f'results/variance_{name}.csv'
        have = done_iters(path)
        for i in range(N_TARGET):
            if i not in have:
                queue.append((path, name, groups, i))

    processed = 0
    with Pool(N_WORKERS) as pool:
        idx = 0
        while (idx < len(queue) and processed < ITERS_PER_CALL
               and (time.time() - t0) < SOFT_WALL_S):
            chunk = queue[idx: idx + N_WORKERS]
            # a batch may span two ensembles; group by path for correct append
            args = [(it, groups, n_phases) for (_p, _n, groups, it) in chunk]
            rows = pool.map(run_one, args)
            by_path = {}
            for (p, _n, _g, _it), row in zip(chunk, rows):
                by_path.setdefault(p, []).append(row)
            for p, rws in by_path.items():
                append_rows(p, rws)
            processed += len(chunk)
            idx += len(chunk)

    # progress report
    print("PROGRESS:")
    all_done = True
    for name, _ in CONFIGS:
        path = f'results/variance_{name}.csv'
        n = len(done_iters(path))
        print(f"  {name}: {n}/{N_TARGET}")
        if n < N_TARGET:
            all_done = False
    print(f"[elapsed {time.time()-t0:.0f}s]")

    if all_done:
        s = summarize_all()
        print("\nALL COMPLETE. Summary -> results/variance_summary.json")
        for r in s:
            print(f"  {r['name']}: dose {r['dose_mean']:.2f}% "
                  f"(SD {r['dose_sd']:.2f}, d={r['dose_cohens_d']:.1f}) | "
                  f"peak {r['peak_mean']:.2f}% (SD {r['peak_sd']:.2f})")
    else:
        print("\nNOT COMPLETE — re-run this script to continue.")


if __name__ == '__main__':
    main()
