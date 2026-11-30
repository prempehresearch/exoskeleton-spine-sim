"""
Sensitivity analysis (added Sep 2026): sex-specific de Leva segment fractions and
height-scaled segment lever arms in the 3D gravitational moment and superior-weight terms.
The primary model uses male fractions and lever arms fixed at the 1.77 m reference for every
simulated surgeon. This runner patches those constants per iteration (no source file changes),
so the primary pipeline and its regression test are untouched.
"""
import os, sys, time
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
sys.path.insert(0,'.')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from multiprocessing import Pool
import model.body_params as bp
import simulation.inverse_dynamics as idy
import simulation.joint_reactions as jr
import run_variance_parallel as rv
from model.surgery_library import get_surgery_chunks
from model.ortho_surgery_library import get_procedure
from analysis.dynamic_simulation import run_dynamic_simulation

BASE = dict(TRUNK_COM_DIST=bp.TRUNK_COM_DIST, HEAD_COM_DIST=bp.HEAD_COM_DIST,
            ARMS_COM_DIST=bp.ARMS_COM_DIST, INSTRUMENT_COM_DIST=bp.INSTRUMENT_COM_DIST)

def patch(sex, height):
    sp = bp.SEX_PARAMS[sex]
    s = height / 1.77            # primary model reference height for lever arms
    vals = dict(TRUNK_FRACTION=sp['trunk_fraction'], HEAD_FRACTION=sp['head_fraction'],
                UPPER_ARM_FRACTION=sp['upper_arm_fraction'], FOREARM_FRACTION=sp['forearm_fraction'],
                HAND_FRACTION=sp['hand_fraction'])
    vals.update({k: v * s for k, v in BASE.items()})
    for mod in (idy, jr):
        for k, v in vals.items():
            if hasattr(mod, k):
                setattr(mod, k, v)

def mc_iter(args):
    i, sex = args
    rv.SEX = sex
    p = rv.sample_iteration(i, ['anthropometric', 'recruitment', 'fit', 'jitter'],
                            len(get_surgery_chunks(rv.SURGERY, rv.DURATION_MIN)))
    patch(sex, p['height'])
    common = dict(duration_min=p['dur'], dt_seconds=rv.DT, mode='3d', body_mass_kg=p['mass'], height_m=p['height'],
                  sex=sex, opt_exponent=p['opt_n'], cc_scale=p['s_cc'], angle_jitters=p['angle_jitters'],
                  sway_amp=p['sway_amp'], phase_duration_multipliers=p['phase_dur_mults'])
    no = run_dynamic_simulation(rv.SURGERY, with_exo=False, **common)
    ex = run_dynamic_simulation(rv.SURGERY, with_exo=True, exo_fit0=p['fit0'], exo_k_decay=p['k_decay'],
                                phase_exo_worn=p['phase_exo_worn'], **common)
    dn, de = no.cumulative_dose_MNs.iloc[-1], ex.cumulative_dose_MNs.iloc[-1]
    pn, pe = no.compression_N.max(), ex.compression_N.max()
    return dict(iteration=i, sex=sex, mass_kg=p['mass'], height_m=p['height'], duration_min=p['dur'],
                dose_no_exo_MNs=dn, dose_exo_MNs=de, dose_reduction_pct=100*(dn-de)/dn,
                peak_no_exo_N=pn, peak_exo_N=pe, peak_reduction_pct=100*(pn-pe)/pn)

if __name__ == '__main__':
    t0 = time.time()
    sex = sys.argv[1]
    with Pool(int(os.environ.get('N_WORKERS','2'))) as pool:
        rows = pool.map(mc_iter, [(i, sex) for i in range(100)])
    pd.DataFrame(rows).to_csv(f'results/scaled_EnsembleB_fitted_worn_{sex}.csv', index=False)
    print('scaled', sex, 'done', round(time.time()-t0), 's', flush=True)
