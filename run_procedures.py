"""
run_procedures.py
-----------------
Per-procedure exoskeleton benefit at REAL published case durations and
posture profiles (model/ortho_surgery_library.py). Deterministic run at
population-mean anthropometrics (82 kg, 1.77 m male), with the exoskeleton
in the "fitted, always-worn" configuration: fit0 = 0.95 transmission,
no doffing. Exo-off vs exo-on, one paired comparison per procedure.

Checkpointed: appends each finished procedure to results/procedures.csv and
skips ones already done, so it can be re-run across the 45s shell-call cap.

Run repeatedly:  python3 run_procedures.py
"""
import os, sys, csv, time
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
sys.path.insert(0, '.')
import warnings; warnings.filterwarnings('ignore')

from analysis.dynamic_simulation import run_dynamic_simulation
from model.ortho_surgery_library import get_procedure, list_all_procedures

MASS, HEIGHT, SEX = 82.0, 1.77, 'male'
DT = 5.0
FIT0 = 0.95           # fitted device: 95% torque transmission
K_DECAY = 0.0         # no within-case loosening (best-fit scenario)
OUT = 'results/procedures.csv'
FIELDS = ['id', 'name', 'subspecialty', 'evidence', 'duration_min',
          'pct_time_ge30', 'dose_no_MNs', 'dose_exo_MNs', 'dose_red_pct',
          'peak_no_N', 'peak_exo_N', 'peak_red_pct', 'dose_saved_MNs']

# Featured order (most common / best-evidenced first)
ORDER = ['PRIMARY_TKA', 'PRIMARY_THA', 'REVISION_TKA', 'REVISION_THA',
         'KNEE_ARTHRO', 'ACL_RECON', 'LUMBAR_FUSION',
         'IM_NAIL', 'ORIF_FRACTURE', 'SHOULDER_ARTHRO', 'HIP_ARTHRO',
         'MICRODISCECTOMY',
         'ANKLE_ORIF', 'TOTAL_ANKLE', 'SHOULDER_ARTHROPLASTY']


def done_ids():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {r['id'] for r in csv.DictReader(f)}


def run_one(pid):
    p = get_procedure(pid)
    dur = p.default_duration_min
    chunks = p.get_chunks(dur)          # [(minutes, posture_id), ...]
    n_phases = len(chunks)
    common = dict(surgery_id=p.id, surgery_chunks=chunks, duration_min=dur,
                  dt_seconds=DT, mode='3d', body_mass_kg=MASS, height_m=HEIGHT, sex=SEX)
    df_no = run_dynamic_simulation(with_exo=False, **common)
    df_exo = run_dynamic_simulation(
        with_exo=True, exo_fit0=FIT0, exo_k_decay=K_DECAY,
        phase_exo_worn=[True] * n_phases, **common)
    dose_no = float(df_no['cumulative_dose_MNs'].iloc[-1])
    dose_exo = float(df_exo['cumulative_dose_MNs'].iloc[-1])
    peak_no = float(df_no['compression_N'].max())
    peak_exo = float(df_exo['compression_N'].max())
    return dict(id=p.id, name=p.name, subspecialty=p.subspecialty,
                evidence=p.evidence_level, duration_min=dur,
                pct_time_ge30=round(p.pct_time_above_threshold(), 1),
                dose_no_MNs=round(dose_no, 3), dose_exo_MNs=round(dose_exo, 3),
                dose_red_pct=round((dose_no - dose_exo) / dose_no * 100, 2),
                peak_no_N=round(peak_no, 1), peak_exo_N=round(peak_exo, 1),
                peak_red_pct=round((peak_no - peak_exo) / peak_no * 100, 2),
                dose_saved_MNs=round(dose_no - dose_exo, 3))


def main():
    os.makedirs('results', exist_ok=True)
    have = done_ids()
    todo = [pid for pid in ORDER if pid not in have]
    t0 = time.time()
    for pid in todo:
        if time.time() - t0 > 30:      # stay under the 45s shell-call cap
            break
        row = run_one(pid)
        new = not os.path.exists(OUT) or os.path.getsize(OUT) == 0
        with open(OUT, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"  {row['name']:<42} {row['duration_min']:>3}min  "
              f"dose {row['dose_red_pct']:>5.2f}%  peak {row['peak_red_pct']:>5.2f}%")

    done = done_ids()
    print(f"PROGRESS: {len(done)}/{len(ORDER)} procedures  [{time.time()-t0:.0f}s]")
    if len(done) >= len(ORDER):
        print("ALL PROCEDURES COMPLETE.")


if __name__ == '__main__':
    main()
