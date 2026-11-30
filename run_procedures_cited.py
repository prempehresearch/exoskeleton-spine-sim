"""15-procedure analysis at cited operative times (Sep 30 2026). Durations override the library defaults;
phase shares are unchanged (get_chunks scales each phase share to the case duration)."""
import os, sys
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
sys.path.insert(0,'.')
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
from multiprocessing import Pool
import run_procedures as rp
from model.ortho_surgery_library import get_procedure
from analysis.dynamic_simulation import run_dynamic_simulation
CITED = {'PRIMARY_TKA': (106, 'ravi'), 'PRIMARY_THA': (93, 'cantrell'), 'REVISION_TKA': (149, 'sodhi'),
         'REVISION_THA': (152, 'sodhi'), 'KNEE_ARTHRO': (31, 'gowd'), 'ACL_RECON': (90, 'agarwallaACL'),
         'LUMBAR_FUSION': (200, 'shillingford'), 'IM_NAIL': (99, 'oneill'), 'ORIF_FRACTURE': (74, 'schmidt'),
         'SHOULDER_ARTHRO': (87, 'agarwallaRCR'), 'HIP_ARTHRO': (95, 'neufeld'), 'MICRODISCECTOMY': (92, 'wardspine'),
         'ANKLE_ORIF': (79, 'malik'), 'TOTAL_ANKLE': (155, 'liu'), 'SHOULDER_ARTHROPLASTY': (106, 'testa')}
def one(pid):
    p = get_procedure(pid); dur, src = CITED[pid]; ch = p.get_chunks(dur)
    c = dict(surgery_id=p.id, surgery_chunks=ch, duration_min=dur, dt_seconds=5.0, mode='3d', body_mass_kg=82.0, height_m=1.77, sex='male')
    no = run_dynamic_simulation(with_exo=False, **c)
    ex = run_dynamic_simulation(with_exo=True, exo_fit0=0.95, exo_k_decay=0.0, phase_exo_worn=[True]*len(ch), **c)
    dn, de = no.cumulative_dose_MNs.iloc[-1], ex.cumulative_dose_MNs.iloc[-1]; pn, pe = no.compression_N.max(), ex.compression_N.max()
    return dict(id=pid, name=p.name, subspecialty=p.subspecialty, evidence=p.evidence_level, duration_min=dur, duration_ref=src,
                model_default_min=p.default_duration_min, pct_time_ge30=round(p.pct_time_above_threshold(), 1),
                dose_no_MNs=round(dn, 3), dose_exo_MNs=round(de, 3), dose_red_pct=round((dn-de)/dn*100, 2),
                peak_no_N=round(pn, 1), peak_exo_N=round(pe, 1), peak_red_pct=round((pn-pe)/pn*100, 2), dose_saved_MNs=round(dn-de, 3))
if __name__ == '__main__':
    with Pool(2) as pool: rows = pool.map(one, rp.ORDER)
    pd.DataFrame(rows).to_csv('results/procedures_cited_legacy_format.csv', index=False); print(pd.DataFrame(rows)[['id','duration_min','dose_no_MNs','dose_red_pct','dose_saved_MNs']])
