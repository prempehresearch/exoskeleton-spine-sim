"""Main simulation runner.

Usage: python3 run_simulations.py <analysis> [<analysis> ...]
  det      deterministic runs at the population-mean surgeon (15 procedures at cited
           durations, device-torque series, muscle-capacity checks, reference case)
  tka      primary total knee arthroplasty, 100 simulated surgeons
  primary anthro recruit fit comply jitter all
           60-minute reference case, 100 simulated surgeons per variability scenario
  procmc   the other 14 procedures, PROC_N simulated surgeons each (default 20)

Every simulation records compression under the primary muscle line-of-action
assumption and under the lower-bound and upper-bound assumptions
(see simulation/joint_reactions.py).
"""
import os, sys, time, copy
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
sys.path.insert(0,'.')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from multiprocessing import Pool
import simulation.joint_reactions as jr
import model.body_params as bp
import run_variance_parallel as rv
from analysis.dynamic_simulation import run_dynamic_simulation
from model.ortho_surgery_library import get_procedure
from model.surgery_library import get_surgery_chunks
import run_procedures_cited as rpc
import run_procedures as rp
OUT='results'; os.makedirs(OUT,exist_ok=True)
assert jr.LINE_OF_ACTION_MODE=='literature'

def summ(no,ex):
    d={}
    for tag,dc,cc in [('','cumulative_dose_MNs','compression_N'),('_lower','cumulative_dose_lower_MNs','compression_lower_N'),
                      ('_upper','cumulative_dose_upper_MNs','compression_upper_N')]:
        dn,de=float(no[dc].iloc[-1]),float(ex[dc].iloc[-1]); pn,pe=float(no[cc].max()),float(ex[cc].max())
        d.update({f'dose_no{tag}':dn,f'dose_exo{tag}':de,f'dose_red_pct{tag}':100*(dn-de)/dn,
                  f'peak_no{tag}':pn,f'peak_exo{tag}':pe,f'peak_red_pct{tag}':100*(pn-pe)/pn})
    d['mean_no']=float(no.compression_N.mean()); d['mean_exo']=float(ex.compression_N.mean())
    return d

# ---- population scenarios (reference case) ----
def var_one(args):
    it,groups=args; rv.SEX='male'
    nph=len(get_surgery_chunks(rv.SURGERY, rv.DURATION_MIN))
    p=rv.sample_iteration(it,groups,nph)
    c=dict(duration_min=p['dur'],dt_seconds=rv.DT,mode='3d',body_mass_kg=p['mass'],height_m=p['height'],sex='male',
           opt_exponent=p['opt_n'],cc_scale=p['s_cc'],angle_jitters=p['angle_jitters'],sway_amp=p['sway_amp'],
           phase_duration_multipliers=p['phase_dur_mults'])
    no=run_dynamic_simulation(rv.SURGERY,with_exo=False,**c)
    ex=run_dynamic_simulation(rv.SURGERY,with_exo=True,exo_fit0=p['fit0'],exo_k_decay=p['k_decay'],phase_exo_worn=p['phase_exo_worn'],**c)
    r=dict(iteration=it,mass_kg=p['mass'],height_m=p['height'],duration_min=p['dur']); r.update(summ(no,ex)); return r

SETS={'primary':['anthropometric','recruitment','fit','jitter'],'anthro':['anthropometric'],'recruit':['recruitment'],
      'fit':['fit'],'comply':['compliance'],'jitter':['jitter'],'all':['anthropometric','recruitment','fit','compliance','jitter']}

# ---- procedure surgeon populations (body mass and height sampled, as in the TKA worked example) ----
def proc_one(args):
    pid,it,dur=args
    ss=np.random.SeedSequence(42).spawn(256)[it]; rng=np.random.default_rng(ss)
    mass=float(np.clip(rng.normal(82,12),60,120)); height=float(np.clip(rng.normal(1.77,0.07),1.60,1.95))
    p=get_procedure(pid); ch=p.get_chunks(dur)
    c=dict(surgery_id=pid,surgery_chunks=ch,duration_min=dur,dt_seconds=5.0,mode='3d',body_mass_kg=mass,height_m=height,sex='male')
    no=run_dynamic_simulation(with_exo=False,**c)
    ex=run_dynamic_simulation(with_exo=True,exo_fit0=0.95,exo_k_decay=0.0,phase_exo_worn=[True]*len(ch),**c)
    r=dict(id=pid,it=it,mass=mass,height=height,duration_min=dur); r.update(summ(no,ex)); return r

# ---- deterministic pairs (mean surgeon) ----
FMAX0=dict(bp.MAX_FORCES_3D)
def det(args):
    case,mass,fit,cap,dur=args
    for m in bp.MAX_FORCES_3D: bp.MAX_FORCES_3D[m]=FMAX0[m]*((mass/80.0)**(2/3) if cap else 1.0)
    if case=='REF':
        d=dict(surgery_id='OPEN_SPINE',duration_min=60); nph=len(get_surgery_chunks('OPEN_SPINE',60))
    else:
        p=get_procedure(case); dd=dur or p.default_duration_min; ch=p.get_chunks(dd)
        d=dict(surgery_id=p.id,surgery_chunks=ch,duration_min=dd); nph=len(ch)
    c=dict(dt_seconds=5.0,mode='3d',body_mass_kg=mass,height_m=1.77,sex='male',**d)
    no=run_dynamic_simulation(with_exo=False,**c)
    ex=run_dynamic_simulation(with_exo=True,exo_fit0=fit,exo_k_decay=0.0,phase_exo_worn=[True]*nph,**c)
    r=dict(case=case,mass=mass,fit=fit,cap_scaled=cap,duration_min=d['duration_min']); r.update(summ(no,ex))
    for m in bp.MAX_FORCES_3D: bp.MAX_FORCES_3D[m]=FMAX0[m]
    return r

def log(*a):
    print(time.strftime('%H:%M:%S'),*a,flush=True)

if __name__=='__main__':
    what=sys.argv[1:]
    with Pool(int(os.environ.get('N_WORKERS','2'))) as pool:
        if 'det' in what:
            jobs=[('REF',82.0,0.95,False,None),('REF',82.0,1.0,False,None)]
            jobs+=[(pid,82.0,0.95,False,rpc.CITED[pid][0]) for pid in rp.ORDER]          # 15 procedures at cited times
            jobs+=[('PRIMARY_TKA',82.0,s,False,106) for s in (0.4,0.6,0.8,1.0,1.2,1.4)]  # torque (0.95 is in procedures)
            for m in (60.0,72.0,92.0,104.0): jobs+=[('PRIMARY_TKA',m,0.95,False,106),('PRIMARY_TKA',m,0.95,True,106)]
            jobs+=[('PRIMARY_TKA',82.0,0.95,True,106)]
            rows=pool.map(det,jobs); pd.DataFrame(rows).to_csv(f'{OUT}/deterministic.csv',index=False); log('det done',len(rows))
        if 'tka' in what:
            rows=pool.map(proc_one,[('PRIMARY_TKA',i,106) for i in range(100)])
            pd.DataFrame(rows).to_csv(f'{OUT}/tka_mc.csv',index=False); log('tka done')
        for key in [k for k in SETS if k in what]:
            rows=pool.map(var_one,[(i,SETS[key]) for i in range(100)])
            pd.DataFrame(rows).to_csv(f'{OUT}/var_{key}.csv',index=False); log(key,'done')
        if 'procmc' in what:
            N=int(os.environ.get('PROC_N','20'))
            jobs=[(pid,i,rpc.CITED[pid][0]) for pid in rp.ORDER if pid!='PRIMARY_TKA' for i in range(N)]
            rows=pool.map(proc_one,jobs); pd.DataFrame(rows).to_csv(f'{OUT}/proc_mc.csv',index=False); log('procmc done',len(rows))
