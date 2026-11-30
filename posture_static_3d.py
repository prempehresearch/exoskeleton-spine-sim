"""Static 3D evaluation (zero velocity) of the five canonical postures and a 0-60 deg flexion sweep,
82 kg / 1.77 m surgeon, with and without exoskeleton (fit 0.95). Uses the same functions as the
3D time-series loop in analysis/dynamic_simulation.py."""
import os, sys
sys.path.insert(0,'.')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from analysis.dynamic_simulation import _get_l_opt
from simulation.inverse_dynamics import compute_dynamic_moment_3d
from simulation.hill_muscle import (trunk_angle_to_fiber_length, trunk_velocity_to_fiber_velocity,
                                    force_length_active, force_velocity, force_passive)
from simulation.optimization import run_optimization_3d
from simulation.joint_reactions import compute_joint_reactions_3d
from model.body_params import MUSCLE_3D_NAMES, MAX_FORCES_3D, MOMENT_ARMS_3D, compute_cocontraction_level, MUSCLE_ROLES_3D
from model.posture_library import POSTURES
MASS,H=82.0,1.77
def static(fl,lb,rot,exo,fit=0.95):
    dyn=compute_dynamic_moment_3d(fl,0,0,lb,0,0,rot,0,0,with_exo=exo,body_mass_kg=MASS,height_m=H,sex='male',exo_fit_factor=fit)
    b={}
    for m in MUSCLE_3D_NAMES:
        fm=MAX_FORCES_3D[m]; r=abs(MOMENT_ARMS_3D[m][0]); lo=_get_l_opt(m)
        ln=trunk_angle_to_fiber_length(fl,optimal_length_m=lo,moment_arm_m=r)
        vn=trunk_velocity_to_fiber_velocity(0.0,moment_arm_m=r,optimal_length_m=lo)
        fp=fm*force_passive(ln); b[m]=(float(fp),float(fp+fm*force_length_active(ln)*force_velocity(vn)))
    cc=np.clip(compute_cocontraction_level(fl,0.0),0,0.25)
    for m in MUSCLE_3D_NAMES:
        if MUSCLE_ROLES_3D.get(m) in ('flexor','oblique'):
            c=cc*MAX_FORCES_3D[m]; lo_,hi_=b[m]; b[m]=(max(lo_,c),max(hi_,c))
    ms,mf,mt=dyn['M_req_sagittal'],dyn['M_req_frontal'],dyn['M_req_transverse']
    f=run_optimization_3d(ms,mf,mt,muscle_bounds=b) if max(abs(ms),abs(mf),abs(mt))>0.5 else {m:b[m][0] for m in MUSCLE_3D_NAMES}
    r=compute_joint_reactions_3d(f,fl,lb,rot,MASS)
    ext=sum(v for m,v in f.items() if MUSCLE_ROLES_3D.get(m)=='extensor')
    return dict(M_sag=dyn['M_sagittal'],M_exo=dyn['M_exo'],comp=r['F_compression_N'],shear_ap=r['F_shear_AP_N'],
                idp=r['disc_pressure_MPa'],muscle=r['F_muscle_total_N'],extensor=ext)
rows=[]
for p in POSTURES:
    a=static(p.trunk_flexion_deg,p.lateral_bend_deg,p.axial_rotation_deg,False)
    e=static(p.trunk_flexion_deg,p.lateral_bend_deg,p.axial_rotation_deg,True)
    rows.append(dict(posture=p.id,label=p.label,flex=p.trunk_flexion_deg,lat=p.lateral_bend_deg,rot=p.axial_rotation_deg,
        M_sag=a['M_sag'],M_exo=e['M_exo'],comp_off=a['comp'],comp_on=e['comp'],comp_red_pct=100*(a['comp']-e['comp'])/a['comp'],
        ext_off=a['extensor'],ext_on=e['extensor'],ext_red_pct=100*(a['extensor']-e['extensor'])/max(a['extensor'],1e-9),
        shear_off=a['shear_ap'],shear_on=e['shear_ap'],idp_off=a['idp'],idp_on=e['idp']))
pd.DataFrame(rows).round(3).to_csv('results/postures_static_3d.csv',index=False)
print(pd.DataFrame(rows).round(1).to_string(index=False))
sw=[]
for fl in range(0,61,2):
    a=static(fl,0,0,False); e=static(fl,0,0,True)
    sw.append(dict(flex=fl,comp_off=a['comp'],comp_on=e['comp'],M_exo=e['M_exo']))
pd.DataFrame(sw).round(2).to_csv('results/flexion_sweep_3d.csv',index=False)
print(pd.DataFrame(sw).iloc[::5].round(0).to_string(index=False))
