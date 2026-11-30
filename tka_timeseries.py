import sys; sys.path.insert(0,'.')
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
from analysis.dynamic_simulation import run_dynamic_simulation
from model.ortho_surgery_library import get_procedure
p=get_procedure('PRIMARY_TKA'); d=p.default_duration_min; ch=p.get_chunks(d)
c=dict(surgery_id=p.id,surgery_chunks=ch,duration_min=d,dt_seconds=5.0,mode='3d',body_mass_kg=82.0,height_m=1.77,sex='male')
no=run_dynamic_simulation(with_exo=False,**c); ex=run_dynamic_simulation(with_exo=True,exo_fit0=0.95,exo_k_decay=0.0,phase_exo_worn=[True]*len(ch),**c)
out=pd.DataFrame(dict(time_min=no.time_min,flex=no.flexion_deg,comp_off=no.compression_N,comp_on=ex.compression_N,cum_off=no.cumulative_dose_MNs,cum_on=ex.cumulative_dose_MNs,M_exo=ex.M_exo))
out.to_csv('results/tka_timeseries_meansurgeon.csv',index=False); print(out.iloc[-1]); print(ch)
