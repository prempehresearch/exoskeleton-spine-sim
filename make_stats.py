"""Every number quoted in the Nov 2026 manuscript, from results/ -> stats.json"""
import json, os, numpy as np, pandas as pd
from scipy import stats as st
R='results'; S={}
def ci(diff):
    diff=np.asarray(diff); m=diff.mean(); se=diff.std(ddof=1)/np.sqrt(len(diff)); t=st.t.ppf(0.975,len(diff)-1)
    return m, m-t*se, m+t*se
def wil(a,b): return float(st.wilcoxon(a,b).pvalue)
def pop(df, tag=''):
    d=df['dose_red_pct'+tag]; p=df['peak_red_pct'+tag]
    dd=df['dose_no'+tag]-df['dose_exo'+tag]; pdif=df['peak_no'+tag]-df['peak_exo'+tag]
    m,lo,hi=ci(dd); pm,plo,phi=ci(pdif)
    return dict(n=len(df),dose_mean=d.mean(),dose_sd=d.std(),dose_lo=np.percentile(d,2.5),dose_hi=np.percentile(d,97.5),
        dose_min=d.min(),dose_max=d.max(),neg=int((d<=0).sum()),peak_mean=p.mean(),peak_sd=p.std(),
        peak_lo=np.percentile(p,2.5),peak_hi=np.percentile(p,97.5),peak_neg=int((p<=0).sum()),
        dose_off=df['dose_no'+tag].mean(),dose_on=df['dose_exo'+tag].mean(),peak_off=df['peak_no'+tag].mean(),peak_on=df['peak_exo'+tag].mean(),
        dose_diff=m,dose_diff_lo=lo,dose_diff_hi=hi,peak_diff=pm,peak_diff_lo=plo,peak_diff_hi=phi,
        p_dose=wil(df['dose_no'+tag],df['dose_exo'+tag]),p_peak=wil(df['peak_no'+tag],df['peak_exo'+tag]))
for k in ['primary','anthro','recruit','fit','comply','jitter','all']:
    f=f'{R}/var_{k}.csv'
    if os.path.exists(f):
        df=pd.read_csv(f); S[k]=pop(df)
        if k=='primary':
            S[k]['n_peak_over_niosh']=int((df.peak_no>3400).sum()); S[k]['max_peak_no']=float(df.peak_no.max())
            S[k]['n_peak_over_niosh_exo']=int((df.peak_exo>3400).sum())
            r,pp=st.pearsonr(df.mass_kg,df.peak_red_pct); S[k]['corr_mass_peakred']=r; S[k]['corr_p']=pp
            S[k]['mass_min']=df.mass_kg.min(); S[k]['mass_max']=df.mass_kg.max()
            S['primary_lower']=pop(df,'_lower'); S['primary_upper']=pop(df,'_upper')
for sex in ('male','female'):
    f=f'{R}/scaled_EnsembleB_fitted_worn_{sex}.csv'
    if os.path.exists(f):
        df=pd.read_csv(f); d=df.dose_reduction_pct
        S['scaled_'+sex]=dict(n=len(df),dose_mean=d.mean(),dose_lo=np.percentile(d,2.5),dose_hi=np.percentile(d,97.5),
            dose_off=df.dose_no_exo_MNs.mean(),neg=int((d<=0).sum()))
if 'scaled_male' in S and 'scaled_female' in S:
    S['scaled_mwu_p']=float(st.mannwhitneyu(pd.read_csv(f'{R}/scaled_EnsembleB_fitted_worn_male.csv').dose_reduction_pct,
        pd.read_csv(f'{R}/scaled_EnsembleB_fitted_worn_female.csv').dose_reduction_pct).pvalue)
f=f'{R}/tka_mc.csv'
if os.path.exists(f):
    t=pd.read_csv(f); t['peak_red_N']=t.peak_no-t.peak_exo
    m,lo,hi=ci(t.peak_red_N); dm,dlo,dhi=ci(t.dose_no-t.dose_exo)
    S['tka']=dict(n=len(t),mass_min=t.mass.min(),mass_max=t.mass.max(),peak_off=t.peak_no.mean(),peak_off_sd=t.peak_no.std(),
        peak_on=t.peak_exo.mean(),peak_on_sd=t.peak_exo.std(),peak_red_N=m,peak_red_N_cilo=lo,peak_red_N_cihi=hi,
        peak_red_N_lo=np.percentile(t.peak_red_N,2.5),peak_red_N_hi=np.percentile(t.peak_red_N,97.5),peak_red_pct=t.peak_red_pct.mean(),
        dose_off=t.dose_no.mean(),dose_on=t.dose_exo.mean(),dose_saved=dm,dose_saved_lo=dlo,dose_saved_hi=dhi,
        dose_red_pct=t.dose_red_pct.mean(),dose_red_lo=np.percentile(t.dose_red_pct,2.5),dose_red_hi=np.percentile(t.dose_red_pct,97.5),
        p_dose=wil(t.dose_no,t.dose_exo),p_peak=wil(t.peak_no,t.peak_exo),neg=int((t.dose_red_pct<=0).sum()),
        n_over_niosh=int((t.peak_no>3400).sum()),n_over_niosh_exo=int((t.peak_exo>3400).sum()))
    g=[('Under 72 kg',t.mass<72),('72 to 92 kg',(t.mass>=72)&(t.mass<=92)),('Over 92 kg',t.mass>92)]
    S['tka_size']=[dict(group=a,n=int(b.sum()),peak_off=t.peak_no[b].mean(),peak_red_N=t.peak_red_N[b].mean(),
        peak_red_pct=t.peak_red_pct[b].mean(),dose_red_pct=t.dose_red_pct[b].mean()) for a,b in g]
    S['tka_kw_p']=float(st.kruskal(*[t.dose_red_pct[b] for _,b in g]).pvalue)
f=f'{R}/deterministic.csv'
if os.path.exists(f):
    D=pd.read_csv(f); S['det']=D.to_dict('records')
    import run_procedures_cited as rpc
    from model.ortho_surgery_library import get_procedure
    pr=D[(D.fit==0.95)&(~D.cap_scaled)&(D.mass==82.0)&(D.case!='REF')]
    pr=pr[[ (c in rpc.CITED and d==rpc.CITED[c][0]) for c,d in zip(pr.case,pr.duration_min)]].copy()
    pr['pct_ge30']=[round(get_procedure(c).pct_time_above_threshold(),1) for c in pr.case]
    pr['evidence']=[get_procedure(c).evidence_level for c in pr.case]
    pr['saved']=pr.dose_no-pr.dose_exo
    pr=pr.sort_values('dose_no',ascending=False); S['proc']=pr.to_dict('records')
    rho=st.spearmanr(pr.pct_ge30,pr.dose_red_pct)
    S['proc_range']=dict(dose_red_min=pr.dose_red_pct.min(),dose_red_max=pr.dose_red_pct.max(),peak_red_min=pr.peak_red_pct.min(),
        peak_red_max=pr.peak_red_pct.max(),saved_min=pr.saved.min(),saved_max=pr.saved.max(),rho=rho.correlation,rho_p=rho.pvalue,
        peak_no_max=pr.peak_no.max())
f=f'{R}/proc_mc.csv'
if os.path.exists(f):
    P=pd.read_csv(f); out=[]
    for pid,g in P.groupby('id'):
        out.append(dict(id=pid,n=len(g),p_dose=wil(g.dose_no,g.dose_exo),p_peak=wil(g.peak_no,g.peak_exo),
            neg=int((g.dose_red_pct<=0).sum()),peak_neg=int((g.peak_red_pct<=0).sum()),dose_red_mean=g.dose_red_pct.mean()))
    S['proc_mc']=out
S['postures']=pd.read_csv(f'{R}/postures_static_3d.csv').to_dict('records')
json.dump(S,open('stats.json','w'),indent=1,default=float)
print('stats written', list(S))
