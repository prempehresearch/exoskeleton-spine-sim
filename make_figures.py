"""Black-and-white figures for the Ergonomics submission from results/ (1200 dpi greyscale TIFF)."""
import os, math, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
R,OUT='results','figures'; os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','Helvetica'],'font.size':8,
 'axes.linewidth':0.8,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
DARK,MID,LIGHT='#000000','#6e6e6e','#bdbdbd'
def r1(x): return f'{math.floor(x*10+0.5+1e-9)/10:.1f}'
def save(fig,name):
    fig.savefig(f'{OUT}/{name}.png',bbox_inches='tight',dpi=1200); plt.close(fig)
    im=Image.open(f'{OUT}/{name}.png').convert('L'); im.save(f'{OUT}/{name}.tif',dpi=(1200,1200),compression='tiff_lzw')
    os.remove(f'{OUT}/{name}.png')
def fig1():
    sw=pd.read_csv(f'{R}/flexion_sweep_3d.csv')
    fig,a=plt.subplots(figsize=(5.0,3.2))
    a.plot(sw.flex,sw.comp_off,color=DARK,lw=1.8,label='No exoskeleton'); a.plot(sw.flex,sw.comp_on,color=MID,lw=1.8,ls='--',label='With exoskeleton')
    a.axhline(3400,color=DARK,lw=0.8,ls=':'); a.axvline(15,color=MID,lw=0.6,ls=':'); a.axvline(45,color=MID,lw=0.6,ls=':')
    a.text(16,3330,'NIOSH action limit (3,400 N)',va='top',fontsize=8)
    a.text(15.6,150,'Device engages',fontsize=8); a.text(45.6,150,'Full torque (25 Nm)',fontsize=8)
    a.set_xlabel('Trunk flexion (degrees)'); a.set_ylabel('L4-L5 compression (N)'); a.set_xlim(0,60); a.set_ylim(0,3600)
    a.legend(loc='upper left',bbox_to_anchor=(0.25,0.88)); fig.tight_layout(); save(fig,'Figure_1')
def fig2():
    names=[('anthro','Body size and duration only'),('recruit','Recruitment strategy'),('jitter','Posture variability'),('fit','Device fit'),
           ('comply','Wear consistency (95%)'),('all','All sources, 95% wear'),('primary','Primary analysis, always worn')]
    fig,ax=plt.subplots(figsize=(6.5,3.4)); rng=np.random.default_rng(1); xmax=0
    data=[pd.read_csv(f'{R}/var_{k}.csv').dose_red_pct.values for k,_ in names]
    xmax=math.ceil(max(d.max() for d in data))+0.5
    for i,((k,lab),d) in enumerate(zip(names,data)):
        y=len(names)-1-i
        ax.scatter(d,y+rng.uniform(-0.18,0.18,len(d)),s=7,facecolor='white',edgecolor=MID,lw=0.6,zorder=2)
        lo,hi=np.percentile(d,[2.5,97.5]); ax.plot([lo,hi],[y,y],color=DARK,lw=1.6,zorder=3); ax.plot(d.mean(),y,marker='D',ms=6,color=DARK,zorder=4)
        ax.text(xmax+0.1,y,f'{r1(d.mean())}% ({r1(lo)} to {r1(hi)})',va='center',fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([n[1] for n in names][::-1])
    ax.set_xlabel('Reduction in cumulative L4-L5 compressive dose (%)'); ax.set_xlim(0,xmax); ax.axhline(0.5,color=LIGHT,lw=0.8)
    ax.text(xmax+0.1,len(names)-0.4,'Mean (95% range)',fontsize=8,fontweight='bold'); fig.tight_layout(); save(fig,'Figure_2')
def fig3():
    ts=pd.read_csv(f'{R}/tka_timeseries_meansurgeon.csv')
    fig,(a,b)=plt.subplots(2,1,figsize=(6.5,4.8))
    a.plot(ts.time_min,ts.comp_off,color=DARK,lw=0.8,label='No exoskeleton'); a.plot(ts.time_min,ts.comp_on,color=MID,lw=0.8,ls='--',label='With exoskeleton')
    a.axhline(3400,color=DARK,lw=0.6,ls=':'); a.set_ylabel('L4-L5 compression (N)'); a.set_xlabel('Case time (min)'); a.legend(loc='lower right',ncol=2)
    b.plot(ts.time_min,ts.cum_off,color=DARK,lw=1.6); b.plot(ts.time_min,ts.cum_on,color=MID,lw=1.6,ls='--')
    e0,e1=ts.cum_off.iloc[-1],ts.cum_on.iloc[-1]
    b.annotate(f'{e0:.2f}',(ts.time_min.iloc[-1],e0),xytext=(4,0),textcoords='offset points',va='center')
    b.annotate(f'{e1:.2f}',(ts.time_min.iloc[-1],e1),xytext=(4,0),textcoords='offset points',va='center')
    b.set_ylabel('Cumulative dose (MN·s)'); b.set_xlabel('Case time (min)')
    for ax,l in ((a,'A'),(b,'B')): ax.text(-0.09,1.02,l,transform=ax.transAxes,fontsize=10,fontweight='bold')
    fig.tight_layout(); save(fig,'Figure_3')
LAB={'PRIMARY_TKA':'Primary TKA','PRIMARY_THA':'Primary THA','REVISION_TKA':'Revision TKA','REVISION_THA':'Revision THA','KNEE_ARTHRO':'Knee arthroscopy',
 'ACL_RECON':'ACL reconstruction','LUMBAR_FUSION':'Posterior lumbar fusion','IM_NAIL':'IM nailing','ORIF_FRACTURE':'Extremity fracture ORIF',
 'SHOULDER_ARTHRO':'Shoulder arthroscopy','HIP_ARTHRO':'Hip arthroscopy','MICRODISCECTOMY':'Microdiscectomy','ANKLE_ORIF':'Ankle fracture ORIF',
 'TOTAL_ANKLE':'Total ankle arthroplasty','SHOULDER_ARTHROPLASTY':'Shoulder arthroplasty'}
def fig4():
    import json; S=json.load(open('stats.json')); pr=pd.DataFrame(S['proc']).sort_values('dose_no')
    lab=[LAB[c]+(' *' if str(e).startswith('Direct') else '') for c,e in zip(pr.case,pr.evidence)]; y=np.arange(len(pr))
    fig,ax=plt.subplots(figsize=(6.5,4.6))
    ax.barh(y+0.19,pr.dose_no,height=0.36,color='white',edgecolor=DARK,lw=0.8,label='No exoskeleton')
    ax.barh(y-0.19,pr.dose_exo,height=0.36,color=MID,edgecolor=DARK,lw=0.8,label='With exoskeleton')
    for yi,(d0,r) in enumerate(zip(pr.dose_no,pr.dose_red_pct)): ax.text(d0+0.25,yi+0.19,f'-{r1(r)}%',va='center')
    ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_xlabel('Cumulative L4-L5 compressive dose per case (MN·s)')
    ax.set_xlim(0,math.ceil(pr.dose_no.max()/5)*5); ax.legend(loc='lower right'); fig.tight_layout(); save(fig,'Figure_4')
import sys
for f in sys.argv[1:]: globals()['fig'+f]()
print('ok',sys.argv[1:])
