import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
R='/home/claude/cap/'; O='/tmp/rep/fig/'
C=dict(a='#1f4e79',b='#c0792a',c='#5b8a72',d='#8a8a8a',e='#9b3d3d')
# 1 workflow
fig,ax=plt.subplots(figsize=(7.2,4.6)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,64)
def box(x,y,w,h,t,fc='#eef2f6',ec='#1f4e79',fs=7.5,b=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1',fc=fc,ec=ec,lw=1)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if b else 'normal',wrap=True)
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',color='#444',lw=1))
box(1,44,22,18,'Data layer\nCopernicus DEM, ERA5 rain,\nlandslide inventory, OSM roads,\nWorldCover, WorldPop, JRC water,\nGLiM, GEM faults, districts',fc='#f4efe6',ec=C['b'])
box(28,52,20,10,'A0 Feature admission\n(gain > seed spread,\npositive on every seed)')
box(28,38,20,10,'Hazard model (RF)\n14 terrain features,\n3 km spatial-block CV')
box(53,52,20,10,'A3 Rainfall coupling\n(case-crossover,\nERA5 scenarios)')
box(53,38,20,10,'A1 Learned preferences\n(resource-selection\nfunction on real roads)')
box(78,45,21,17,'A2 Lifecycle cost\nbuild + upkeep + repair\n+ closure + user\n(placeholder rates)')
box(28,22,20,10,'A5 Transfer tests\n(rain, hazard map, routes\non unseen tiles)',fc='#eef5f0',ec=C['c'])
box(53,22,20,10,'A6 District hold-out,\nNSGA-II, AHP\nstakeholders',fc='#eef5f0',ec=C['c'])
box(1,4,46,13,'A7 Integrated evaluator (one path, six objectives)\nflood screening, traffic proxy, detour and closure,\nbridges, gorges, tunnels, hydrology, geometry,\nenvironment, other hazards',fc='#e3ecf5',b=False)
box(52,4,22,13,'Multi-objective search\n+ stakeholder choice\n(five AHP weight sets)')
box(79,4,20,13,'Road Twin Console\n(interactive planner)',fc='#e3ecf5',b=True)
for a in [(23,53,28,57),(23,50,28,43),(48,57,53,57),(48,43,53,43),(73,57,78,55),(73,43,78,50),(38,38,38,32),(63,38,63,32),(38,22,24,17),(63,22,66,17),(74,10.5,79,10.5),(47,10.5,52,10.5)]: arr(*a)
ax.text(50,0.5,'Solid boxes in blue are the built decision pipeline; green boxes are evidence tests that decide what is trusted.',ha='center',fontsize=7,style='italic')
plt.savefig(O+'workflow.png',dpi=220,bbox_inches='tight'); plt.close()
# 2 admission
a=pd.read_csv(R+'a0_out/admission.csv'); fig,ax=plt.subplots(figsize=(5.8,3)); x=np.arange(len(a))
ax.bar(x,a.mean_gain,yerr=a.gain_sd,color=C['a'],capsize=4,width=.55); ax.axhline(a.seed_sd.iloc[0],color=C['e'],ls='--',lw=1.2); ax.text(3.45,a.seed_sd.iloc[0]+0.002,'seed spread 0.044',color=C['e'],ha='right',fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([f"{b.title()}\n({l} layers)" for b,l in zip(a.block,a.layers)]); ax.set_ylabel('Mean AUC gain over terrain-only (0.850)'); ax.axhline(0,color='k',lw=.6)
plt.savefig(O+'admission.png',dpi=220,bbox_inches='tight'); plt.close()
# 3 district
d=pd.read_csv(R+'a6/results/district_holdout_summary.csv'); d['v']=d.apply(lambda r:'RF, no elevation' if 'no elev' in r.variant else ('Frequency ratio' if r.model=='FR' else 'Random Forest'),axis=1)
pv=d.pivot(index='district',columns='v',values='heldout_auc').sort_values('Random Forest'); fig,ax=plt.subplots(figsize=(6.2,3.6)); y=np.arange(len(pv)); h=.27
for i,(k,c) in enumerate([('Random Forest',C['a']),('Frequency ratio',C['b']),('RF, no elevation',C['d'])]): ax.barh(y+(i-1)*h,pv[k],h,label=k,color=c)
ax.set_yticks(y); ax.set_yticklabels(pv.index); ax.axvline(.5,color='k',lw=.6,ls=':'); ax.set_xlim(.45,.9); ax.set_xlabel('AUC on the district left out of training'); ax.legend(fontsize=7,loc='lower right')
plt.savefig(O+'district.png',dpi=220,bbox_inches='tight'); plt.close()
# 4 routes
m=['Shortest path','Calibrated on\n10 roads','Hand-set\nweights','Learned:\nterrain','Learned: terrain\n+ land cover','Learned, no built-up\nor bare (safe)']; v=[.19,.35,.377,.351,.461,.441]; s=[.014,.02,.023,.019,.019,.016]
fig,ax=plt.subplots(figsize=(6.2,3.2)); ax.bar(range(6),v,yerr=s,capsize=3,color=[C['d'],C['b'],C['b'],C['c'],C['a'],C['a']],width=.6); ax.set_xticks(range(6)); ax.set_xticklabels(m,fontsize=7); ax.set_ylabel('Corridor F1 at 150 m'); [ax.text(i,x+.02+s[i],f'{x:.2f}',ha='center',fontsize=8) for i,x in enumerate(v)]; ax.set_ylim(0,.58)
plt.savefig(O+'routes.png',dpi=220,bbox_inches='tight'); plt.close()
# 5 transfer
tiles=['N30 E077','N31 E076','N31 E077']; meth=['Shortest','Hand-set','Calibrated','Learned, transferred','Learned, in-region']
vals=np.array([[.190,.309,.253,.388,.369],[.169,.257,.248,.329,.353],[.211,.455,.357,.406,.408]]); fig,ax=plt.subplots(figsize=(6.4,3.2)); w=.16
for j,(mm,c) in enumerate(zip(meth,[C['d'],C['b'],'#d9b98a',C['a'],'#7fa3c7'])): ax.bar(np.arange(3)+(j-2)*w,vals[:,j],w,label=mm,color=c)
ax.set_xticks(range(3)); ax.set_xticklabels(tiles); ax.set_ylabel('Corridor F1 at 150 m'); ax.legend(fontsize=7,ncol=3,loc='upper left',frameon=False); ax.set_ylim(0,.62)
plt.savefig(O+'transfer.png',dpi=220,bbox_inches='tight'); plt.close()
# 6 lifecycle
a2=pd.read_csv(R+'a2_out/summary.csv'); fig,ax=plt.subplots(figsize=(5.8,3.4)); sel=a2[a2.method!='Real road']
for _,r in sel.iterrows():
    col=C['a'] if 'Learned' in r.method else C['b'] if 'Lifecycle' in r.method else C['c'] if 'Blend' in r.method else C['d']; ax.scatter(r.npv_vs_real_road_mean,r.f150_mean,color=col,s=28)
lab={'Learned (A1)':(6,4),'Hand-set':(6,-10),'Shortest':(-60,6),'Lifecycle-optimal':(6,6),'Blend 50% learned':(6,4),'Lifecycle, hazard weight x100':(6,-4)}
for _,r in sel.iterrows():
    if r.method in lab: ax.annotate(r.method.replace('Lifecycle, hazard weight x100','Lifecycle, hazard x100'),(r.npv_vs_real_road_mean,r.f150_mean),xytext=lab[r.method],textcoords='offset points',fontsize=7)
ax.axvline(1,color='k',lw=.6,ls=':'); ax.text(1.01,.22,'real road = 1.0',fontsize=7,rotation=90); ax.set_xlabel('Lifecycle cost relative to the real road (placeholder rates)'); ax.set_ylabel('Corridor F1 at 150 m')
plt.savefig(O+'lifecycle.png',dpi=220,bbox_inches='tight'); plt.close()
# 7 console crop
im=Image.open('/tmp/t/f4.png'); W,H=im.size; im.crop((0,int(H*0.04),W,int(H*0.42))).save(O+'console.png')
# 8 geometry
P=json.load(open(R+'a7/results/twin_report.json'))['pairs']; real=[p['real']['info']['development_m'] for p in P]; fr=[[x['info']['development_m'] for x in p['front']] for p in P]
fig,ax=plt.subplots(figsize=(5.8,3.2)); x=np.arange(6); ax.bar(x-.2,real,.38,color=C['b'],label='Existing road'); ax.bar(x+.2,[np.median(f) for f in fr],.38,color=C['a'],label='Searched routes (median)',yerr=[[np.median(f)-min(f) for f in fr],[max(f)-np.median(f) for f in fr]],capsize=2)
ax.set_xticks(x); ax.set_xticklabels([f'Pair {i+1}' for i in x]); ax.set_ylabel('Extra road length needed to climb (m)'); ax.legend(fontsize=7)
plt.savefig(O+'geometry.png',dpi=220,bbox_inches='tight'); plt.close()
print('ok')
