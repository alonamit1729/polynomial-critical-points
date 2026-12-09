import os; HERE = os.path.dirname(os.path.abspath(__file__))
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':0.6,'mathtext.fontset':'cm'})
INK='#1E1810'; ACC='#B85820'; FAINT='#8A7D66'
S=os.path.join(HERE, '../../general/shapes/')
fig,axs=plt.subplots(2,2,figsize=(6.6,4.0))
for ax,(key,name,k) in zip(axs.ravel(),(('tri-eq','triangle',3),('quad-sq','square',4),('reg-5','pentagon',5),('reg-6','hexagon',6))):
    d=json.load(open(S+f'out_{key}.json')); rows=[r for r in d['rows'] if r]
    lim=90/k
    R=[r for r in rows if abs(np.degrees(r['a']))<lim-0.2 and abs(r['a'])>1e-9]
    for fld,col,ls,lw,lab in (('s',INK,'-',1.1,'strongly realizable, $d_s$'),('w',ACC,'-',0.9,'realizable, $d$')):
        for side in (-1,1):
            rr=sorted([r for r in R if side*r['a']>0 and r.get(fld) is not None],key=lambda r:side*r['a'])
            a=np.array([np.degrees(r['a']) for r in rr]); v=np.array([r[fld] for r in rr])
            ax.step(a,v,where='mid',color=col,lw=lw,ls=ls,label=lab if side==1 else None,zorder=3 if fld=='w' else 2)
    ax.plot([0],[k+1],'o',ms=3.6,color=ACC,zorder=5)
    ax.set_xlim(-lim,lim); ax.set_ylim(k,22.5); ax.set_title(name,fontsize=9)
    ax.set_yticks(range(k+1,23,2) if k%2==0 else range(k+1,23,2)); ax.tick_params(labelsize=7); ax.grid(axis='y',color='#ddd',lw=0.4); ax.set_axisbelow(True)
    ax.set_xlabel('rotation from the Chebyshev position (degrees)',fontsize=7.5); ax.set_ylabel('least degree',fontsize=8)
    if k==3: ax.legend(fontsize=6.8,frameon=False,loc='upper center')
fig.tight_layout(); fig.savefig('fig-both.pdf'); print('ok')
