import os; HERE = os.path.dirname(os.path.abspath(__file__))
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.polynomial import chebyshev as C
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'mathtext.fontset':'cm'})
INK='#1E1810'; ACC='#B85820'; FAINT='#8A7D66'; BAND='#E8B48C'
T=os.path.join(HERE, '../../data/regular-polygons/')
def cheb_P(k):
    d=k+1; c=np.zeros(d+1); c[d]=(d-2)/(2*(d-1)); c[d-2]=-d/(2*(d-1)); return c
def panel(ax,c,phi,k,env=None,lim=1.35,title=None):
    th=np.linspace(0,2*np.pi,400); ax.plot(np.cos(th),np.sin(th),ls=(0,(3,3)),color=FAINT,lw=0.6)
    V=np.array([[np.cos(phi+2*np.pi*j/k),np.sin(phi+2*np.pi*j/k)] for j in range(k)])
    ax.fill(V[:,0],V[:,1],color=ACC,alpha=0.10,lw=0); ax.plot(np.r_[V[:,0],V[0,0]],np.r_[V[:,1],V[0,1]],color=ACC,lw=0.9)
    x=np.linspace(-lim,lim,3000); y=C.chebval(x,c)
    if env is not None:
        X,lo,hi=env; nodes=np.sort(V[:,0]); u0,u1=nodes[0],nodes[-1]
        kn=sorted([(u,0,0) for u in nodes]+[(u,l,h) for u,l,h in zip(X,lo,hi) if u0<u<u1 and min(abs(nodes-u))>1e-9])
        ku=np.array([q[0] for q in kn]); kl=np.array([q[1] for q in kn]); kh=np.array([q[2] for q in kn])
        xm=x[(x>=u0)&(x<=u1)]; ym=C.chebval(xm,c)
        ax.fill_between(xm,ym+np.interp(xm,ku,kl),ym+np.interp(xm,ku,kh),color=BAND,alpha=0.55,lw=0)
    y=np.where(abs(y)>5,np.nan,y); ax.plot(x,y,color=INK,lw=1.2)
    ax.plot(V[:,0],V[:,1],'o',ms=3.2,color=ACC,mec='white',mew=0.5,zorder=5)
    ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim); ax.set_aspect('equal'); ax.axhline(0,color=FAINT,lw=0.4); ax.axvline(0,color=FAINT,lw=0.4)
    ax.set_xticks([-1,0,1]); ax.set_yticks([-1,0,1]); ax.tick_params(labelsize=7)
    if title: ax.set_title(title,fontsize=9)
NAMES={3:'triangle',4:'square',5:'pentagon',6:'hexagon'}
# Fig 1: Chebyshev solutions
fig,axs=plt.subplots(1,4,figsize=(7.2,2.0))
for ax,k in zip(axs,(3,4,5,6)):
    panel(ax,cheb_P(k),3*np.pi/(2*k),k,title=f'{NAMES[k]}: $P\'\\propto T_{k}$, deg {k+1}')
fig.tight_layout(); fig.savefig('fig-chebyshev.pdf')
# Fig 2: staircases with true t axis
fig,axs=plt.subplots(2,2,figsize=(6.6,3.9))
for ax,k in zip(axs.ravel(),(3,4,5,6)):
    d=json.load(open(T+f'data-{k}.json'))
    ts=np.array([r['t'] for r in d]); ds=np.array([r['deg'] for r in d])
    def side_path(rows):            # rows from the centre outwards; jump exactly at each crossover (rigid) t
        px=[0.0]; py=[rows[0]['deg']]
        for a,b in zip(rows,rows[1:]+[None]):
            px.append(a['t']); py.append(a['deg'])
            if b is not None and b['deg']!=a['deg']:
                tc=a['t'] if a['rigid'] else b['t']; px+= [tc,tc]; py+=[a['deg'],b['deg']]
        return np.array(px),np.array(py)
    paths=[]
    for sg in (-1,1):
        rows=sorted([r for r in d if sg*r['t']>1e-12],key=lambda r:sg*r['t'])
        px,py=side_path(rows); paths.append((px,py))
        ax.plot(px,py,color=INK,lw=1.1)
        ax.plot([0],[py[0]],'o',ms=3.4,mfc='white',mec=INK,mew=0.8,zorder=4)   # open: t=0 is not on this step
    ax.plot([0],[k+1],'o',ms=3.6,color=ACC,zorder=5)   # the Chebyshev point: an isolated jump point
    rig=[r for r in d if r['rigid'] and abs(r['t'])>1e-12]
    ax.plot([r['t'] for r in rig],[r['deg'] for r in rig],'o',ms=2.6,color=ACC)
    ax.set_xlim(-1,1); ax.set_title(NAMES[k],fontsize=9); ax.set_ylim(k,max(ds)+1)
    ax.set_yticks(range(k+1,max(ds)+1,2)); ax.tick_params(labelsize=7); ax.grid(axis='y',color='#ddd',lw=0.4)
    ax.set_xlabel('$t=\\cos k\\varphi$',fontsize=8); ax.set_ylabel('least degree',fontsize=8)
    if k==6:   # the degree-17 sliver between 0.49588 and 0.49798 is invisible at this scale: zoom in
        ins=ax.inset_axes([0.60,0.07,0.38,0.34])
        ins.plot(*paths[1],color=INK,lw=1.0)
        rr=[r for r in rig if 0.4945<r['t']<0.4995]
        ins.plot([r['t'] for r in rr],[r['deg'] for r in rr],'o',ms=2.4,color=ACC)
        ins.set_xlim(0.4945,0.4995); ins.set_ylim(12,20); ins.set_yticks([13,17,19]); ins.set_xticks([0.495,0.497,0.499])
        ins.tick_params(labelsize=5.5,length=2,pad=1); ins.set_facecolor('white')

        ax.indicate_inset_zoom(ins,edgecolor=FAINT,lw=0.5)
fig.tight_layout(); fig.savefig('fig-staircases.pdf')
# Fig 3: envelopes
fig,axs=plt.subplots(1,2,figsize=(6.4,3.0))
for ax,(k,deg,frac,ttl) in zip(axs,((3,6,0.6,'triangle, degree 6'),(5,14,0.5,'pentagon, degree 14'))):
    d=json.load(open(T+f'data-{k}.json')); E=json.load(open(T+f'env-{k}.json')); X=np.array(E['x']); n=len(X)
    idx=[j for j,r in enumerate(d) if r['deg']==deg and r['t']>0 and not r['rigid']]; j=idx[int(frac*(len(idx)-1))]
    r=d[j]; v=E['rows'][str(j)]
    panel(ax,np.array(r['c']),r['phi'],k,env=(X,v[:n],v[n:2*n]),lim=1.3,title=f'{ttl}, $t={r["t"]:.3f}$')
    print(k,deg,'t',r['t'])
fig.tight_layout(); fig.savefig('fig-envelopes.pdf')
# Fig 4: square crossover polynomial at t=-3/5
fig,ax=plt.subplots(figsize=(3.0,3.0))
c=C.poly2cheb([0,0,0,-17.5,0,52.5,0,-37.5])   # -(5/2)(15x^7-21x^5+7x^3)
# its extrema
mono=np.array([0,0,0,-17.5,0,52.5,0,-37.5]); dr=np.roots(np.polyder(mono[::-1])); dr=np.sort(dr[abs(dr.imag)<1e-9].real)
pts=[(x0,np.polyval(mono[::-1],x0)) for x0 in dr]; print('crit',np.round(pts,4), 'radii',[round(np.hypot(*p),6) for p in pts])
ext=[p for p in pts if abs(p[0])>1e-6]; phi=np.arctan2(ext[0][1],ext[0][0])
panel(ax,c,phi,4,lim=1.3,title='square, $t=-3/5$, degree 7')
fig.tight_layout(); fig.savefig('fig-square.pdf')
