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
    def nxt(r):
        sg=1 if r['t']>0 else -1
        later=[q for q in d if sg*q['t']>sg*r['t']+1e-12]
        return min(later,key=lambda q:abs(q['t']-r['t']))['deg'] if later else None
    for r in rig:
        up=nxt(r)
        ax.plot([r['t']],[r['deg']],'o',ms=2.6,mfc='white',mec=ACC,mew=0.7,zorder=5)
        if up: ax.plot([r['t']],[up],'o',ms=2.6,color=ACC,zorder=5)
    ax.set_xlim(-1,1); ax.set_title(NAMES[k],fontsize=9); ax.set_ylim(k,max(ds)+1)
    ax.set_yticks(range(k+1,max(ds)+1,2)); ax.tick_params(labelsize=7); ax.grid(axis='y',color='#ddd',lw=0.4)
    ax.set_xlabel('$t=\\cos k\\varphi$',fontsize=8); ax.set_ylabel('least degree',fontsize=8)
    if k==6:   # the degree-17 sliver between 0.49588 and 0.49798 is invisible at this scale: zoom in
        ins=ax.inset_axes([0.60,0.07,0.38,0.34])
        ins.plot(*paths[1],color=INK,lw=1.0)
        rr=[r for r in rig if 0.4945<r['t']<0.4995]
        for r in rr:
            ins.plot([r['t']],[r['deg']],'o',ms=2.4,mfc='white',mec=ACC,mew=0.6); up=nxt(r)
            if up: ins.plot([r['t']],[up],'o',ms=2.4,color=ACC)
        ins.set_xlim(0.4945,0.4995); ins.set_ylim(12,20); ins.set_yticks([13,17,19]); ins.set_xticks([0.495,0.497,0.499])
        ins.tick_params(labelsize=5.5,length=2,pad=1); ins.set_facecolor('white')

        ax.indicate_inset_zoom(ins,edgecolor=FAINT,lw=0.5)
fig.tight_layout(); fig.savefig('fig-staircases.pdf')
