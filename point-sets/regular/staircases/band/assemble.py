import json, numpy as np, glob, sys
from numpy.polynomial import chebyshev as C
import gn
GRID=np.linspace(-3,3,12001)
def polish(r,n):
    xs,ys,t=gn.nodes(r['phi'],n)
    base=np.zeros(n+1); base[n]=1; base[0]-=t
    degg=r['deg']-n-1
    def g_of(F):
        q,_=C.chebdiv(C.chebder(np.array(F)),base); q=np.r_[q,np.zeros(degg+1)][:degg+1]; return q
    def P_of(g):
        F=C.chebint(C.chebmul(base,g)); return C.chebadd(F,[ys[0]-C.chebval(xs[0],F)])
    A=np.array([np.diff(C.chebval(xs,C.chebint(C.chebmul(base,np.eye(degg+1)[k])))) for k in range(degg+1)]).T
    fix=lambda g: g+np.linalg.lstsq(A,np.diff(ys)-A@g,rcond=None)[0]
    gc=fix(g_of(r['c'])); sgn=np.sign(np.median(C.chebval(GRID,gc)))
    val=lambda g: sgn*C.chebval(GRID,g)
    gh=[]
    for F in r['gh']:
        g=fix(g_of(F))
        cmin=val(gc).min()
        for m in (0.03,0.08,0.2,0.4,0.7):
            gm=(1-m)*g+m*gc
            if val(gm).min()>=0.5*m*cmin: break
        else: continue
        gh.append(P_of(gm))
    Pc=P_of(gc)
    res=max([np.max(abs(C.chebval(xs,Pc)-ys))]+[np.max(abs(C.chebval(xs,F)-ys)) for F in gh])
    return Pc,gh,res,val(gc).min()/val(gc).max()
def signchanges(F):
    X=np.linspace(-4,4,200001); s=np.sign(C.chebval(X,C.chebder(np.array(F)))); s=s[s!=0]; return np.count_nonzero(np.diff(s))
def build(n):
    rows=[]
    if n==3:
        for D in (2,4,6,8,10,12):
            for r in json.load(open(f'band_{D}.json')): rows.append(dict(phi=r['phi'],t=r['t'],deg=r['deg'],rigid=bool(r.get('rigid',False)),c=r['c'],gh=r['gh'],side='+'))
    else:
        r=gn.members(np.pi/(2*n),n,0)
        rows.append(dict(phi=np.pi/(2*n),t=0.0,deg=n+1,rigid=True,c=r['c'].tolist(),gh=[],side='0'))
        for f in sorted(glob.glob(f'bandn_{n}*_*.json')):
            side='+' if f'_{n}p_' in f else '-'
            for r in json.load(open(f)): r['side']=side; rows.append(r)
    out=[]; worst=0; badc=[]
    for r in rows:
        Pc,gh,res,gmin=polish(r,n); worst=max(worst,res)
        if not r['rigid'] and signchanges(Pc)!=n: badc.append((round(r['t'],4),r['deg'],signchanges(Pc)))
        gh=[F for F in gh if signchanges(F)==n]
        out.append(dict(phi=r['phi'],t=r['t'],deg=r['deg'],rigid=r['rigid'],c=Pc.tolist(),gh=[g.tolist() for g in gh]))
    if n%2==1:   # mirror x -> -x gives the t<0 side
        mir=[]
        for r in out:
            if abs(r['t'])<1e-12: continue
            s=lambda F:[v*(-1)**k for k,v in enumerate(F)]
            mir.append(dict(phi=np.pi/n-r['phi'],t=-r['t'],deg=r['deg'],rigid=r['rigid'],c=s(r['c']),gh=[s(g) for g in r['gh']]))
        out+=mir
    out.sort(key=lambda r:r['t'])
    f=lambda a:[float(f"{v:.9g}") for v in a]
    js=[dict(phi=round(r['phi'],9),t=round(r['t'],7),deg=r['deg'],rigid=r['rigid'],c=f(r['c']),gh=[f(g) for g in r['gh']]) for r in out]
    json.dump(js,open(f'multi/data-{n}.json','w'),separators=(',',':'))
    print(n,len(js),'worst residual',worst,'non-rigid with wrong #extrema',badc[:10],len(badc))
for n in map(int,sys.argv[1:]): build(n)
