import numpy as np, cvxpy as cp, json, sys, warnings; warnings.filterwarnings('ignore')
from numpy.polynomial import chebyshev as C
n=3; SGN=-1
def nodes(phi):
    th=phi+2*np.pi*np.arange(n)/n
    o=np.argsort(np.cos(th)); return np.cos(th)[o], np.sin(th)[o], np.cos(n*phi)
def e(a): v=np.zeros(a+1); v[a]=1; return v
def setup(phi,D):
    xs,ys,t=nodes(phi); base=np.zeros(n+1); base[n]=1; base[0]-=t
    h=D//2; tgt=SGN*np.diff(ys); sc=1/np.abs(tgt)
    cols={(a,b):sc*np.diff(C.chebval(xs,C.chebint(C.chebmul(base,C.chebmul(e(a),e(b))))))
          for a in range(h+1) for b in range(h+1)}
    return xs,ys,t,base,h,cols,tgt*sc
def margin(phi,D):
    xs,ys,t,base,h,cols,tg=setup(phi,D)
    Q=cp.Variable((h+1,h+1),symmetric=True); s=cp.Variable(); k=cp.Variable()
    ex=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols)
    p=cp.Problem(cp.Maximize(s),[ex==k*tg,cp.trace(Q)==1,k>=0,Q-s*np.eye(h+1)>>0])
    p.solve(solver='CLARABEL'); return (s.value if s.value is not None else -1)
def g_of(Qv,h):
    g=np.zeros(1)
    for a in range(h+1):
        for b in range(h+1): g=C.chebadd(g,Qv[a,b]*C.chebmul(e(a),e(b)))
    return SGN*g
def Pcheb(phi,D,Qv):
    xs,ys,t,base,h,cols,tg=setup(phi,D)
    g=g_of(Qv,h); F=C.chebint(C.chebmul(base,g)); F=C.chebadd(F,[ys[0]-C.chebval(xs[0],F)])
    res=np.max(abs(C.chebval(xs,F)-ys)); gv=SGN*C.chebval(np.linspace(-3,3,6001),g)
    return F,res,gv.min()/max(gv.max(),1e-300)
def members(phi,D,rigid=False):
    xs,ys,t,base,h,cols,tg=setup(phi,D)
    Q=cp.Variable((h+1,h+1),symmetric=True)
    ex=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols)
    out={}
    if D==0:
        Qv=np.array([[tg[0]/cols[(0,0)][0]]]); out['c']=Qv
    else:
        ok=False
        if not rigid:
            for sol in ('CLARABEL','SCS'):
                try:
                    p=cp.Problem(cp.Maximize(cp.log_det(Q)),[ex==tg]); p.solve(solver=sol)
                    if p.status=='optimal' and Q.value is not None: ok=True; break
                except Exception: pass
        if not ok:   # homogeneous max-margin point, rescaled (used at the rigid crossover)
            Q2=cp.Variable((h+1,h+1),symmetric=True); s2=cp.Variable(); k2=cp.Variable()
            ex2=sum(Q2[a,b]*cols[(a,b)] for (a,b) in cols)
            p=cp.Problem(cp.Maximize(s2),[ex2==k2*tg,cp.trace(Q2)==1,k2>=0,Q2-s2*np.eye(h+1)>>0]); p.solve(solver='CLARABEL')
            out['c']=Q2.value/k2.value
        else: out['c']=Q.value
        if rigid: return {k:Pcheb(phi,D,v) for k,v in out.items()}
        # ghosts: extremize P(x*) for x* in (-1.25, 1.25); P(x*) linear in Q
        for xstar in (-1.25,1.25):
            lin={(a,b):C.chebval(xstar,C.chebint(C.chebmul(base,C.chebmul(e(a),e(b)))))-C.chebval(xs[0],C.chebint(C.chebmul(base,C.chebmul(e(a),e(b))))) for (a,b) in cols}
            obj=sum(Q[a,b]*lin[(a,b)] for (a,b) in cols)
            for sg in (1,-1):
                try:
                    p=cp.Problem(cp.Maximize(sg*obj),[ex==tg,Q>>0]); p.solve(solver='CLARABEL')
                    if p.status.startswith('optimal'): out[f'{xstar}{sg}']=Q.value
                except Exception: pass
    res={}
    for k,Qv in out.items():
        F,r,gm=Pcheb(phi,D,Qv); res[k]=(F,r,gm)
    return res
if __name__=='__main__':
    if sys.argv[1]=='thr':
        D=int(sys.argv[2]); lo,hi=1e-4,np.pi/6-1e-4
        for _ in range(42):
            mid=(lo+hi)/2
            if margin(mid,D)>1e-9: hi=mid
            else: lo=mid
        print(json.dumps([D,hi,float(np.cos(3*hi))]),flush=True)
