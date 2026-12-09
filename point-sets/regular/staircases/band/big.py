import numpy as np, cvxpy as cp, json, warnings, sys
warnings.filterwarnings('ignore')
from numpy.polynomial import chebyshev as C, polynomial as Pn
n=3
def nodes(phi):
    th=phi+2*np.pi*np.arange(n)/n
    o=np.argsort(np.cos(th)); return np.cos(th)[o], np.sin(th)[o], np.cos(n*phi)
def setup(phi,D):
    xs,ys,t=nodes(phi); base=np.zeros(n+1); base[n]=1; base[0]-=t
    h=D//2; cols={}
    for a in range(h+1):
        for b in range(h+1):
            ea=np.zeros(a+1);ea[a]=1; eb=np.zeros(b+1); eb[b]=1
            cols[(a,b)]=np.diff(C.chebval(xs,C.chebint(C.chebmul(base,C.chebmul(ea,eb)))))
    return xs,ys,t,base,h,cols
SGN=-1
def solve(phi,D,mode,Cobj=None):
    xs,ys,t,base,h,cols=setup(phi,D)
    Q=cp.Variable((h+1,h+1),symmetric=True)
    expr=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols)
    cons=[expr==SGN*np.diff(ys), cp.trace(Q)<=1e4]
    if mode=='margin':
        s=cp.Variable(); p=cp.Problem(cp.Maximize(s),cons+[Q-s*np.eye(h+1)>>0])
        p.solve(solver='CLARABEL'); return s.value if p.status.startswith('optimal') else -1, Q.value
    if mode=='center':
        p=cp.Problem(cp.Maximize(cp.log_det(Q)),cons); p.solve(solver='CLARABEL')
    else:
        p=cp.Problem(cp.Maximize(cp.trace(Cobj@Q)),cons+[Q>>0]); p.solve(solver='CLARABEL')
    if not p.status.startswith('optimal'): return None
    return Q.value
def to_P(phi,D,Qv):
    xs,ys,t,base,h,cols=setup(phi,D)
    g=np.zeros(1)
    for a in range(h+1):
        for b in range(h+1):
            ea=np.zeros(a+1);ea[a]=1; eb=np.zeros(b+1); eb[b]=1
            g=C.chebadd(g,Qv[a,b]*C.chebmul(ea,eb))
    g=SGN*g
    F=C.chebint(C.chebmul(base,g)); F=C.chebadd(F,[ys[0]-C.chebval(xs[0],F)])
    Pm=C.cheb2poly(F)
    # checks
    res=np.max(abs(C.chebval(xs,F)-ys)); gm=np.min(SGN*C.chebval(np.linspace(-3,3,4001),g))
    return Pm,res,gm
if __name__=='__main__' and sys.argv[1]=='thr':
    D=int(sys.argv[2]); lo,hi=1e-4, np.pi/6-1e-4    # hi near t=0 feasible
    for _ in range(40):
        mid=(lo+hi)/2
        if solve(mid,D,'margin')[0]>0: hi=mid
        else: lo=mid
    print(D, hi, np.cos(3*hi), flush=True)
