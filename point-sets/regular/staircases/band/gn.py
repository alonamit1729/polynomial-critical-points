import numpy as np, cvxpy as cp, warnings, json, sys; warnings.filterwarnings('ignore')
from numpy.polynomial import chebyshev as C
def e(a): v=np.zeros(a+1); v[a]=1; return v
def nodes(phi,n):
    th=phi+2*np.pi*np.arange(n)/n
    o=np.argsort(np.cos(th)); return np.cos(th)[o], np.sin(th)[o], np.cos(n*phi)
def setup(phi,n,D):
    xs,ys,t=nodes(phi,n); base=np.zeros(n+1); base[n]=1; base[0]-=t
    dy=np.diff(ys); sgn=np.sign(dy[0])*(-1)**(n-1)   # sign of g needed
    h=D//2; tg=sgn*dy; sc=1/np.abs(tg)
    if np.any(np.sign(tg)*(-1)**(n-1-np.arange(n-1))<=0): return None   # no zigzag (should not happen)
    cols={(a,b):sc*np.diff(C.chebval(xs,C.chebint(C.chebmul(base,C.chebmul(e(a),e(b))))))
          for a in range(h+1) for b in range(h+1)}
    return xs,ys,t,base,h,cols,tg*sc,sgn
def margin(phi,n,D):
    S=setup(phi,n,D)
    if S is None: return -1
    xs,ys,t,base,h,cols,tg,sgn=S
    Q=cp.Variable((h+1,h+1),symmetric=True); s=cp.Variable(); k=cp.Variable()
    ex=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols)
    try:
        p=cp.Problem(cp.Maximize(s),[ex==k*tg,cp.trace(Q)==1,k>=0,Q-s*np.eye(h+1)>>0]); p.solve(solver='CLARABEL')
        return s.value if s.value is not None else -1
    except Exception: return -1
def Pcheb(phi,n,D,Qv,sgn):
    xs,ys,t=nodes(phi,n); base=np.zeros(n+1); base[n]=1; base[0]-=t; h=D//2
    g=np.zeros(1)
    for a in range(h+1):
        for b in range(h+1): g=C.chebadd(g,Qv[a,b]*C.chebmul(e(a),e(b)))
    g=sgn*g; F=C.chebint(C.chebmul(base,g)); return C.chebadd(F,[ys[0]-C.chebval(xs[0],F)])
def members(phi,n,D,rigid=False):
    xs,ys,t,base,h,cols,tg,sgn=setup(phi,n,D)
    Q2=cp.Variable((h+1,h+1),symmetric=True); s2=cp.Variable(); k2=cp.Variable()
    ex2=sum(Q2[a,b]*cols[(a,b)] for (a,b) in cols)
    cp.Problem(cp.Maximize(s2),[ex2==k2*tg,cp.trace(Q2)==1,k2>=0,Q2-s2*np.eye(h+1)>>0]).solve(solver='CLARABEL')
    Qm=Q2.value/k2.value; sig=np.trace(Qm)/(h+1); out={'c':Qm}
    if not rigid and D>0:
        Q=cp.Variable((h+1,h+1),symmetric=True); ex=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols); cons=[ex==tg/sig]
        try:
            p=cp.Problem(cp.Maximize(cp.log_det(Q)),cons); p.solve(solver='CLARABEL')
            if p.status=='optimal': out['c']=sig*Q.value
        except Exception: pass
        for xstar in (-1.25,1.25):
            lin={(a,b):C.chebval(xstar,C.chebint(C.chebmul(base,C.chebmul(e(a),e(b))))) for (a,b) in cols}
            obj=sum(Q[a,b]*lin[(a,b)] for (a,b) in cols)
            for sg in (1,-1):
                try:
                    p=cp.Problem(cp.Maximize(sg*obj),cons+[Q>>0]); p.solve(solver='CLARABEL')
                    if p.status.startswith('optimal'): out[f'{xstar}{sg}']=sig*Q.value
                except Exception: pass
    return {k:Pcheb(phi,n,D,v,sgn) for k,v in out.items()}
if __name__=='__main__' and sys.argv[1]=='thr':
    n=int(sys.argv[2]); side=sys.argv[3]; D=int(sys.argv[4])
    c=np.pi/(2*n); eps=1e-4
    # 'feasible end' near t=0 at phi=c -/+ eps ; 'infeasible end' toward the tie
    near, far = (c-eps, 1e-5) if side=='+' else (c+eps, np.pi/n-1e-5)
    if margin(near,n,D)<=1e-9: print(json.dumps([n,side,D,None,None])); sys.exit()
    a,b=near,far
    for _ in range(40):
        m=(a+b)/2
        if margin(m,n,D)>1e-9: a=m
        else: b=m
    print(json.dumps([n,side,D,a,float(np.cos(n*a))]),flush=True)
