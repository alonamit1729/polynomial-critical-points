import numpy as np, cvxpy as cp, warnings; warnings.filterwarnings('ignore')
from numpy.polynomial import chebyshev as C
from big3 import setup, Pcheb, e, nodes
def members(phi,D,rigid=False):
    xs,ys,t,base,h,cols,tg=setup(phi,D)
    # homogeneous max-margin point -> scale
    Q2=cp.Variable((h+1,h+1),symmetric=True); s2=cp.Variable(); k2=cp.Variable()
    ex2=sum(Q2[a,b]*cols[(a,b)] for (a,b) in cols)
    cp.Problem(cp.Maximize(s2),[ex2==k2*tg,cp.trace(Q2)==1,k2>=0,Q2-s2*np.eye(h+1)>>0]).solve(solver='CLARABEL')
    Qm=Q2.value/k2.value; sig=np.trace(Qm)/(h+1)
    out={}
    Q=cp.Variable((h+1,h+1),symmetric=True)
    ex=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols)
    cons=[ex==tg/sig]
    out['c']=Qm
    if not rigid:
        try:
            p=cp.Problem(cp.Maximize(cp.log_det(Q)),cons); p.solve(solver='CLARABEL')
            if p.status=='optimal': out['c']=sig*Q.value
        except Exception: pass
        for xstar in (-1.25,1.25):
            lin={(a,b):C.chebval(xstar,C.chebint(C.chebmul(base,C.chebmul(e(a),e(b)))))-C.chebval(xs[0],C.chebint(C.chebmul(base,C.chebmul(e(a),e(b))))) for (a,b) in cols}
            obj=sum(Q[a,b]*lin[(a,b)] for (a,b) in cols)
            for sg in (1,-1):
                try:
                    p=cp.Problem(cp.Maximize(sg*obj),cons+[Q>>0]); p.solve(solver='CLARABEL')
                    if p.status.startswith('optimal'): out[f'{xstar}{sg}']=sig*Q.value
                except Exception: pass
    return {k:Pcheb(phi,D,v) for k,v in out.items()}
