import os; HERE = os.path.dirname(os.path.abspath(__file__))
import json, numpy as np, cvxpy as cp, warnings; warnings.filterwarnings('ignore')
from numpy.polynomial import chebyshev as C
import gn
k=5
d=json.load(open(os.path.join(HERE, '../../../data/regular-polygons/data-5.json')))
rows=[r for r in d if r['deg']==14 and not r['rigid'] and r['t']<0]
rows.sort(key=lambda r:-r['t'])   # from start of step (|t| small) to its end
for frac in (0.05,0.35,0.65,0.95):
    r=rows[int(frac*(len(rows)-1))]; phi=-r['phi']; D=r['deg']-k-1
    xs,ys,t,base,h,cols,tg,sgn=gn.setup(phi,k,D)
    Q2=cp.Variable((h+1,h+1),symmetric=True); s2=cp.Variable(); k2=cp.Variable()
    ex2=sum(Q2[a,b]*cols[(a,b)] for (a,b) in cols)
    cp.Problem(cp.Maximize(s2),[ex2==k2*tg,cp.trace(Q2)==1,k2>=0,Q2-s2*np.eye(h+1)>>0]).solve(solver='CLARABEL')
    sig=np.trace(Q2.value/k2.value)/(h+1)
    Q=cp.Variable((h+1,h+1),symmetric=True); ex=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols); cons=[ex==tg/sig,Q>>0]
    L={(a,b):C.chebint(C.chebmul(base,C.chebmul(gn.e(a),gn.e(b)))) for (a,b) in cols}
    widths=[]
    for j in range(k-1):
        best=0
        for x0 in np.linspace(xs[j],xs[j+1],11)[1:-1]:
            obj=sum(Q[a,b]*(C.chebval(x0,L[(a,b)])) for (a,b) in cols)
            v=[]
            for s in (1,-1):
                p=cp.Problem(cp.Maximize(s*obj),cons); p.solve(solver='CLARABEL'); v.append(s*p.value)
            best=max(best,(v[0]-v[1])*sig)
        widths.append(best)
    dy=np.abs(np.diff(ys)); dx=np.diff(xs)
    print(f"t={t:+.4f}  max width per interval: "+"  ".join(f"[{xs[j]:+.2f},{xs[j+1]:+.2f}] {widths[j]:.3f} (slope {dy[j]/dx[j]:.2f})" for j in range(k-1)),flush=True)
