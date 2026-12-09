import os; HERE = os.path.dirname(os.path.abspath(__file__))
import json, numpy as np, cvxpy as cp, warnings; warnings.filterwarnings('ignore')
from numpy.polynomial import chebyshev as C
import gn
k=5
d=json.load(open(os.path.join(HERE, '../../../data/regular-polygons/data-5.json')))
rows=[r for r in d if r['deg']==14 and not r['rigid']]
r=rows[len(rows)//4]          # one sample in the degree-14 step
phi=-r['phi']; D=r['deg']-k-1  # data were flipped (phi -> -phi, P -> -P); undo for gn
xs,ys,t,base,h,cols,tg,sgn=gn.setup(phi,k,D)
print('t =',t,'nodes x =',np.round(xs,3))
def P_lin(Q,x0):
    return sum(Q[a,b]*(C.chebval(x0,C.chebint(C.chebmul(base,C.chebmul(gn.e(a),gn.e(b)))))-C.chebval(xs[0],C.chebint(C.chebmul(base,C.chebmul(gn.e(a),gn.e(b)))))) for a in range(h+1) for b in range(h+1))
# scale from max-margin point
Q2=cp.Variable((h+1,h+1),symmetric=True); s2=cp.Variable(); k2=cp.Variable()
ex2=sum(Q2[a,b]*cols[(a,b)] for (a,b) in cols)
cp.Problem(cp.Maximize(s2),[ex2==k2*tg,cp.trace(Q2)==1,k2>=0,Q2-s2*np.eye(h+1)>>0]).solve(solver='CLARABEL')
sig=np.trace(Q2.value/k2.value)/(h+1)
Q=cp.Variable((h+1,h+1),symmetric=True); ex=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols)
cons=[ex==tg/sig, Q>>0]
ghosts=[np.array(F) for F in r['gh']]
out=[]
for x0 in np.linspace(xs[0],xs[-1],41):
    obj=P_lin(Q,x0)*sig*sgn
    vals=[]
    for s in (1,-1):
        p=cp.Problem(cp.Maximize(s*obj),cons); p.solve(solver='CLARABEL'); vals.append(s*p.value)
    hi,lo=vals[0],vals[1]; base_y=ys[0]
    true=(lo+base_y,hi+base_y)
    gv=[-C.chebval(x0,F) for F in ghosts]   # undo flip
    out.append((x0,true[1]-true[0],max(gv)-min(gv)))
for x0,tw,gw in out: print(f"x={x0:+.3f}  true width={tw:.4f}  4-member band width={gw:.4f}")
