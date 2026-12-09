import numpy as np, cvxpy as cp, warnings; warnings.filterwarnings('ignore')
import big
def margin(phi,D):
    xs,ys,t,base,h,cols=big.setup(phi,D)
    Q=cp.Variable((h+1,h+1),symmetric=True); s=cp.Variable(); k=cp.Variable()
    expr=sum(Q[a,b]*cols[(a,b)] for (a,b) in cols)
    p=cp.Problem(cp.Maximize(s),[expr==k*big.SGN*np.diff(ys),cp.trace(Q)==1,k>=0,Q-s*np.eye(h+1)>>0])
    p.solve(solver='CLARABEL')
    return s.value,k.value
if __name__=='__main__':
    for t in [0.95,0.966,0.97,0.975,0.98,0.985]:
        phi=np.arccos(t)/3
        print(t,[ (D,)+tuple(np.round(margin(phi,D),6)) for D in (8,10,12)])
