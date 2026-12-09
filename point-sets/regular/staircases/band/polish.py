import json, numpy as np
from numpy.polynomial import chebyshev as C
import big3
GRID=np.linspace(-3,3,12001)
def polish_all(D):
    rows=json.load(open(f'band_{D}.json')); stats=[]
    for r in rows:
        xs,ys,t=big3.nodes(r['phi'])
        base=np.zeros(4); base[3]=1; base[0]-=t
        degg=r['deg']-4
        def g_of(F):
            q,rem=C.chebdiv(C.chebder(F),base); return np.r_[q,np.zeros(max(0,degg+1-len(q)))][:degg+1]
        def P_of(g):
            F=C.chebint(C.chebmul(base,g)); return C.chebadd(F,[ys[0]-C.chebval(xs[0],F)])
        # linear map g -> differences
        A=np.array([np.diff(C.chebval(xs,C.chebint(C.chebmul(base,np.eye(degg+1)[k])))) for k in range(degg+1)]).T
        def fix(g):
            r_=np.diff(ys)-A@g; return g+np.linalg.lstsq(A,r_,rcond=None)[0]
        gc=fix(g_of(np.array(r['c'])))
        sgn=np.sign(np.median(C.chebval(GRID,gc)))
        mc=(sgn*C.chebval(GRID,gc)).min()
        newgh=[]
        for F in r['gh']:
            g=fix(g_of(np.array(F)))
            if (sgn*C.chebval(GRID,g)).min()<0:
                lo,hi=0.0,1.0
                if mc<=0: continue
                for _ in range(50):
                    m=(lo+hi)/2; gm=(1-m)*g+m*gc
                    if (sgn*C.chebval(GRID,gm)).min()>=0: hi=m
                    else: lo=m
                g=(1-hi)*g+hi*gc
            for m in (0.03,0.08,0.2,0.4):
                gm=(1-m)*g+m*gc
                if (sgn*C.chebval(GRID,gm)).min()>1e-6*(sgn*C.chebval(GRID,gm)).max(): break
            newgh.append(P_of(gm))
        Pc=P_of(gc)
        res=max([np.max(abs(C.chebval(xs,Pc)-ys))]+[np.max(abs(C.chebval(xs,F)-ys)) for F in newgh])
        stats.append((res,mc))
        r['c']=Pc.tolist(); r['gh']=[F.tolist() for F in newgh]
        # odd-multiplicity real roots of P' should be exactly the nodes: check g has no sign change
        gv=sgn*C.chebval(GRID,gc); r['gmin_rel']=float(gv.min()/gv.max())
    return rows,stats
allrows=[]
for D in (2,4,6,8,10,12):
    rows,st=polish_all(D)
    print(D,'max node residual',max(s[0] for s in st),'min g (center)',min(s[1] for s in st),'#neg center',sum(s[1]<0 for s in st))
    allrows+=rows
f=lambda a:[float(f"{v:.9g}") for v in a]
out=[dict(phi=round(r['phi'],9),t=round(r['t'],7),deg=r['deg'],rigid=bool(r.get('rigid',False)),c=f(r['c']),gh=[f(g) for g in r['gh']]) for r in allrows]
json.dump(out,open('stair/data.json','w'),separators=(',',':'))
print(len(out))
