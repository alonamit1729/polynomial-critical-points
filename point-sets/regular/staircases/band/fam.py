import numpy as np, json
from numpy.polynomial import polynomial as Pn
n=3
def family(phi):
    th=phi+2*np.pi*np.arange(n)/n
    o=np.argsort(np.cos(th)); xs=np.cos(th)[o]; ys=np.sin(th)[o]
    t=np.cos(n*phi)
    base=np.array([0,-3,0,4.0]); base[0]-=t     # T3 - t
    cols=[]
    for m in range(3):
        F=Pn.polyint(Pn.polymul(base,[0]*m+[1]))
        cols.append(np.diff(Pn.polyval(xs,F)))
    M=np.array(cols).T; target=np.diff(ys)
    out=[]
    for sgn in (1,-1):
        v0=np.linalg.lstsq(M,sgn*target,rcond=None)[0]
        w=np.linalg.svd(M)[2][-1]
        # disc(s) = 4*al*ga - be^2 with (ga,be,al) = v0+s w ; quadratic in s
        def disc(s):
            ga,be,al=v0+s*w; return 4*al*ga-be*be
        # fit quadratic exactly
        S=np.array([-1.,0,1]); A=np.vander(S,3); q=np.linalg.solve(A,[disc(s) for s in S])
        if q[0]>=0: continue
        s_star=-q[1]/(2*q[0]); dmax=disc(s_star)
        ga,be,al=v0+s_star*w
        if dmax>0 and al>0:
            roots=np.roots(q); out.append(dict(sgn=sgn,g=[ga,be,al],seg=sorted(roots.real),v0=v0,w=w,xs=xs,ys=ys,t=t))
    return out
for phi in np.linspace(0.29,0.76,9):
    r=family(phi); print(round(np.cos(3*phi),4), [(x['sgn'], np.round(x['g'],4)) for x in r])

def members(phi):
    r=family(phi)
    if not r: return None
    f=r[0]; xs,ys,t=f['xs'],f['ys'],f['t']
    base=np.array([0,-3,0,4.0]); base[0]-=t
    def Pcoef(gvec):
        ga,be,al=gvec
        F=Pn.polyint(Pn.polymul(base,[f['sgn']*ga,f['sgn']*be,f['sgn']*al]))
        F=np.r_[F,np.zeros(7-len(F))]
        F[0]+=ys[0]-Pn.polyval(xs[0],F)
        return F
    s1,s2=f['seg']
    gs=[f['v0']+s*f['w'] for s in (s1,s2)]
    return dict(t=t,xs=xs,ys=ys,P=Pcoef(f['g']),A=Pcoef(gs[0]),B=Pcoef(gs[1]),g=f['g'])
# threshold
def ok(phi): return members(phi) is not None
lo,hi=0.2,0.33   # infeasible at lo? check
assert not ok(lo) and ok(hi)
for _ in range(60):
    m=(lo+hi)/2
    if ok(m): hi=m
    else: lo=m
phi1=hi; phi2=np.pi/3-phi1
print('threshold t =',np.cos(3*phi1),'phi range deg',np.degrees(phi1),np.degrees(phi2))
N=600; eps=1e-6
rows=[]
for i in range(N+1):
    phi=phi1+eps+(phi2-phi1-2*eps)*i/N
    m=members(phi)
    # verify extrema
    rows.append(dict(phi=phi,t=m['t'],P=m['P'].tolist(),A=m['A'].tolist(),B=m['B'].tolist(),g=list(m['g'])))
    if i%150==0:
        P=m['P']; d=Pn.polyder(P); rr=np.roots(d[::-1]); real=np.sort(rr[abs(rr.imag)<1e-6].real)
        pts=np.c_[real,Pn.polyval(real,P)]
        print(round(m['t'],4),'crit pts',len(real),'radii',np.round(np.hypot(*pts.T),6),'coef',np.round(P,3))
json.dump(dict(rows=rows,t_star=float(np.cos(3*phi1))),open('fam.json','w'))
