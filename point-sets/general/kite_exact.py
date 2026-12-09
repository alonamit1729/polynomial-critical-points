# Exact verification of a non-monotone realizable staircase for the kite (0,1),(-11/20,1/5),(0,-1),(11/20,1/5).
import sympy as sp, itertools
x=sp.symbols('x')
K=[(0,1),(sp.Rational(-11,20),sp.Rational(1,5)),(0,-1),(sp.Rational(11,20),sp.Rational(1,5))]
def rotate(u):
    c=(1-u**2)/(1+u**2); s=2*u/(1+u**2)
    return [(c*a-s*b, s*a+c*b) for a,b in K]
def feasible(pts, D):
    pts=sorted(pts); xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    dy=[ys[i+1]-ys[i] for i in range(3)]
    # interior parity forced: odd if zigzag at that point
    par=[None]+[1 if dy[i-1]*dy[i]<0 else 0 for i in (1,2)]+[None]
    found=[]
    for m in itertools.product(range(1,5),repeat=4):
        if any(par[j] is not None and m[j]%2!=par[j] for j in (1,2)): continue
        for dg in (0,2):
            deg=1+sum(m)+dg
            if deg>D: continue
            om=sp.prod([(x-xs[j])**m[j] for j in range(4)])
            cs=sp.symbols('c0:%d'%(dg+1)); g=sum(cs[p]*x**p for p in range(dg+1))
            eqs=[sp.integrate(sp.expand(om*g),(x,xs[i],xs[i+1]))-dy[i] for i in range(3)]
            sol=sp.solve(eqs,cs,dict=True)
            for s_ in sol:
                if len(s_)<len(cs): found.append(('underdetermined',m,deg)); continue
                gv=[s_[c] for c in cs]
                if dg==0: ok=gv[0]!=0
                else: ok=gv[1]**2-4*gv[0]*gv[2]<0
                if ok: found.append((m,deg,gv))
    return found
for u,lab in ((sp.Rational(27,50),'a'),(sp.Rational(59,100),'b'),(sp.Rational(61,100),'c')):
    ang=float(2*sp.atan(u)*180/sp.pi)
    pts=rotate(u)
    f=feasible(pts,9)
    best=min((r[1] for r in f if r[0]!='underdetermined'),default=None)
    print(lab,'u=',u,'angle=%.3f'%ang,'least degree among deg g<=2 patterns:',best)
    for r in sorted(f,key=lambda r:r[1]): print('   ',r[0],r[1],[sp.N(v,6) for v in r[2]] if r[0]!='underdetermined' else '')
