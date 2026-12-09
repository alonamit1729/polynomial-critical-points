import sympy as sp
x,m,T=sp.symbols('x m T')
r3=sp.sqrt(3); c=(1-m**2)/(1+m**2); s=2*m/(1+m**2); t=sp.together(4*c**3-3*c)
xs=[c, -c/2-s*r3/2, -c/2+s*r3/2]; ys=[s, -s/2+c*r3/2, -s/2-c*r3/2]
al,be,ga=sp.symbols('al be ga')
g=al*x**2+be*x+ga
F=sp.integrate((4*x**3-3*x-t)*g,x)
eqs=[sp.together(F.subs(x,xs[j])-F.subs(x,xs[0])-(ys[j]-ys[0])) for j in (1,2)]
sol=sp.solve([sp.numer(e) for e in eqs],[ga,be],dict=True)[0]
num_t=sp.numer(t)-T*sp.denom(t)
for name,pt in []:# (('g(1/2)',sp.Rational(1,2)),('g(-1/2)',-sp.Rational(1,2))):
    pass
    #v=sp.factor(sp.together(g.subs(sol).subs(x,pt)))
    print(name,'depends on alpha?', v.has(al))
    nu,de=sp.fraction(v)
    for f,_ in sp.factor_list(nu)[1]:
        if sp.degree(f,m)<1: continue
        R=sp.factor(sp.resultant(f,num_t,m))
        print('  numerator factor deg',sp.degree(f,m),'-> in t:',R)
    print('  numeric at phi=20deg (t=0.5):',sp.N(v.subs(m,sp.tan(sp.pi/18))), ' phi=12deg:',sp.N(v.subs(m,sp.tan(sp.pi/30))))

import numpy as np
vp=sp.lambdify(m,sp.together(g.subs(sol).subs(x,sp.Rational(1,2))),'mpmath')
vm=sp.lambdify(m,sp.together(g.subs(sol).subs(x,-sp.Rational(1,2))),'mpmath')
import mpmath as mp
for phd in (5,10,15,20,25,28):
    ph=mp.pi*phd/180; mm=mp.tan(ph/2); tt=mp.cos(3*ph); S=mp.sin(3*ph)
    a=vp(mm)/(4*tt**2-15*tt+8); b=vm(mm)/(4*tt**2+15*tt+8)
    print(phd, mp.nstr(a,12), mp.nstr(b,12), ' a*S=',mp.nstr(a*S,12),' a*S*(1-t^2)=',mp.nstr(a*S*(1-tt**2),12), ' a*S^3', mp.nstr(a*S**3,12))
