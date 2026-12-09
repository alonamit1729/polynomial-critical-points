import sympy as sp
x,m=sp.symbols('x m',real=True)
# ---- square: Delta never vanishes for 0<phi<pi/4 (c>s>0), t in (-1,1)
c,s=sp.symbols('c s',positive=True); t=sp.symbols('t')
T4=8*x**4-8*x**2+1
I0=sp.integrate(T4-t,(x,0,x)); I2=sp.integrate((T4-t)*x**2,(x,0,x))
cc=(1-m**2)/(1+m**2); ss=2*m/(1+m**2); tt=8*cc**4-8*cc**2+1
D=sp.together((I0.subs(x,c)*I2.subs(x,s)-I0.subs(x,s)*I2.subs(x,c)).subs(t,tt).subs({c:cc,s:ss}))
Dn=sp.factor(sp.numer(D)); print('Delta numerator factors:',sp.factor_list(Dn)[1][:6])
# real roots of each factor in m in (0, tan(pi/8)) correspond to phi in (0,pi/4)
mmax=sp.tan(sp.pi/8)
for f,_ in sp.factor_list(Dn)[1]:
    if sp.degree(f,m)<1: continue
    rr=[r for r in sp.Poly(f,m).nroots(n=30) if abs(sp.im(r))<1e-20 and 0<sp.re(r)<float(mmax)]
    print('  factor deg',sp.degree(f,m),'roots in range:',rr)
# ---- triangle identity: g(+-1/2)*3 sin^3(3phi) + (4t^2 -+ 15t + 8) == 0
r3=sp.sqrt(3); t3=4*cc**3-3*cc; S3=3*ss-4*ss**3
xs=[cc, -cc/2-ss*r3/2, -cc/2+ss*r3/2]; ys=[ss, -ss/2+cc*r3/2, -ss/2-cc*r3/2]
al,be,ga=sp.symbols('al be ga')
g=al*x**2+be*x+ga; F=sp.integrate((4*x**3-3*x-t3)*g,x)
eqs=[sp.numer(sp.together(F.subs(x,xs[j])-F.subs(x,xs[0])-(ys[j]-ys[0]))) for j in (1,2)]
sol=sp.solve(eqs,[ga,be],dict=True)[0]
for sign,pt in ((-1,sp.Rational(1,2)),(1,-sp.Rational(1,2))):
    expr=sp.together(g.subs(sol).subs(x,pt)*3*S3**3+(4*t3**2+sign*15*t3+8))
    print('triangle identity at x=',pt,':', sp.simplify(sp.numer(expr))==0)
