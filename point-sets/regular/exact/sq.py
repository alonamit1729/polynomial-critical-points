import sympy as sp
x,a,b,t,u=sp.symbols('x a b t u')
# Square, degree 7, P odd: P'(x) = (T4(x)-t)(a + b x^2); vertices (c,s) and (s,-c) on the right, c=cos phi, s=sin phi
T4=8*x**4-8*x**2+1
I0=sp.integrate(T4-t,(x,0,x)); I2=sp.integrate((T4-t)*x**2,(x,0,x))
c,s=sp.symbols('c s',positive=True)
# boundary a=0 : c*I2(c)+s*I2(s)=0 ; boundary b=0 : c*I0(c)+s*I0(s)=0 ; express via p=c^2,q=s^2, pq=(1-t)/8
def symred(expr):
    p,q=sp.symbols('p q')
    e=sp.expand(expr.subs({c:sp.sqrt(p),s:sp.sqrt(q)}))
    # symmetric in p,q -> elementary: e1=1, e2=u
    e1,e2=sp.symbols('e1 e2')
    from sympy.polys.polyfuncs import symmetrize
    sym,rest,defs=symmetrize(e,[p,q],formal=True)
    assert rest==0
    val=sym.subs({d[0]:d[1] for d in defs}) if False else sym
    return sp.expand(sym.subs({s_:v for s_,v in zip([dd[0] for dd in defs],[1,u])}))
fa=symred(c*I2.subs(x,c)+s*I2.subs(x,s)).subs(t,1-8*u)
fb=symred(c*I0.subs(x,c)+s*I0.subs(x,s)).subs(t,1-8*u)
print('a=0 boundary:',sp.factor(fa),' roots t:',[sp.nsimplify(1-8*r) for r in sp.solve(fa,u)])
print('b=0 boundary:',sp.factor(fb),' roots t:',[1-8*r for r in sp.solve(fb,u)])
# full solution a(t), b(t) for check
A,B=sp.symbols('A B')
