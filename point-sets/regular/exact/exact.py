import sympy as sp, mpmath as mp
x,m,T=sp.symbols('x m T')
r3=sp.sqrt(3)
c=(1-m**2)/(1+m**2); s=2*m/(1+m**2)
def tri_threshold():
    t=4*c**3-3*c
    xs=[c, c*sp.Rational(-1,2)-s*r3/2, c*sp.Rational(-1,2)+s*r3/2]
    ys=[s, s*sp.Rational(-1,2)+c*r3/2, s*sp.Rational(-1,2)-c*r3/2]
    base=4*x**3-3*x-t
    I=[sp.integrate(base*x**j,x) for j in range(3)]   # gamma, beta, alpha
    M=sp.Matrix([[sp.simplify(I[j].subs(x,xs[i])-I[j].subs(x,xs[0])) for j in range(3)] for i in (1,2)])
    rhs=sp.Matrix([ys[1]-ys[0],ys[2]-ys[0]])
    # particular solution with alpha = lam free: solve for gamma,beta in terms of alpha
    al=sp.symbols('al')
    sol=sp.solve([M[0,0]*sp.Symbol('ga')+M[0,1]*sp.Symbol('be')+M[0,2]*al-rhs[0], M[1,0]*sp.Symbol('ga')+M[1,1]*sp.Symbol('be')+M[1,2]*al-rhs[1]],[sp.Symbol('ga'),sp.Symbol('be')],dict=True)[0]
    ga=sol[sp.Symbol('ga')]; be=sol[sp.Symbol('be')]
    Dq=sp.together(4*al*ga-be**2)
    num=sp.numer(Dq)
    P=sp.Poly(sp.expand(num),al)
    A2,A1,A0=[P.coeff_monomial(al**k) for k in (2,1,0)]
    cond=sp.factor(sp.expand(A1**2-4*A2*A0))
    return cond,t
cond,t=tri_threshold()
print('factors in m:',[ (sp.degree(f,m), e) for f,e in sp.factor_list(cond)[1]])
mp.mp.dps=40
t_star=0.64389
for f,e in sp.factor_list(cond)[1]:
    if sp.degree(f,m)<1: continue
    # resultant to get polynomial in T
    num_t=sp.numer(sp.together(t))-T*sp.denom(sp.together(t))
    R=sp.factor(sp.resultant(sp.Poly(f,m).as_expr(),num_t,m))
    for g,_ in sp.factor_list(R)[1]:
        if sp.degree(g,T)<1: continue
        roots=[complex(rr) for rr in sp.Poly(g,T).nroots(n=30)]
        near=[rr for rr in roots if abs(rr.imag)<1e-12 and abs(rr.real-t_star)<1e-3]
        if near: print('minimal polynomial candidate:',sp.Poly(g,T).as_expr(),' root',near)
