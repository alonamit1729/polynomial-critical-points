import sympy as sp
x,m,T,lam=sp.symbols('x m T lam')
c=(1-m**2)/(1+m**2); s=2*m/(1+m**2); t=8*c**4-8*c**2+1   # t = cos 4phi
T4=8*x**4-8*x**2+1
I=[sp.integrate((T4-t)*x**(2*j),(x,0,x)) for j in range(3)]  # coefficients for h = a + b y + cc y^2, y=x^2
M=sp.Matrix([[I[j].subs(x,c) for j in range(3)],[I[j].subs(x,s) for j in range(3)]])
rhs=sp.Matrix([s,-c])
ga,be=sp.symbols('ga be')
sol=sp.solve([M[0,0]*ga+M[0,1]*be+M[0,2]*lam-rhs[0], M[1,0]*ga+M[1,1]*be+M[1,2]*lam-rhs[1]],[ga,be],dict=True)[0]
a_=sp.together(sol[ga]); b_=sp.together(sol[be]); c_=lam
# tangency with b^2 = 4ac along the line (lam free)
D=sp.numer(sp.together(4*a_*c_-b_**2))
P=sp.Poly(sp.expand(D),lam); A2,A1,A0=[P.coeff_monomial(lam**k) for k in (2,1,0)]
cand={'tangent b^2=4ac':sp.expand(A1**2-4*A2*A0)}
num_t=sp.numer(sp.together(t))-T*sp.denom(sp.together(t))
for name,expr in cand.items():
    for f,_ in sp.factor_list(expr)[1]:
        if sp.degree(f,m)<1: continue
        R=sp.resultant(sp.Poly(f,m).as_expr(),num_t,m)
        for g,_ in sp.factor_list(R)[1]:
            if sp.degree(g,T)<1: continue
            for rr in sp.Poly(g,T).nroots(n=25):
                if abs(sp.im(rr))<1e-15 and abs(sp.re(rr)-0.49509)<2e-3: print(name, sp.Poly(g,T).as_expr(), sp.re(rr))
