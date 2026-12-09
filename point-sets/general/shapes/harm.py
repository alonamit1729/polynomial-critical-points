import sympy as sp
exec(open('counts2.py').read().split("rng = np.random")[0])
al = sp.symbols('alpha', real=True)
u, v = sp.symbols('u v', real=True)
Fa = F0.subs(sub).subs({P[0]: 0, Q[0]: 0, P[1]: 1, Q[1]: 0, P[2]: u, Q[2]: v}).subs({c: sp.cos(al), s: sp.sin(al)})
Fa = sp.expand(sp.expand_trig(Fa))
for n in (1, 3, 5):
    A = sp.simplify(sp.integrate(Fa * sp.cos(n*al), (al, 0, 2*sp.pi)) / sp.pi)
    B = sp.simplify(sp.integrate(Fa * sp.sin(n*al), (al, 0, 2*sp.pi)) / sp.pi)
    print(f'harmonic {n}: cos coef = {sp.factor(A)},  sin coef = {sp.factor(B)}')
