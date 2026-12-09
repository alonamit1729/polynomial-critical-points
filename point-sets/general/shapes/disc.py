import sympy as sp
exec(open('counts2.py').read().split("rng = np.random")[0])
u, v = sp.symbols('u v', real=True)
Gp = sp.Poly(sp.expand(G.as_expr().subs({P[0]: 0, Q[0]: 0, P[1]: 1, Q[1]: 0, P[2]: u, Q[2]: v})), t)
print('degree in t:', Gp.degree(), ' leading coefficient:', sp.factor(Gp.LC()))
D = sp.discriminant(Gp.as_expr(), t)
Df = sp.factor(D); print('discriminant factored:'); print(Df)
