import numpy as np, sympy as sp, itertools
X = sp.symbols('x1:4'); Y = sp.symbols('y1:4'); c, s, t = sp.symbols('c s t')
a, b = X[1]-X[0], X[2]-X[1]
F0 = (Y[1]-Y[0])*b**3*(b+2*a) + (Y[2]-Y[1])*a**3*(a+2*b)      # alternating: one polynomial for all x-orders
P = sp.symbols('p1:4'); Q = sp.symbols('q1:4')                      # original coordinates
sub = {X[i]: P[i]*c - Q[i]*s for i in range(3)}; sub.update({Y[i]: P[i]*s + Q[i]*c for i in range(3)})
G = sp.Poly(sp.expand(F0.subs(sub).subs({c: 1, s: t})), t)          # F(alpha) / cos^5 as a quintic in t = tan(alpha)
coef = [sp.lambdify(P + Q, cf) for cf in G.all_coeffs()]
rng = np.random.default_rng(5); hist = {}; worst = None
for _ in range(100000):
    pts = rng.normal(size=(3, 2)); args = list(pts[:, 0]) + list(pts[:, 1])
    cf = np.array([f(*args) for f in coef], float)
    r = np.roots(cf); n = int(np.sum(np.abs(r.imag) < 1e-9 * (1 + np.abs(r))))
    hist[n] = hist.get(n, 0) + 1
print('random triangles (100000): number of tight angles per half-turn ->', hist)
print('quintic in t has degree', G.degree())
# try: is the quintic a (positive quadratic) x (cubic)?  factor with symbolic generic triangle (0,0),(1,0),(u,v)
u, v = sp.symbols('u v', real=True)
Gs = sp.factor(sp.expand(F0.subs(sub).subs({P[0]: 0, Q[0]: 0, P[1]: 1, Q[1]: 0, P[2]: u, Q[2]: v})))
print('factored for triangle (0,0),(1,0),(u,v):', Gs)
