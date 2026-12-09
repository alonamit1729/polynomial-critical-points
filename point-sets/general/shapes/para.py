import sympy as sp, numpy as np
c, s, t = sp.symbols('c s t'); a1, a2, b1, b2 = sp.symbols('a1 a2 b1 b2')
xA, yA = a1*c - a2*s, a1*s + a2*c; xB, yB = b1*c - b2*s, b1*s + b2*c
Om = lambda x: x**5/5 - (xA**2 + xB**2)*x**3/3 + xA**2*xB**2*x        # odd antiderivative of (x^2 - xA^2)(x^2 - xB^2)
F = sp.expand(yA*Om(xB) - yB*Om(xA))
Gt = sp.Poly(sp.expand(F.subs({c: 1, s: t})), t); print('degree of the form:', sp.Poly(F, c, s).total_degree(), ' degree in t:', Gt.degree())
cf = [sp.lambdify((a1, a2, b1, b2), q) for q in Gt.all_coeffs()]
rng = np.random.default_rng(3); hist = {}; odd = []
for i in range(3000):
    A, B = rng.normal(size=2), rng.normal(size=2)
    vals = {a1: sp.Rational(A[0]), a2: sp.Rational(A[1]), b1: sp.Rational(B[0]), b2: sp.Rational(B[1])}
    pol = sp.Poly(Gt.as_expr().subs(vals), t); n = pol.count_roots() + (1 if pol.degree() < Gt.degree() else 0)
    hist[n] = hist.get(n, 0) + 1
    if n != 4 and len(odd) < 5: odd.append((A, B, n))
print('random parallelograms (3000): tight angles per half-turn ->', hist)
for A, B, n in odd:
    ang = np.degrees(np.arccos(abs(A @ B) / np.linalg.norm(A) / np.linalg.norm(B)))
    print(f'   n={n}: half-diagonal ratio {min(np.linalg.norm(A),np.linalg.norm(B))/max(np.linalg.norm(A),np.linalg.norm(B)):.3f}, angle between diagonals {ang:.1f} deg')
