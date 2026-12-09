import numpy as np, sympy as sp
exec(open('counts2.py').read().split("rng = np.random")[0])
rng = np.random.default_rng(5)
bad = [16552, 68973, 78342]; out = []
for i in range(100000):
    pts = rng.normal(size=(3, 2))
    if i in bad:
        vals = {**{P[k]: sp.Rational(pts[k, 0]) for k in range(3)}, **{Q[k]: sp.Rational(pts[k, 1]) for k in range(3)}}
        poly = sp.Poly(G.as_expr().subs(vals), t)
        n = poly.count_roots()            # exact count of real roots (Sturm)
        lead_zero = poly.degree() < 5
        print(f'#{i}: exact real roots of the quintic: {n}' + (' (+ alpha = 90 deg)' if lead_zero else ''))
