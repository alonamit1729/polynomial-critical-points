import sympy as sp
u, v, w, X, Y = sp.symbols('u v w X Y', real=True)
H = sp.sympify("432*u**12 - 2592*u**11 + 1728*u**10*v**2 + 7344*u**10 - 8640*u**9*v**2 - 12960*u**9 + 2592*u**8*v**4 + 30240*u**8*v**2 + 15552*u**8 - 10368*u**7*v**4 - 69120*u**7*v**2 - 12960*u**7 + 1728*u**6*v**6 + 56376*u**6*v**4 + 87264*u**6*v**2 + 7344*u**6 - 5184*u**5*v**6 - 132840*u**5*v**4 - 56160*u**5*v**2 - 2592*u**5 + 432*u**4*v**8 + 59600*u**4*v**6 + 142992*u**4*v**4 + 15552*u**4*v**2 + 432*u**4 - 864*u**3*v**8 - 110560*u**3*v**6 - 76680*u**3*v**4 - 864*u**3*v**2 + 34312*u**2*v**8 + 88296*u**2*v**6 + 17928*u**2*v**4 - 33880*u*v**8 - 33880*u*v**6 + 8192*v**10 + 16891*v**8 + 8192*v**6", locals={'u': u, 'v': v})
Hw = sp.expand(H.subs(u, w + sp.Rational(1, 2)))
print('odd powers of w vanish:', all(m[0] % 2 == 0 for m in sp.Poly(Hw, w, v).monoms()))
HXY = sp.Poly(sp.expand(Hw.subs({w: sp.sqrt(X), v: sp.sqrt(Y)})), X, Y)
print(HXY.as_expr())
neg = [(m, cf) for m, cf in zip(HXY.monoms(), HXY.coeffs()) if cf < 0]
print('negative coefficients in X = w^2, Y = v^2:', neg)
print('value at X=Y=0 (degenerate, u=1/2, v=0):', HXY.eval({X: 0, Y: 0}))
print('H at v = 0 as polynomial in u:', sp.factor(H.subs(v, 0)))
