import numpy as np, scipy.linalg as sla, general as G
from asym import jac, gram, top, cross
from scipy.special import jn_zeros
# ---------- three points: one ratio ----------
def ratios(x, n, basis=(1, 1)):
    w = lambda u: np.abs((u - x[0]) * (u - x[1]) * (u - x[2])); B = jac(n, x[0], x[2], *basis); N = n + 10
    ev = sla.eigh(gram(B, x[0], x[1], w, N), gram(B, x[1], x[2], w, N), eigvals_only=True); return ev[0], ev[-1]
pass
# ---------- end collision with a general ratio r : model constant c*(r) ----------
def cstar(r, ns=(40, 80, 160)):
    cs = []
    for n in ns:
        f = lambda dl: top(gram(jac(n, 0.0, 1.0, 0, 2), 0, dl, lambda u: u*(dl-u), n+8), gram(jac(n, 0.0, 1.0, 0, 2), dl, 1, lambda u: u*(u-dl), n+8)) - r
        cs.append(4*n*n*cross(f, 200.0/(4*n*n), 0.5/(4*n*n)))
    return cs[-1] + (cs[-1] - cs[-2])           # Richardson (error ~ 1/n)
print('\n(c) end collision, model constant c*(r):  j_{1,1}^2 =', round(jn_zeros(1, 1)[0]**2, 4))
for r in (0.5, 1.0, 2.0, 4.0): print(f'    r = {r}:  c* = {cstar(r):.4f}')
# a concrete non-polygon example: abscissas 0, delta, 1 ; heights 0.9, -0.3, 0.3  => r = 1.2/0.6 = 2 ; and heights 1, 0, 1 => r = 1
for hts in ((0.9, -0.3, 0.3), (1.0, 0.0, 1.0), (0.2, -0.2, 1.0)):
    r = abs(hts[0] - hts[1]) / abs(hts[2] - hts[1]); vals = []
    for n in (40, 80, 160):
        f = lambda dl: ratios(np.array([0.0, dl, 1.0]), n, (1, 2))[1] - r
        vals.append(4*n*n*cross(f, 300.0/(4*n*n), 0.3/(4*n*n)))
    print(f'    three points (0,{hts[0]}), (delta,{hts[1]}), (1,{hts[2]}): r = {r:.3f}, 4 n^2 delta_n -> {vals[-1] + (vals[-1]-vals[-2]):.4f}   model c*(r) = {cstar(r):.4f}')
