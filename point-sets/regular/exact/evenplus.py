# Even k, t>0: first step (degree 2k+1) from the closed form, and whether degree 2k+3 is blocked.
import numpy as np, sympy as sp
from numpy.polynomial import polynomial as Pl
Y, X = sp.symbols('y x')
def pieces(k, t):
    Wx = sp.chebyshevt(k, X) - t; W = sp.Poly(sp.expand(Wx.subs(X, sp.sqrt(Y))), Y)
    U = sp.Poly(sp.expand(sp.chebyshevu(k - 2, X).subs(X, sp.sqrt(Y))), Y)
    c = lambda p: np.array([float(v) for v in p.all_coeffs()[::-1]])
    W = c(W); G0 = (2*k - 1) * t * c(U); G0[0] -= (k + 1) * (k - 1 + t*t) / k
    K1 = Pl.polyadd(W, 4 * Pl.polymul([0, 1], Pl.polyder(W))); return W, G0, K1
def maxG(c):
    cr = Pl.polyroots(Pl.polyder(c)); ys = [0.0] + [r.real for r in cr if abs(r.imag) < 1e-9 and r.real > 0]
    v = [Pl.polyval(y, c) for y in ys]; i = int(np.argmax(v)); return v[i], ys[i]
def best(k, t):
    W, G0, K1 = pieces(k, t); f = lambda b: maxG(Pl.polyadd(G0, b * K1))[0]; lo, hi = -20.0, -1e-10
    for _ in range(200):
        a, b = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if f(a) < f(b): hi = b
        else: lo = a
    b = (lo + hi) / 2; v, ys = maxG(Pl.polyadd(G0, b * K1)); return v, ys, Pl.polyval(ys, K1), Pl.polyval(ys, W)
for k in (4, 6, 8, 10, 12):
    lo, hi = 1e-4, 0.9
    for _ in range(50):
        m = (lo + hi) / 2
        if best(k, m)[0] <= 1e-12: lo = m
        else: hi = m
    v, ys, k1, w = best(k, lo)
    print(f'k={k:2d}: degree {2*k+1} works for 0 < t <= {lo:.8f};  touching point x* = {ys**.5:.5f}, K1(x*) = {k1:.1e}, T_k(x*) - t = {w:.4f}', '-> degree %d blocked' % (2*k+3) if abs(k1) < 1e-4 and w < 0 else '-> not the single-point type' if abs(k1) > 1e-4 else '-> next degree may help')
