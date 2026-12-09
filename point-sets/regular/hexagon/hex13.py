# Hexagon, t>0.  Odd realizations: P = H_t + (T_6 - t)^2 * x * eta(y),  y = x^2,  g = G(y) must be <= 0 on y >= 0.
#   sigma^3 G = 11 t U_4 - c_t + K(eta),  K(eta) = (W + 4 y W') eta + 2 y W eta',  W = T_6(sqrt y) - t
# degree 13: eta = b0 (one parameter).  degree 15: eta = b0 + b1 y.
import numpy as np, mpmath as mp
from numpy.polynomial import polynomial as Pl
def pieces(t):
    W = np.array([-1 - t, 18, -48, 32.0]); U4 = np.array([1, -12, 16.0]); ct = 7/6 * (5 + t*t)
    G0 = 11 * t * U4; G0[0] -= ct
    K = lambda eta: Pl.polyadd(Pl.polymul(Pl.polyadd(W, 4 * Pl.polymul([0, 1], Pl.polyder(W))), eta),
                               2 * Pl.polymul([0, 1], Pl.polymul(W, Pl.polyder(eta) if len(eta) > 1 else [0.0])))
    return W, G0, K
def maxG(c):                       # max over y >= 0 of polynomial c (neg. leading coeff), and where
    cr = Pl.polyroots(Pl.polyder(c)); ys = [0.0] + [r.real for r in cr if abs(r.imag) < 1e-9 and r.real > 0]
    v = [Pl.polyval(y, c) for y in ys]; i = int(np.argmax(v)); return v[i], ys[i]
def best13(t):                     # min over b0 < 0 of max_y G
    W, G0, K = pieces(t); K1 = K(np.array([1.0]))
    f = lambda b: maxG(Pl.polyadd(G0, b * K1))[0]
    lo, hi = -5.0, -1e-9
    for _ in range(200):
        a, b = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if f(a) < f(b): hi = b
        else: lo = a
    b = (lo + hi) / 2; return f(b), b, maxG(Pl.polyadd(G0, b * K1))[1], K1, W
lo, hi = 0.3, 0.7
for _ in range(60):
    m = (lo + hi) / 2
    if best13(m)[0] <= 0: lo = m
    else: hi = m
t = lo; v, b, ystar, K1, W = best13(t)
print('degree-13 crossover t =', repr(t), ' b0 =', b, ' touching point y* =', ystar, ' x* =', ystar**.5)
print('  K1(y*) =', Pl.polyval(ystar, K1), '  (single touching point at a root of K1?)')
print('  W(y*)  =', Pl.polyval(ystar, W), '  -> sign decides whether the next parameter can help')
