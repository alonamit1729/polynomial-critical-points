# Triangle and square: only two independent vertex conditions, so realizability is a statement about one ratio,
# and the crossovers are generalized eigenvalue problems (no SDP needed).
import numpy as np, scipy.linalg as sla
from numpy.polynomial import legendre as Lg
def gram(fs, lo, hi, w, N):            # Gram matrix of the functions fs (callable -> array rows) on (lo,hi) with weight w
    z, om = Lg.leggauss(N); x = lo + (hi - lo) * (z + 1) / 2; om = om * (hi - lo) / 2
    V = fs(x); return (V * (om * w(x))) @ V.T
def legbasis(deg, lo, hi, parity=None):
    def f(x):
        z = (2 * x - lo - hi) / (hi - lo); V = Lg.legvander(z, deg).T * np.sqrt(2 * np.arange(deg + 1) + 1)[:, None]
        return V if parity is None else V[parity::2]
    return f
# ---------- triangle, 0 < phi < pi/6 (t > 0) ----------
def tri(phi, n):
    th = phi + 2 * np.pi * np.arange(3) / 3; o = np.argsort(np.cos(th)); x = np.cos(th)[o]; y = np.sin(th)[o]
    w = lambda u: np.abs(4 * (u - x[0]) * (u - x[1]) * (u - x[2])); B = legbasis(n, x[0], x[2]); N = n + 6
    G1 = gram(B, x[0], x[1], w, N); G2 = gram(B, x[1], x[2], w, N)
    lam = sla.eigh(G1, G2, eigvals_only=True, subset_by_index=[n, n])[0]
    return lam - (y[0] - y[1]) / (y[2] - y[1])                    # >= 0  <=>  degree 4+2n realizes it
# ---------- square, 0 < phi < pi/4 ; t = cos 4 phi ----------
def sq(phi, deg, kind, side):
    c, s = np.cos(phi), np.sin(phi); w = lambda u: np.abs(8 * (u*u - s*s) * (u*u - c*c))
    par = 0 if kind == 'A' else 1; top = 2 * deg + par; B = legbasis(top, -c, c, par); N = top + 8
    G1 = gram(B, 0, s, w, N); G2 = gram(B, s, c, w, N); r = (c + s) / c; k = G1.shape[0] - 1
    if side == '+':  return sla.eigh(G1, G2, eigvals_only=True, subset_by_index=[k, k])[0] - 1 / r   # max L1/L2 >= 1/r*
    else:            return sla.eigh(G2, G1, eigvals_only=True, subset_by_index=[k, k])[0] - r       # max L2/L1 >= r*
def cross(f, lo, hi, it=70):           # f(lo) >= 0 (feasible end), f(hi) < 0
    for _ in range(it):
        m = (lo + hi) / 2
        if f(m) >= 0: lo = m
        else: hi = m
    return lo
if __name__ == '__main__':
    print('triangle: degree, |t| at the end of its step   (table: .64389 .85606 .93271 .96474 .97985 .98765)')
    for n in range(1, 7):
        ph = cross(lambda p: tri(p, n), np.pi/6 - 1e-9, 1e-9); print('  ', 4 + 2*n, f'{np.cos(3*ph):.8f}')
    print('square t>0, A-type only (deg A = a):   (table: 9 -> .49506, 13 -> .70354, 17 -> .80668)')
    for a in range(1, 4):
        ph = cross(lambda p: sq(p, a, 'A', '+'), np.pi/8 - 1e-9, 1e-9); print('   a =', a, 'degree', 5 + 4*a, f'{np.cos(4*ph):.8f}')
    print('square t>0, B-type only (deg B = b):')
    for b in range(0, 4):
        f = lambda p: sq(p, b, 'B', '+')
        print('   b =', b, 'degree', 7 + 4*b, 'never' if f(np.pi/8 - 1e-9) < 0 else f'{np.cos(4*cross(f, np.pi/8 - 1e-9, 1e-9)):.8f}')
    print('square t<0:  (table: 7 -> -.6, 9 -> -.81947, 11 -> -.90807, 13 -> -.94854, 15 -> -.96902, 17 -> -.98024)')
    for m in range(1, 7):
        a, b = m // 2, (m - 1) // 2; out = []
        for kind, dg in (('A', a), ('B', b)):
            f = lambda p: sq(p, dg, kind, '-')
            out.append(None if f(np.pi/8 + 1e-9) < 0 else np.cos(4 * cross(f, np.pi/8 + 1e-9, np.pi/4 - 1e-9)))
        print('   m =', m, 'degree', 5 + 2*m, ' A(deg %d):' % a, out[0], ' B(deg %d):' % b, out[1])
