import numpy as np, scipy.linalg as sla, json, sys
from scipy.special import eval_jacobi, gammaln
from numpy.polynomial import legendre as Lg
def jac(deg, lo, hi, al, be, parity=None):       # orthonormal Jacobi basis on (lo,hi), weight (hi-x)^al (x-lo)^be
    j = np.arange(deg + 1)
    lh = (al + be + 1) * np.log(2) - np.log(2*j + al + be + 1) + gammaln(j + al + 1) + gammaln(j + be + 1) - gammaln(j + al + be + 1) - gammaln(j + 1)
    nrm = np.exp(-0.5 * lh) * ((hi - lo) / 2) ** (-(al + be + 1) / 2)
    def f(x):
        z = (2 * x - lo - hi) / (hi - lo); V = np.array([eval_jacobi(i, al, be, z) for i in j]) * nrm[:, None]
        return V if parity is None else V[parity::2]
    return f
def gram(fs, lo, hi, w, N):
    z, om = Lg.leggauss(N); x = lo + (hi - lo) * (z + 1) / 2; om = om * (hi - lo) / 2
    V = fs(x); return (V * (om * w(x))) @ V.T
top = lambda A, B: sla.eigh(A, B, eigvals_only=True, subset_by_index=[A.shape[0]-1, A.shape[0]-1])[0]
def tri(phi, n):
    th = phi + 2 * np.pi * np.arange(3) / 3; o = np.argsort(np.cos(th)); x = np.cos(th)[o]; y = np.sin(th)[o]
    w = lambda u: np.abs(4 * (u - x[0]) * (u - x[1]) * (u - x[2])); B = jac(n, x[0], x[2], 1, 2); N = n + 8
    return top(gram(B, x[0], x[1], w, N), gram(B, x[1], x[2], w, N)) - (y[0] - y[1]) / (y[2] - y[1])
def sq(phi, deg, kind, side):
    c, s = np.cos(phi), np.sin(phi); w = lambda u: np.abs(8 * (u*u - s*s) * (u*u - c*c))
    par = 0 if kind == 'A' else 1; tp = 2 * deg + par; N = tp + 10; r = (c + s) / c
    if side == '+':
        B = jac(tp, -c, c, 1, 1, par); return top(gram(B, 0, s, w, N), gram(B, s, c, w, N)) - 1 / r
    B = jac(tp, -c, c, 2, 2, par); return top(gram(B, s, c, w, N), gram(B, 0, s, w, N)) - r
def cross(f, lo, hi, it=60):
    for _ in range(it):
        m = (lo + hi) / 2
        if f(m) >= 0: lo = m
        else: hi = m
    return lo
if __name__ == '__main__':
    what = sys.argv[1]; out = []
    if what == 'tri':
        for n in [1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64,80,96,128,160,200,256]:
            ph = cross(lambda p: tri(p, n), min(np.pi/6 - 1e-9, 12.0 / (2*n+4)**2 * 3), 1e-12); d = 4 + 2*n
            out.append((d, ph)); print(d, f'phi={ph:.10e}  phi*d^2={ph*d*d:.6f}', flush=True)
    if what == 'sqp':
        for a in [1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64,80,96,128,160,200]:
            ph = cross(lambda p: sq(p, a, 'A', '+'), min(np.pi/8 - 1e-9, 4.0/(4*a+5)), 1e-12); d = 5 + 4*a
            out.append((d, ph)); print(d, f'phi={ph:.10e}  phi*d={ph*d:.6f}  pi/phi - d = {np.pi/ph - d:.6f}', flush=True)
    if what == 'sqm':
        for m in [1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64,80,96,128,160,200,256]:
            kind, dg = ('A', m // 2) if m % 2 == 0 else ('B', (m - 1) // 2); d = 5 + 2*m
            ph = cross(lambda p: sq(p, dg, kind, '-'), max(np.pi/8 + 1e-9, np.pi/4 - 30.0/d**2), np.pi/4 - 1e-12)
            out.append((d, np.pi/4 - ph)); print(d, kind, f"phi'={np.pi/4 - ph:.10e}  phi'*d^2={(np.pi/4 - ph)*d*d:.6f}", flush=True)
    json.dump(out, open(f'asym_{what}.json', 'w'))
