# Local model for a tie in the interior of the node range (sine-kernel regime).
# q = psi^2 >= 0, psi band-limited to [-1,1] (type tau = 2).  Condition for half-gap s:
#     int (u^2 - s^2) psi^2 du  <=  (kappa - 1) * int_{-s}^{s} (s^2 - u^2) psi^2 du ,
# kappa = (height available on each side) / (half the drop).  Square t>0: kappa = 1 -> s*tau = pi.  Hexagon t<0: kappa = 3/2.
import numpy as np, json
from numpy.polynomial import legendre as Lg
def lam(s, kappa, J=40):
    be = (2 * np.arange(J) + 1) * np.pi / 2; z, om = Lg.leggauss(200); u = s * z; om = om * s
    with np.errstate(invalid='ignore', divide='ignore'):
        E = np.sinc((be[:, None] - u) / np.pi) + np.sinc((be[:, None] + u) / np.pi)       # FT of cos(beta xi) on [-1,1]
    K = (E * (om * (s*s - u*u))) @ E.T
    M = 2 * np.pi * np.diag(be**2 - s*s) - (kappa - 1) * K
    return np.linalg.eigvalsh(M)[0]
def crit(kappa):
    lo, hi = 0.2, np.pi / 2 + 1e-9         # lam(hi) <= 0, lam(lo) > 0
    for _ in range(60):
        m = (lo + hi) / 2
        if lam(m, kappa) <= 0: hi = m
        else: lo = m
    return 2 * hi                            # s * tau
for kap in (1.0, 1.25, 1.5, 2.0):
    print(f'kappa = {kap}:  s*tau -> {crit(kap):.6f}')
C = crit(1.5)
g = json.load(open('gen_6m.json')); rows = [(6 + 1 + D, ph) for D, t, ph in g if D % 4 == 0]
d = np.array([r[0] for r in rows], float); f = np.pi/6 - np.array([r[1] for r in rows])
print('\nhexagon t<0, steps of four: degree, phi-distance, 1/phi-distance')
for a, b in zip(d, f): print(f'   {int(a):3d}  {b:.6f}  {1/b:.4f}')
slope = np.diff(1/f) / np.diff(d); print('slopes of 1/phi against d:', np.round(slope, 5))
print('prediction for the limiting slope: 1/(C * cos(pi/6)) =', 1 / (C * np.cos(np.pi/6)), ' i.e. phi*d ->', C * np.cos(np.pi/6))
g = json.load(open('gen_6p.json')); rows = [(7 + D, ph) for D, t, ph in g if D % 6 == 0]
d = np.array([r[0] for r in rows], float); f = np.array([r[1] for r in rows])
print('\nhexagon t>0, main steps: degrees', d.astype(int), ' slopes of 1/phi against d:', np.round(np.diff(1/f)/np.diff(d), 5), ' (1/pi =', round(1/np.pi, 5), ')')
