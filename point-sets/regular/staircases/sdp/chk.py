import numpy as np, json
from asym import jac, gram, top, cross
import gen
# (1) accuracy of the SDP route: square t>0, compare with the eigenvalue route
ex = dict((d, ph) for d, ph in json.load(open('asym_sqp.json')))
print('square t>0: degree, phi from SDP bisection, phi from eigenvalue problem')
c = np.pi / 8
for D in (4, 8, 16, 24, 32):
    lo, hi = c * (1 - 1e-3), 1e-4
    for _ in range(40):
        mid = (lo + hi) / 2
        if gen.margin(mid, 4, D) > 1e-10: lo = mid
        else: hi = mid
    print(f'   {5 + D:3d}  {lo:.8f}  {ex.get(5 + D, float("nan")):.8f}')
# (2) the kappa-model checked on polynomials: even q = A(x^2)^2 on [-1,1], weight |x^2 - s^2|, need  L2 <= kappa * L1
def poly(s, a, kappa):
    B = jac(2 * a, -1.0, 1.0, 0, 0, 0); N = 2 * a + 10; w = lambda u: np.abs(u*u - s*s)
    return top(gram(B, 0, s, w, N), gram(B, s, 1, w, N)) - 1 / kappa
for kappa in (1.0, 1.5):
    ss = []; aa = [20, 40, 80, 160]
    for a in aa: ss.append(cross(lambda x: poly(x, a, kappa), min(0.5, 4.0 / (4*a)), 1e-6))
    dd = 4 * np.array(aa, float); inv = 1 / np.array(ss)
    print(f'kappa = {kappa}: slopes of 1/s against deg q:', np.diff(inv) / np.diff(2 * dd / 2), ' -> s*tau estimate', 1 / (np.diff(inv) / np.diff(dd))[-1])
