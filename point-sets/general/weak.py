# Weak realizations: the stationary points of P (extrema and flat inflections) are exactly T.
# P' = prod (x - x_j)^{m_j} * g,  g > 0;  m_j odd at a turn, even where the heights keep their direction; ends free.
import numpy as np, cvxpy as cp, itertools, warnings; warnings.filterwarnings('ignore')
import general as G
from asym import jac, gram
def types(T):
    T = G.sortx(T); d = np.diff(T[:, 1])
    if np.any(d == 0) or np.any(np.diff(T[:, 0]) <= 0): return None
    return [1 if d[j-1] * d[j] < 0 else 2 for j in range(1, len(T) - 1)]
def margin(T, m, D):
    T = G.sortx(T); x, y = T[:, 0], T[:, 1]; n = D // 2; tgt = np.abs(np.diff(y)); m = np.array(m)
    B = jac(n, x[0], x[-1], 1, 1); w = lambda u: np.abs(np.prod((u[None, :] - x[:, None]) ** m[:, None], axis=0))
    Gs = [gram(B, x[i], x[i+1], w, n + int(m.sum()) + 6) / tgt[i] for i in range(len(x) - 1)]
    N = n + 1; q = cp.Variable((N, N), symmetric=True); s = cp.Variable(); kap = cp.Variable()
    cons = [q - s * np.eye(N) >> 0, cp.trace(q) == 1, kap >= 0] + [cp.sum(cp.multiply(Gi, q)) == kap for Gi in Gs]
    try:
        cp.Problem(cp.Maximize(s), cons).solve(solver='CLARABEL'); return float(s.value)
    except Exception: return float('nan')
def least(T, m, Dmax=20, tol=1e-9):
    if margin(T, m, Dmax) <= tol: return np.inf
    lo, hi = 0, Dmax
    while lo < hi:
        mid = ((lo + hi) // 4) * 2
        if margin(T, m, mid) > tol: hi = mid
        else: lo = mid + 2
    return 1 + int(np.sum(m)) + lo
def weak_degree(T, Dmax=20):
    mid = types(T)
    if mid is None: return None
    out = {}
    for a, b in itertools.product((1, 2), repeat=2):
        out[(a, b)] = least(T, [a] + mid + [b], Dmax)
    return out
if __name__ == '__main__':
    def poly(k, phi):
        th = phi + 2*np.pi*np.arange(k)/k; return np.c_[np.cos(th), np.sin(th)]
    for k in (4, 5, 6):
        print(f'regular {k}-gon: t, least degree with ends (extremum,extremum) / (inflection,extremum) / (extremum,inflection) / (inflection,inflection)')
        for t in (-0.95, -0.9, -0.8, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
            r = weak_degree(poly(k, np.arccos(t)/k), 22); print(f'   t={t:+.2f}: ', r[(1,1)], r[(2,1)], r[(1,2)], r[(2,2)], '   <-- lower with an end inflection' if min(r[(2,1)], r[(1,2)], r[(2,2)]) < r[(1,1)] else '', flush=True)
