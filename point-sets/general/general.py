# Arbitrary finite point sets T = {(x_j, y_j)}.  Realization: P' = omega * g, omega = prod (x - x_j), g of constant sign.
import numpy as np, cvxpy as cp, warnings; warnings.filterwarnings('ignore')
from asym import jac, gram
def rot(T, a):
    c, s = np.cos(a), np.sin(a); return np.c_[T[:, 0]*c - T[:, 1]*s, T[:, 0]*s + T[:, 1]*c]
def sortx(T): return T[np.argsort(T[:, 0])]
def zigzag(T):
    T = sortx(T); d = np.diff(T[:, 1]); return bool(np.all(d[:-1] * d[1:] < 0)) and np.all(np.diff(T[:, 0]) > 0)
def cr_set(x, height=1.5):
    # critical points of P = c * int prod(x - x_j): the general critically realizable set with these abscissas
    x = np.sort(np.asarray(x, float)); om = np.poly(x); Om = np.polyint(om); y = np.polyval(Om, x)
    return np.c_[x, y * height / (y.max() - y.min())]
def grams(T, D):
    T = sortx(T); x, y = T[:, 0], T[:, 1]; n = D // 2; tgt = np.abs(np.diff(y))
    B = jac(n, x[0], x[-1], 1, 1); w = lambda u: np.abs(np.prod(u[None, :] - x[:, None], axis=0))
    return [gram(B, x[i], x[i+1], w, n + len(x) + 6) / tgt[i] for i in range(len(x) - 1)]
def margin(T, D):
    G = grams(T, D); n = G[0].shape[0]; q = cp.Variable((n, n), symmetric=True); s = cp.Variable(); kap = cp.Variable()
    cons = [q - s * np.eye(n) >> 0, cp.trace(q) == 1, kap >= 0] + [cp.sum(cp.multiply(Gi, q)) == kap for Gi in G]
    try:
        cp.Problem(cp.Maximize(s), cons).solve(solver='CLARABEL'); return float(s.value)
    except Exception: return float('nan')
def least_degree(T, Dmax=24, tol=1e-9):
    if not zigzag(T): return None
    k = len(T)
    if margin(T, Dmax) <= tol: return np.inf
    lo, hi = 0, Dmax                       # feasibility is monotone in D
    while lo < hi:
        mid = ((lo + hi) // 4) * 2
        if margin(T, mid) > tol: hi = mid
        else: lo = mid + 2
    return k + 1 + lo
def hermite_g(T):
    # the unique g of degree <= k-2 with H' = omega*g, H(x_j) = y_j, H'(x_j) = 0  (coefficients, high -> low)
    T = sortx(T); x, y = T[:, 0], T[:, 1]; k = len(x); V = np.zeros((2*k, 2*k))
    for j in range(k):
        V[j] = x[j] ** np.arange(2*k - 1, -1, -1); V[k + j, :-1] = np.arange(2*k - 1, 0, -1) * x[j] ** np.arange(2*k - 2, -1, -1)
    H = np.linalg.solve(V, np.r_[y, np.zeros(k)]); g, r = np.polydiv(np.polyder(H), np.poly(x)); return H, g
