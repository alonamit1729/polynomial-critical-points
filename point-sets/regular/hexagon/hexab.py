# Hexagon: which part of g = A(x^2)^2 + x^2 B(x^2)^2 matters?  Crossovers with deg A <= a, deg B <= b prescribed separately.
import numpy as np, cvxpy as cp, sys, json, warnings; warnings.filterwarnings('ignore')
from asym import jac, gram
def setup(phi, a, b, k=6):
    th = phi + 2 * np.pi * np.arange(k) / k; x = np.cos(th); y = np.sin(th); sel = x > 0; o = np.argsort(x[sel]); xs = x[sel][o]; ys = y[sel][o]
    nodes = np.r_[0, xs]; hts = np.r_[0, ys]; tgt = np.abs(np.diff(hts)); t = np.cos(k * phi)
    w = lambda u: np.abs(np.cos(k * np.arccos(np.clip(u, -1, 1))) - t)
    G = []
    for par, dg in ((0, a), (1, b)):
        if dg < 0: G.append(None); continue
        tp = 2 * dg + par; B = jac(tp, -xs[-1], xs[-1], 1, 1, par)
        G.append([gram(B, nodes[i], nodes[i+1], w, tp + 12) / tgt[i] for i in range(len(xs))])
    return G
def margin(phi, a, b, k=6):
    G = setup(phi, a, b, k); Q = []; cons = []; s = cp.Variable(); kap = cp.Variable(); tr = 0; ex = [0] * (k // 2)
    for Gp in G:
        if Gp is None: continue
        n = Gp[0].shape[0]; q = cp.Variable((n, n), symmetric=True); cons.append(q - s * np.eye(n) >> 0); tr = tr + cp.trace(q)
        ex = [ex[i] + cp.sum(cp.multiply(Gp[i], q)) for i in range(k // 2)]
    cons += [e == kap for e in ex] + [tr == 1, kap >= 0]
    try:
        cp.Problem(cp.Maximize(s), cons).solve(solver='CLARABEL'); return float(s.value)
    except Exception: return float('nan')
def last_feasible(a, b, side, k=6, npts=48):
    c = np.pi / (2 * k); far = 1e-3 if side == '+' else np.pi / k - 1e-3
    grid = c + (far - c) * (np.arange(1, npts + 1) / npts) ** 1.0
    ms = [margin(p, a, b, k) for p in grid]; feas = [i for i, m in enumerate(ms) if m > 1e-9]
    if not feas: return None
    i = feas[-1]
    if i == npts - 1: return float(np.cos(k * grid[i]))
    lo, hi = grid[i], grid[i + 1]
    for _ in range(26):
        m = (lo + hi) / 2
        if margin(m, a, b, k) > 1e-9: lo = m
        else: hi = m
    first = grid[feas[0]]
    return [float(np.cos(k * lo)), float(np.cos(k * first)), len(feas) == i - feas[0] + 1]
if __name__ == '__main__':
    side = sys.argv[1]; k = int(sys.argv[2]); res = {}
    for a in range(0, int(sys.argv[3]) + 1):
        for b in range(-1, a + 2):
            r = last_feasible(a, b, side, k); res[f'{a},{b}'] = r; print(side, 'deg A =', a, 'deg B =', b, '->', r, flush=True)
    json.dump(res, open(f'hexab_{k}{"p" if side == "+" else "m"}.json', 'w'))
