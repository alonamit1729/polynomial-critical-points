# Steps of the staircase to higher degree, any k.  g >= 0 as Gram forms in an orthonormal Jacobi basis on the node span.
import numpy as np, cvxpy as cp, sys, json, warnings; warnings.filterwarnings('ignore')
from asym import jac, gram
def blocks(phi, k, D):
    th = phi + 2 * np.pi * np.arange(k) / k; x = np.cos(th); y = np.sin(th); t = np.cos(k * phi)
    w = lambda u: np.abs(np.cos(k * np.arccos(np.clip(u, -1, 1))) - t) if True else None
    if k % 2 == 0:
        sel = x > 0; o = np.argsort(x[sel]); xs = np.r_[0, x[sel][o]]; ys = np.r_[0, y[sel][o]]; tgt = np.abs(np.diff(ys)); m = D // 2
        out = []
        for par, dg in ((0, m // 2), (1, (m - 1) // 2)):
            if dg < 0: continue
            tp = 2 * dg + par; B = jac(tp, -xs[-1], xs[-1], 1, 1, par)
            out.append([gram(B, xs[i], xs[i+1], w, tp + 14) / tgt[i] for i in range(len(tgt))])
        return out
    o = np.argsort(x); xs = x[o]; ys = y[o]; tgt = np.abs(np.diff(ys)); n = D // 2; B = jac(n, xs[0], xs[-1], 1, 1)
    # outside [-1,1] is never needed: the nodes lie inside
    return [[gram(B, xs[i], xs[i+1], w, n + 14) / tgt[i] for i in range(k - 1)]]
def margin(phi, k, D):
    G = blocks(phi, k, D); s = cp.Variable(); kap = cp.Variable(); cons = []; tr = 0; ex = [0] * len(G[0])
    for Gp in G:
        n = Gp[0].shape[0]; q = cp.Variable((n, n), symmetric=True); cons.append(q - s * np.eye(n) >> 0); tr = tr + cp.trace(q)
        ex = [ex[i] + cp.sum(cp.multiply(Gp[i], q)) for i in range(len(ex))]
    cons += [e == kap for e in ex] + [tr == 1, kap >= 0]
    try:
        cp.Problem(cp.Maximize(s), cons).solve(solver='CLARABEL'); return float(s.value)
    except Exception: return float('nan')
if __name__ == '__main__':
    k = int(sys.argv[1]); side = sys.argv[2]; Dmax = int(sys.argv[3]); c = np.pi / (2 * k)
    deg_end = 0.0 if side == '+' else np.pi / k
    lo_start = c + (deg_end - c) * 1e-3; out = []
    for D in range(2, Dmax + 1, 2):
        if margin(lo_start, k, D) <= 1e-10: print(k, side, 'D =', D, 'degree', k + 1 + D, ': not feasible near t = 0', flush=True); continue
        lo, hi = (out[-1][2] if out else lo_start), c + (deg_end - c) * (1 - 1e-4)
        if margin(lo, k, D) <= 1e-10: lo = lo_start
        for _ in range(34):
            mid = (lo + hi) / 2
            if margin(mid, k, D) > 1e-10: lo = mid
            else: hi = mid
        out.append((D, float(np.cos(k * lo)), lo)); print(k, side, 'D =', D, 'degree', k + 1 + D, 'end of range t =', f'{np.cos(k*lo):.8f}', ' phi-distance to degenerate:', f'{abs(lo - deg_end):.6f}', flush=True)
    json.dump(out, open(f'gen_{k}{"p" if side == "+" else "m"}.json', 'w'))
