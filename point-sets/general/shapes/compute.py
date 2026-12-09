import numpy as np, cvxpy as cp, json, sys, time, warnings, itertools; warnings.filterwarnings('ignore')
from numpy.polynomial import chebyshev as Ch
from asym import jac, gram
from shapes import SHAPES
DMAX = 18
def rot(T, a):
    c, s = np.cos(a), np.sin(a); return np.c_[T[:, 0]*c - T[:, 1]*s, T[:, 0]*s + T[:, 1]*c]
def solve(x, y, m, D, want=False):
    n = D // 2; tgt = np.abs(np.diff(y)); B = jac(n, x[0], x[-1], 1, 1)
    w = lambda u: np.abs(np.prod((u[None, :] - x[:, None]) ** np.array(m)[:, None], axis=0))
    Gs = [gram(B, x[i], x[i+1], w, n + int(sum(m)) + 6) / tgt[i] for i in range(len(x) - 1)]
    N = n + 1; q = cp.Variable((N, N), symmetric=True); s = cp.Variable(); kap = cp.Variable()
    cons = [q - s*np.eye(N) >> 0, cp.trace(q) == 1, kap >= 0] + [cp.sum(cp.multiply(Gi, q)) == kap for Gi in Gs]
    try:
        cp.Problem(cp.Maximize(s), cons).solve(solver='CLARABEL')
    except Exception:
        return (-1, None)
    if s.value is None: return (-1, None)
    if not want: return (float(s.value), None)
    return (float(s.value), (q.value / kap.value, B))
def feasible(x, y, m, D): return solve(x, y, m, D)[0] > 1e-9
def least(x, y, m, start):
    D = min(max(start, 0), DMAX)
    if feasible(x, y, m, D):
        while D >= 2 and feasible(x, y, m, D - 2): D -= 2
        return D
    while D < DMAX:
        D += 2
        if feasible(x, y, m, D): return D
    return None
def poly(x, y, m, D):
    s, (Q, B) = solve(x, y, m, D, True)
    dP = int(sum(m)) + D; pad = min(0.35, 1.6 / (dP + 1)) * (x[-1] - x[0]); a, b = x[0] - pad, x[-1] + pad
    u = np.cos(np.pi * (np.arange(dP + 1) + .5) / (dP + 1)); xs = a + (b - a) * (u + 1) / 2
    V = B(xs); g = np.einsum('ij,ik,jk->k', Q, V, V); om = np.prod((xs[None, :] - x[:, None]) ** np.array(m)[:, None], axis=0)
    pp = Ch.Chebyshev.fit(xs, om * g, dP, domain=[a, b]); P = pp.integ()
    # sign: match the first difference
    eps = np.sign((P(x[1]) - P(x[0])) * (y[1] - y[0])); P = eps * P; P = P - P(x[0]) + y[0]
    err = float(np.max(np.abs(P(x) - y)))
    return [a, b, [float(c) for c in P.coef]], err
def types(y):
    d = np.diff(y); return [1 if d[j-1]*d[j] < 0 else 2 for j in range(1, len(y) - 1)]
def angle_data(T, a, prev):
    R = rot(T, a); o = np.argsort(R[:, 0]); x, y = R[o, 0], R[o, 1]; k = len(x)
    if np.min(np.diff(x)) < 1e-4 or np.min(np.abs(np.diff(y))) < 1e-4: return None
    mid = types(y); out = {'a': float(a), 'order': o.tolist(), 'mid': mid}
    if all(v == 1 for v in mid):
        m = [1] * k; D = least(x, y, m, prev.get('s', 0))
        out['s'] = None if D is None else k + 1 + D
        if D is not None:
            prev['s'] = D; out['sp'], out['se'] = poly(x, y, m, D)
    best = None
    for e1, e2 in itertools.product((1, 2), repeat=2):
        m = [e1] + mid + [e2]; key = 'w%d%d' % (e1, e2)
        D = least(x, y, m, prev.get(key, 0))
        if D is not None:
            prev[key] = D; deg = int(sum(m)) + 1 + D
            if best is None or deg < best[0]: best = (deg, m, D)
    if best:
        out['w'] = best[0]; out['wm'] = best[1]; out['wp'], out['we'] = poly(x, y, best[1], best[2])
    else: out['w'] = None
    return out
def cr_angles(T):
    k = len(T)
    def res(a):
        R = rot(T, a); o = np.argsort(R[:, 0]); x, y = R[o, 0], R[o, 1]
        if np.min(np.diff(x)) < 1e-6: return 1.0
        Om = np.polyint(np.poly(x)); w = np.diff(np.polyval(Om, x)); d = np.diff(y)
        return np.linalg.norm(d - (d @ w) / (w @ w) * w) / np.linalg.norm(d)
    al = np.radians(np.linspace(-92, 92, 3681)); r = np.array([res(a) for a in al]); out = []
    for i in range(1, len(al) - 1):
        if r[i] <= r[i-1] and r[i] <= r[i+1] and r[i] < 0.05:
            lo, hi = al[i-1], al[i+1]
            for _ in range(80):
                m1, m2 = lo + (hi - lo) * .382, lo + (hi - lo) * .618
                if res(m1) < res(m2): hi = m2
                else: lo = m1
            am = (lo + hi) / 2
            if res(am) < 1e-7: out.append(float((am + np.pi/2) % np.pi - np.pi/2))
    return sorted(set(round(a, 9) for a in out))
def events(T):
    ev = []
    for i in range(len(T)):
        for j in range(i):
            d = T[i] - T[j]; psi = np.arctan2(d[1], d[0])
            ev.append(['v', float((np.pi - psi) % np.pi - np.pi/2)])          # rotation making the pair vertical
            av = float((-psi + np.pi/2) % np.pi - np.pi/2)                    # rotation making the pair level
            R = rot(T, av); xs = np.sort(R[:, 0]); xi, xj = sorted([R[i, 0], R[j, 0]])
            if np.searchsorted(xs, xj) - np.searchsorted(xs, xi) == 1: ev.append(['h', av])
    return ev
if __name__ == '__main__':
    key = sys.argv[1]; step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    k_, grp, name, T = [s for s in SHAPES if s[0] == key][0]; t0 = time.time()
    crs = cr_angles(T)
    al = np.radians(np.arange(-90 + step/2, 90, step)); al = np.sort(np.r_[al, crs]); prev = {}; rows = []
    for a in al:
        r = angle_data(T, a, prev); rows.append(r)
    json.dump({'key': key, 'group': grp, 'name': name, 'T': T.tolist(), 'cr': crs, 'events': events(T), 'rows': rows, 'dmax': DMAX}, open(f'out_{key}.json', 'w'))
    errs = [r.get('se', 0) for r in rows if r] + [r.get('we', 0) for r in rows if r]
    print(key, 'done in %.0fs' % (time.time() - t0), 'CR angles (deg):', [round(np.degrees(c), 3) for c in crs], 'max vertex error %.1e' % max(errs), flush=True)
