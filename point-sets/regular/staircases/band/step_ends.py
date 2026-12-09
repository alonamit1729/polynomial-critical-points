"""Step ends of the staircases, for the applet and Figure fig-staircases.

Each step of d_s is open at its end: at the crossover the polynomial of the lower degree (the
"rigid" row in data-k.json) has acquired an extra flat point, so that rotation needs the next
degree.  For every rigid row other than the Chebyshev position this script

  * finds the extra critical points of the lower-degree limit (real zeros of P' that are not vertices),
  * finds the least degree D > deg that strongly realizes the polygon at exactly that rotation
    (checking every degree in between, so a skipped degree such as the hexagon's 15 is confirmed;
    a degree counts as feasible when its margin is over 10 times that of the limit, which sits a hair
    inside its step),
  * computes one realization of degree D (the analytic centre of the family) and checks that its
    critical points are exactly the k vertices,

and writes the results into data-k.json as   rigid row += {"flat": [x...], "nx": {"deg": D, "c": [...]}}
("nx" is left out where the next degree is not numerically clear-cut: the two outermost triangle rows,
where every margin is tiny; the applet then says only that a higher degree is needed).
(Chebyshev coefficients on the unit circle, as for "c").  For the square at t = -3/5 the degree-9
polynomial is exact: the degree-7 limit plus x Q^2/2 with Q = T_4 + 3/5, whose derivative is
Q (36x^4 + 205x^2/16 + 4/5) (pointed out by OpenAI's Dot).

usage: python3 step_ends.py 3 4 5 6        (rewrites ../../../data/regular-polygons/data-k.json)
"""
import os, sys, json, numpy as np
from numpy.polynomial import chebyshev as C
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gn

DATA = os.path.join(HERE, '../../../data/regular-polygons/data-%d.json')
X = np.linspace(-4, 4, 400001); G = np.linspace(-3, 3, 600001)


def g_of(F, n, t):
    """P' = (T_n - t) g: return g (Chebyshev)"""
    base = np.zeros(n + 1); base[n] = 1; base[0] -= t
    q, rem = C.chebdiv(C.chebder(np.array(F)), base); return q


def flats(F, n, t, rel=1e-6):
    """extra critical points of a step-end limit: the points where g (of constant sign) nearly vanishes.
    The rigid sample sits a hair inside the step, so the double zero of g shows as a near-zero minimum."""
    g = C.chebval(G, g_of(F, n, t)); a = np.abs(g); top = np.max(a[np.abs(G) <= 1])
    m = np.where((a[1:-1] <= a[:-2]) & (a[1:-1] <= a[2:]) & (a[1:-1] < rel * top))[0] + 1
    out = []
    for q in m:
        if not out or G[q] - out[-1] > 1e-3: out.append(float(G[q]))
    return out


def gmin_rel(F, n, t):
    g = C.chebval(G, g_of(F, n, t)); return np.min(np.sign(np.median(g)) * g) / np.max(np.abs(g[np.abs(G) <= 1]))


def polish(phi, n, F, deg):
    """project onto the vertex conditions exactly (least squares on g), as assemble.polish does"""
    xs, ys, t = gn.nodes(phi, n); base = np.zeros(n + 1); base[n] = 1; base[0] -= t; degg = deg - n - 1
    q, _ = C.chebdiv(C.chebder(np.array(F)), base); g = np.r_[q, np.zeros(degg + 1)][:degg + 1]
    A = np.array([np.diff(C.chebval(xs, C.chebint(C.chebmul(base, np.eye(degg + 1)[j])))) for j in range(degg + 1)]).T
    g = g + np.linalg.lstsq(A, np.diff(ys) - A @ g, rcond=None)[0]
    P = C.chebint(C.chebmul(base, g)); P = C.chebadd(P, [ys[0] - C.chebval(xs[0], P)])
    return P, g


def turning_ok(P, xs, ys, n, t):
    """critical points are exactly the vertices, each a turning point (g bounded away from 0), and P passes through them"""
    d = C.chebval(X, C.chebder(P)); s = np.sign(d); s = s[s != 0]
    changes = np.count_nonzero(np.diff(s))
    res = np.max(np.abs(C.chebval(xs, P) - ys)); gm = gmin_rel(P, n, t)
    return changes == len(xs) and gm > 1e-7, res, gm


def square_exact(r):
    """the degree-9 realization at t = -3/5: limit + x Q^2 / 2"""
    Q = C.chebadd(C.chebmul(np.eye(5)[4], [1]), [3 / 5])          # T_4 + 3/5 in Chebyshev form
    corr = C.chebmul([0, 0.5], C.chebmul(Q, Q))                    # x Q^2 / 2
    return C.chebadd(np.array(r['c']), corr)


def run(n):
    path = DATA % n; rows = json.load(open(path))
    centre = min(range(len(rows)), key=lambda j: abs(rows[j]['t']))
    for j, r in enumerate(rows):
        r.pop('nx', None); r.pop('flat', None)
        if not r['rigid'] or abs(r['t']) < 1e-12: continue
        xs, ys, t = gn.nodes(r['phi'], n)
        fl = flats(r['c'], n, t)
        m0 = gn.margin(r['phi'], n, r['deg'] - n - 1)
        out = j + (1 if j > centre else -1)
        known = rows[out]['deg'] if 0 <= out < len(rows) else None
        # least feasible degree above deg, checking every candidate (g has even degree, so steps of 2)
        D, tried = None, []
        for dd in range(r['deg'] + 2, r['deg'] + 13, 2):
            m = gn.margin(r['phi'], n, dd - n - 1); tried.append((dd, float(m)))
            if m > max(1e-8, 10 * m0): D = dd; break
        if D is None: r['flat'] = [round(x, 7) for x in fl]; print('  no degree found', n, r['t'], tried); continue
        if n == 4 and abs(r['t'] + 0.6) < 1e-9:
            P = square_exact(r); how = 'exact'
            assert D == 9
        else:
            F = gn.members(r['phi'], n, D - n - 1)['c']; P, g = polish(r['phi'], n, F, D); how = 'analytic centre'
        ok, res, gm = turning_ok(P, xs, ys, n, t)
        print(f"k={n} t={r['t']:+.7f}  limit deg {r['deg']} (margin {m0:.1e}), extra critical points {np.round(fl, 5).tolist()}"
              f"  ->  deg {D} [{how}] (data's next sample: {known}; skipped degrees {[d for d, m in tried[:-1]]})  ok={ok} residual={res:.1e} min g/max g={gm:.1e}")
        r['flat'] = [round(x, 7) for x in fl]
        if not ok or res > 1e-7: print('  next degree not certain here; left out'); continue
        r['nx'] = {'deg': D, 'c': [float(f'{v:.9g}') for v in P]}
    json.dump(rows, open(path, 'w'), separators=(',', ':'))


if __name__ == '__main__':
    for n in map(int, sys.argv[1:]): run(n)
