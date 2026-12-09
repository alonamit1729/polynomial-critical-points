import os; HERE = os.path.dirname(os.path.abspath(__file__))
"""True family envelopes for the regular-polygon-polynomials applet.
Resumable: one file per (k, row) in env_out/k/; finished rows are skipped."""
import json, os, sys, time, numpy as np, cvxpy as cp, warnings; warnings.filterwarnings('ignore')
from numpy.polynomial import chebyshev as C, polynomial as Pn
sys.path.insert(0, HERE); import gn
DATA = os.path.join(HERE, '../../../data/regular-polygons/data-%d.json')
OUT = os.path.join(HERE, 'env_out/%d')
XG = np.round(np.linspace(-1.6, 1.6, 65), 6)

def solve_row(k, r):
    phi = -r['phi']; D = r['deg'] - k - 1
    xs, ys, t, base, h, cols, tg, sgn = gn.setup(phi, k, D)
    # scale from the homogeneous max-margin point
    Q2 = cp.Variable((h+1, h+1), symmetric=True); s2 = cp.Variable(); k2 = cp.Variable()
    ex2 = sum(Q2[a, b]*cols[(a, b)] for (a, b) in cols)
    cp.Problem(cp.Maximize(s2), [ex2 == k2*tg, cp.trace(Q2) == 1, k2 >= 0, Q2 - s2*np.eye(h+1) >> 0]).solve(solver='CLARABEL')
    sig = np.trace(Q2.value/k2.value)/(h+1)
    Q = cp.Variable((h+1, h+1), symmetric=True); W = cp.Parameter((h+1, h+1))
    ex = sum(Q[a, b]*cols[(a, b)] for (a, b) in cols)
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(W, Q))), [ex == tg/sig, Q >> 0])
    I = {(a, b): C.chebint(C.chebmul(base, C.chebmul(gn.e(a), gn.e(b)))) for (a, b) in cols}
    I0 = {key: C.chebval(xs[0], v) for key, v in I.items()}
    def extremes(Wm):       # returns (min, max) of sum Wm*Qt; objective normalised for conditioning
        nrm = max(np.abs(Wm).max(), 1e-300); out = []
        for s in (1, -1):
            W.value = s*Wm/nrm; val = None
            for solver in ('CLARABEL', 'SCS'):
                try:
                    prob.solve(solver=solver, **({'eps': 1e-9, 'max_iters': 200000} if solver == 'SCS' else {}))
                    if prob.status in ('optimal', 'optimal_inaccurate'): val = s*prob.value*nrm; break
                except Exception: pass
            if val is None: raise RuntimeError('both solvers failed')
            out.append(val)
        return min(out), max(out)
    sym = lambda f: np.array([[f(a, b) for b in range(h+1)] for a in range(h+1)])
    cdata = np.array(r['c'])
    lo, hi = [], []
    for x0 in XG:
        Wm = sym(lambda a, b: C.chebval(x0, I[(a, b)]) - I0[(a, b)])
        mn, mx = extremes(Wm)
        vals = sorted([ys[0] + sgn*sig*mn, ys[0] + sgn*sig*mx])   # gn orientation
        pd = C.chebval(x0, cdata)                                   # data orientation = -gn
        lo.append(-vals[1] - pd); hi.append(-vals[0] - pd)
    clo, chi = [], []
    mono = {key: C.cheb2poly(v) for key, v in I.items()}
    for m in range(r['deg'] + 1):
        if m == 0:
            Wm = sym(lambda a, b: C.chebval(0.0, I[(a, b)]) - I0[(a, b)]); off = ys[0]
        else:
            Wm = sym(lambda a, b: mono[(a, b)][m] if m < len(mono[(a, b)]) else 0.0); off = 0.0
        mn, mx = extremes(Wm)
        vals = sorted([off + sgn*sig*mn, off + sgn*sig*mx])
        clo.append(-vals[1]); chi.append(-vals[0])
    return dict(lo=lo, hi=hi, clo=clo, chi=chi)

def main(k, wid, nw):
    os.makedirs(OUT % k, exist_ok=True)
    d = json.load(open(DATA % k))
    for j, r in enumerate(d):
        if j % nw != wid or r['rigid']: continue
        if k % 2 == 1 and r['t'] < 0: continue          # mirror of a t>0 row
        f = os.path.join(OUT % k, '%d.json' % j)
        if os.path.exists(f): continue
        t0 = time.time()
        try: res = solve_row(k, r)
        except Exception as ex:
            print('FAIL', k, j, ex, flush=True); continue
        json.dump(res, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
        print('ok', k, j, r['deg'], round(time.time()-t0, 1), flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'test':
        k = int(sys.argv[2]); d = json.load(open(DATA % k)); j = int(sys.argv[3])
        t0 = time.time(); res = solve_row(k, d[j]); print('secs', round(time.time()-t0, 1))
        print('lo', np.round(res['lo'][::8], 4)); print('hi', np.round(res['hi'][::8], 4))
        print('max width', max(np.array(res['hi'])-np.array(res['lo'])), 'min hi', min(res['hi']), 'max lo', max(res['lo']))
        mono = np.r_[C.cheb2poly(d[j]['c'])]
        print('coef inside?', all(res['clo'][m]-1e-6 <= mono[m] <= res['chi'][m]+1e-6 for m in range(len(mono))))
    else:
        for k in (3, 4, 5, 6): main(k, int(sys.argv[1]), int(sys.argv[2]))
        print('ALL DONE', flush=True)
