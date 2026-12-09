import numpy as np, json, sys, itertools
from compute import rot, least, types, DMAX
from shapes import SHAPES
S = {k: T for k, g, n, T in SHAPES}
def degs(T, a):
    R = rot(T, a); o = np.argsort(R[:, 0]); x, y = R[o, 0], R[o, 1]; k = len(x)
    if np.min(np.diff(x)) < 1e-6 or np.min(np.abs(np.diff(y))) < 1e-6: return None, None
    mid = types(y); s = None; w = None
    if all(m == 1 for m in mid):
        D = least(x, y, [1] * k, 0); s = None if D is None else k + 1 + D
    for e1, e2 in itertools.product((1, 2), repeat=2):
        m = [e1] + mid + [e2]; D = least(x, y, m, 0)
        if D is not None:
            v = int(sum(m)) + 1 + D; w = v if w is None else min(w, v)
    return s, w
def refine(T, a0, v0, a1, v1, idx, mn, depth=0):
    if v0 is None or v1 is None or abs(v1 - v0) <= mn: return []
    if abs(a1 - a0) < 2e-5 or depth > 18: return [(a0, a1, v0, v1)]
    am = (a0 + a1) / 2; vm = degs(T, am)[idx]
    if vm is None: return []
    return refine(T, a0, v0, am, vm, idx, mn, depth + 1) + refine(T, am, vm, a1, v1, idx, mn, depth + 1)
key = sys.argv[1]; d = json.load(open(f'out_{key}.json')); T = S[key]; k = len(T)
ev = sorted(a for _, a in d['events']); crs = set(round(c, 9) for c in d['cr'])
rows = [r for r in d['rows'] if r and round(r['a'], 9) not in crs]
out = {'s': [], 'w': []}
for r0, r1 in zip(rows, rows[1:]):
    if any(r0['a'] < e < r1['a'] for e in ev): continue
    for field, idx, mn in (('s', 0, 2), ('w', 1, 1)):
        v0, v1 = r0.get(field), r1.get(field)
        if v0 is None or v1 is None or abs(v1 - v0) <= mn: continue
        out[field] += refine(T, r0['a'], v0, r1['a'], v1, idx, mn)
sizes = {f: sorted(set((min(v0, v1), max(v0, v1)) for _, _, v0, v1 in out[f])) for f in out}
print(key, 'strong jumps > 2:', sizes['s'], '| realizable jumps > 1:', sizes['w'], flush=True)
json.dump({f: [[float(a), float(b), v0, v1] for a, b, v0, v1 in out[f]] for f in out}, open(f'jumps_{key}.json', 'w'))
