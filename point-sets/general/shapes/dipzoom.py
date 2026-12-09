import numpy as np, json, itertools
from compute import rot, least, solve, types
from shapes import SHAPES
S = {k: T for k, g, n, T in SHAPES}
def combos(T, a):
    R = rot(T, a); o = np.argsort(R[:, 0]); x, y = R[o, 0], R[o, 1]; mid = types(y); out = {}
    for e1, e2 in itertools.product((1, 2), repeat=2):
        m = [e1] + mid + [e2]; D = least(x, y, m, 0)
        out['%s%s' % ('xi'[e1-1], 'xi'[e2-1])] = None if D is None else int(sum(m)) + 1 + D
    return mid, out
for key, centre in (('quad-gen', -10.25), ('quad-gen', 51.75), ('quad-kite', 62.5), ('quad-cr', 84.75)):
    print(key)
    for a in np.arange(centre - 2.0, centre + 2.01, 0.25):
        mid, c = combos(S[key], np.radians(a))
        print(f'   {a:7.2f}  interior {"".join("x" if m==1 else "i" for m in mid)}  ends xx {c["xx"]}  ix {c["ix"]}  xi {c["xi"]}  ii {c["ii"]}   -> {min(v for v in c.values() if v)}')
