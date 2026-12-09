import numpy as np, json, sys, general as G
def arc(T):
    T = G.sortx(T); d = np.diff(T, axis=0); psi = np.arctan2(d[:, 1], d[:, 0])      # in (-pi/2, pi/2)
    up = [(np.pi/2 - p, 'vertical', i) if p > 0 else (-p, 'horizontal', i) for i, p in enumerate(psi)]
    dn = [(np.pi/2 + p, 'vertical', i) if p < 0 else (p, 'horizontal', i) for i, p in enumerate(psi)]
    return min(up), min(dn)
def make(k, seed, height):
    rng = np.random.default_rng(seed)
    while True:
        x = np.sort(rng.uniform(-1, 1, k))
        if np.min(np.diff(x)) > 0.9 / k: break
    T = G.cr_set(x, height); T[:, 1] -= T[:, 1].mean(); T[:, 0] -= T[:, 0].mean(); return T
if __name__ == '__main__':
    k, seed, height, npts, Dmax = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    T = make(k, seed, height); (ap, tp, ip), (am, tm, im) = arc(T)
    H, g = G.hermite_g(T)
    # derivative of the top coefficient of the Hermite candidate under rotation
    e = 1e-5; Ap = G.hermite_g(G.rot(T, e))[0][0]; Am = G.hermite_g(G.rot(T, -e))[0][0]
    out = {'k': k, 'seed': seed, 'T': T.tolist(), 'end_plus': [ap, tp, ip], 'end_minus': [-am, tm, im], 'c': float(g[-1]), 'dA': float((Ap - Am) / (2*e)), 'rows': []}
    # grid: denser near 0 and near the ends
    u = np.linspace(-1, 1, npts); u = np.sign(u) * (1 - (1 - np.abs(u))**1.0)
    for v in u:
        a = v * (ap if v > 0 else am) * 0.997
        d = G.least_degree(G.rot(T, a), Dmax); out['rows'].append([float(a), None if d is None else (d if np.isfinite(d) else -1)])
    json.dump(out, open(f'stair_{k}_{seed}_{height}.json', 'w'))
    print(k, seed, height, 'arc: +%.3f (%s), -%.3f (%s)' % (ap, tp, am, tm), 'c=%.3g dA=%.3g' % (out['c'], out['dA']), flush=True)
    print('   ', [r[1] for r in out['rows']], flush=True)
