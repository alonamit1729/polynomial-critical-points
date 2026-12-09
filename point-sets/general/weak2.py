import numpy as np, weak, general as G, stair
def poly(k, phi):
    th = phi + 2*np.pi*np.arange(k)/k; return np.c_[np.cos(th), np.sin(th)]
print('regular polygons just off the Chebyshev position: (ext,ext) (infl,ext) (ext,infl) (infl,infl)')
for k in (4, 6, 8, 5):
    for t in (-0.03, 0.03):
        r = weak.weak_degree(poly(k, np.arccos(t)/k), 12); print(f'   k={k} t={t:+.2f}: ', r[(1,1)], r[(2,1)], r[(1,2)], r[(2,2)], flush=True)
# end condition at a CR set, even k: omega' takes the value omega'(x_1) only at x_1 (left end), resp. omega'(x_k) only at x_k
def end_ok(x):
    om = np.poly(x); d1 = np.polyder(om); out = []
    for xe in (x[0], x[-1]):
        r = np.roots(np.polysub(d1, [np.polyval(d1, xe)])); out.append(int(np.sum(np.abs(r.imag) < 1e-9)) == 1)
    return out
print('random CR sets with an even number of points: end condition (left, right), and degrees just off the CR position on the expensive side')
for k, seed in ((4, 1), (4, 2), (4, 3), (6, 1), (6, 2), (6, 3)):
    T = stair.make(k, seed, 2.0); H, g = G.hermite_g(T); c = g[-1]; a = 0.01 * np.sign(c)      # alpha*c > 0 : expensive side
    r = weak.weak_degree(G.rot(T, a), 12)
    print(f'   k={k} seed={seed}: end condition {end_ok(np.sort(T[:,0]))};  degrees', r[(1,1)], r[(2,1)], r[(1,2)], r[(2,2)], flush=True)
