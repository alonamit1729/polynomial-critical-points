import numpy as np, general as G, stair
rng = np.random.default_rng(3)
# (1) rotation derivative of the top coefficient A of the Hermite candidate at a CR set:
#     dA/dalpha = - sum_j 1/omega'(x_j)^2 - c^2 * sum_j (x_j - mean)^2 / (k^2 - 1)      (always negative?)
print('k   dA/dalpha (finite differences)   formula            c')
for k in (3, 4, 5, 6, 7, 8):
    for _ in range(2):
        x = np.sort(rng.uniform(-1, 1, k)); 
        if np.min(np.diff(x)) < 0.5 / k: continue
        T = G.cr_set(x, rng.uniform(0.5, 3)); T[:, 1] += rng.normal(); H, g = G.hermite_g(T); c = g[-1]
        e = 1e-5; fd = (G.hermite_g(G.rot(T, e))[0][0] - G.hermite_g(G.rot(T, -e))[0][0]) / (2 * e)
        dw = np.array([np.prod(x[j] - np.delete(x, j)) for j in range(k)])
        form = -np.sum(1 / dw**2) - c**2 * np.sum((x - x.mean())**2) / (k*k - 1)
        print(f'{k}   {fd: .6e}                 {form: .6e}   {c: .3f}')
# (2) which parallelograms +-u, +-v are zigzags in every direction?   u = (1,0), v = r (cos b, sin b)
def all_dirs(T, N=1440):
    for a in np.linspace(0, np.pi, N, endpoint=False):
        R = G.rot(T, a); xs = np.sort(R[:, 0])
        if np.min(np.diff(xs)) < 4e-3: continue
        if not G.zigzag(R): return False
    return True
print('\nparallelograms with half-diagonals u=(1,0), v=r(cos b, sin b): realizable in every direction? (rows r, columns b in degrees)')
bs = [15, 30, 45, 60, 75, 90]; print('   r\\b ' + ' '.join(f'{b:3d}' for b in bs))
for r in (0.2, 0.4, 0.6, 0.8, 1.0):
    print(f'   {r:.1f}  ' + ' '.join('  Y' if all_dirs(np.array([[1, 0], [-1, 0], [r*np.cos(np.radians(b)), r*np.sin(np.radians(b))], [-r*np.cos(np.radians(b)), -r*np.sin(np.radians(b))]])) else '  .' for b in bs))
# general quadrilaterals
cnt = sum(all_dirs(rng.normal(size=(4, 2)), 720) for _ in range(300)); print('random quadrilaterals realizable in every direction:', cnt, 'of 300')
# (3) affine images of regular polygons
def affreg(k, stretch, ang):
    th = 2*np.pi*np.arange(k)/k + 0.1; P = np.c_[np.cos(th), np.sin(th)]; c, s = np.cos(ang), np.sin(ang)
    A = np.array([[c, -s], [s, c]]) @ np.diag([1, stretch]) @ np.array([[c, s], [-s, c]]); return P @ A.T
for k in (5, 6, 7, 8):
    print(f'affinely regular {k}-gon, stretch factor -> realizable in every direction:', {st: all_dirs(affreg(k, st, 0.3)) for st in (0.95, 0.9, 0.8, 0.7, 0.5, 0.3)})
