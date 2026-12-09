import numpy as np, sympy as sp
exec(open('counts2.py').read().split("rng = np.random")[0])
def nroots(pts):
    args = list(pts[:, 0]) + list(pts[:, 1]); cf = np.array([f(*args) for f in coef], float); r = np.roots(cf)
    return int(np.sum(np.abs(r.imag) < 1e-9 * (1 + np.abs(r))))
# triangle (0,0),(1,0),(u,v), v>0: for each u find the largest v with only one root
for u in [-1.0, -0.5, 0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0, 1.5, 2.0]:
    lo, hi = 1e-9, 1.0
    if nroots(np.array([[0, 0], [1, 0], [u, hi]])) != 3: print(u, 'not 3 at v=1'); continue
    if nroots(np.array([[0, 0], [1, 0], [u, lo]])) == 3: print(f'u={u:5.2f}: three roots down to v=1e-9'); continue
    for _ in range(60):
        m = np.sqrt(lo * hi)
        if nroots(np.array([[0, 0], [1, 0], [u, m]])) == 3: hi = m
        else: lo = m
    ang = np.degrees(np.pi - np.arctan2(hi, abs(u)) - np.arctan2(hi, abs(1 - u))) if 0 < u < 1 else None
    print(f'u={u:5.2f}: one root for v < {hi:.3e}' + (f'  (largest angle > {ang:.4f} deg)' if ang else ''))
