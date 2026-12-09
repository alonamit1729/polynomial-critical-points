import numpy as np, sympy as sp
exec(open('counts2.py').read().split("rng = np.random")[0])
import mpmath as mp
mp.mp.dps = 50
rng = np.random.default_rng(5)
for i in range(100000):
    pts = rng.normal(size=(3, 2)); args = list(pts[:, 0]) + list(pts[:, 1])
    cf = np.array([f(*args) for f in coef], float); r = np.roots(cf)
    n = int(np.sum(np.abs(r.imag) < 1e-9 * (1 + np.abs(r))))
    if n != 3:
        cfm = [mp.mpf(float(f(*args))) for f in coef]
        rm = mp.polyroots(cfm, maxsteps=500, extraprec=300); nm = sum(1 for z in rm if abs(mp.im(z)) < mp.mpf(10)**-30)
        P = pts - pts.mean(0); ang = []
        for k in range(3):
            u_, v_ = P[(k+1)%3]-P[k], P[(k+2)%3]-P[k]; ang.append(np.degrees(np.arccos(u_@v_/np.linalg.norm(u_)/np.linalg.norm(v_))))
        sides = sorted(np.linalg.norm(P[(k+1)%3]-P[k]) for k in range(3))
        print(f'#{i}: numpy roots {n}, 50-digit roots {nm}; angles {np.round(sorted(ang),3)}, side ratios {np.round(np.array(sides)/sides[-1],4)}; |leading coef| {abs(cf[0]):.2e}')
