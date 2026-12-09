import numpy as np, general as G, stair
from asym import jac, gram, top, cross
# (d) parallelograms: +-(s, -1), +-(1, b).  Least degree as s varies (general solver, no symmetry assumed).
b = 0.5
print('(d) parallelogram with vertices +-(s,-1), +-(1,0.5): least degree against s')
row = []
for s in np.r_[np.linspace(0.06, 0.5, 23), np.linspace(0.52, 0.96, 12)]:
    T = np.array([[-1, -b], [-s, 1], [s, -1], [1, b]], float); row.append((round(float(s), 3), G.least_degree(T, 24)))
print('   ', row)
# interior collision at the centre of a parallelogram with kappa = (1+b)/1 = 1.5: d * s -> C(1.5) = 2.8361 ?
def par(s, a, kappa):
    w = lambda u: np.abs((u*u - s*s) * (1 - u*u)); B = jac(2*a, -1.0, 1.0, 1, 1, 0); N = 2*a + 10
    return top(gram(B, 0, s, w, N), gram(B, s, 1, w, N)) - 1 / kappa
ss = []; aa = [20, 40, 80, 160]
for a in aa: ss.append(cross(lambda x: par(x, a, 1.5), min(0.5, 4.0/(4*a)), 1e-6))
d = 4*np.array(aa, float) + 5; print('    centre collision, kappa = 1.5: slopes of 1/s against degree:', np.round(np.diff(1/np.array(ss))/np.diff(d), 5), ' 1/C(1.5) =', round(1/2.836055, 5))
# (f) odd k: other orientations in the same arc where the candidate of degree 2k-1 loses its top coefficient
print('(f) isolated dips for five points: zeros of the top coefficient of the Hermite candidate inside the realizable arc')
found = 0
for seed in range(1, 41):
    T = stair.make(5, seed, 2.0); (ap, _, _), (am, _, _) = stair.arc(T); al = np.linspace(-am*0.98, ap*0.98, 801)
    A = np.array([G.hermite_g(G.rot(T, a))[0][0] for a in al]); sc = np.where(A[:-1] * A[1:] < 0)[0]
    for i in sc:
        if abs(al[i]) < 2 * (al[1] - al[0]): continue
        lo, hi = al[i], al[i+1]
        for _ in range(50):
            m = (lo + hi) / 2
            if G.hermite_g(G.rot(T, m))[0][0] * A[i] > 0: lo = m
            else: hi = m
        Tm = G.rot(T, lo); H, g = G.hermite_g(Tm); g2 = g[-3:] if len(g) >= 3 else g; rts = np.roots(g2)
        definite = np.all(np.abs(rts.imag) > 1e-9)
        d0 = G.least_degree(Tm, 12, tol=-1e-7); dn = G.least_degree(G.rot(T, lo + 1e-3), 12)
        found += 1
        if found <= 6: print(f'    seed {seed}: angle {lo:+.5f} (arc {-am:+.3f}..{ap:+.3f}); g has degree <= 2, definite: {bool(definite)}; least degree there ~ {d0}, nearby {dn}')
print('    sets with such an orientation:', found, 'of 40')
