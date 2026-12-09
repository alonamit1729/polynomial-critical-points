import numpy as np, sympy as sp
rng = np.random.default_rng(5)
def Fval(P, al):
    c, s = np.cos(al), np.sin(al); R = P @ np.array([[c, s], [-s, c]])
    o = np.argsort(R[:, 0]); x, y = R[o, 0], R[o, 1]; a, b = x[1]-x[0], x[2]-x[1]
    return (y[1]-y[0])*b**3*(b+2*a) + (y[2]-y[1])*a**3*(a+2*b)
def count_tri(P):
    # F as a quintic form: sample sign changes of F * (sign of the x-order permutation) on a fine grid, refine
    al = np.linspace(0, np.pi, 20001); v = []
    for a in al:
        c, s = np.cos(a), np.sin(a); R = P @ np.array([[c, s], [-s, c]]); o = np.argsort(R[:, 0])
        sg = np.linalg.det(np.eye(3)[o]); v.append(sg * Fval(P, a))
    v = np.array(v); return int(np.sum(v[:-1] * v[1:] < 0))
hist = {}
for _ in range(3000):
    P = rng.normal(size=(3, 2)); n = count_tri(P); hist[n] = hist.get(n, 0) + 1
print('triangles, tight angles per half-turn:', hist)
