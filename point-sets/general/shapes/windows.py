# For k = 4 and g quadratic: P' = eps * prod (x-x_j)^{m_j} * (c0 + c1 x + c2 x^2).  Three height differences fix (eps*c) uniquely
# (3 linear equations, 3 unknowns).  Realizable at that degree iff the solution is a positive-definite quadratic (or the negative of one).
import numpy as np
from numpy.polynomial import polynomial as Pl
from compute import rot, types
from shapes import SHAPES
S = {k: T for k, g, n, T in SHAPES}
def ok(T, a, ends):
    R = rot(T, a); o = np.argsort(R[:, 0]); x, y = R[o, 0], R[o, 1]; mid = types(y)
    m = [ends[0]] + mid + [ends[1]]; om = [1.0]
    for xj, mj in zip(x, m): om = Pl.polymul(om, Pl.polypow([-xj, 1.0], mj))
    A = np.zeros((3, 3))
    for i in range(3):
        for p in range(3):
            I = Pl.polyint(Pl.polymul(om, [0] * p + [1])); A[i, p] = Pl.polyval(x[i + 1], I) - Pl.polyval(x[i], I)
    c = np.linalg.solve(A, np.diff(y)); disc = c[1] ** 2 - 4 * c[0] * c[2]
    return disc < 0, 1 + sum(m) + 2
def windows(key, ends):
    T = S[key]; al = np.arange(-90, 90, 0.01); flags = np.array([ok(T, np.radians(a), ends)[0] for a in al]); out = []
    i = 0
    while i < len(al):
        if flags[i]:
            j = i
            while j + 1 < len(al) and flags[j + 1]: j += 1
            out.append((round(al[i], 2), round(al[j], 2))); i = j + 1
        else: i += 1
    return out
for key in ('quad-gen', 'quad-kite', 'quad-cr', 'quad-sq'):
    print(key)
    for ends, lab in (((1, 1), 'both ends extrema, degree 7'), ((2, 1), 'left end flat, degree 8'), ((1, 2), 'right end flat, degree 8'), ((2, 2), 'both ends flat, degree 9')):
        print(f'   {lab:28s}', windows(key, ends))
