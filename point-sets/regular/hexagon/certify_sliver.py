# Certificates for d_6(t) near t = 0.496-0.499 (hexagon, + side).
# G >= 0 of degree D (Gram form G = sum Q_ab T_a T_b, Q PSD), P' = (T_k - t) * sgn * G,
# constraints  A_j(G) := int_{x_j}^{x_{j+1}} (T_k - t) G = b_j := sgn*(y_{j+1}-y_j)  (up to a factor kappa>0).
# Feasible  <=> exists Q > 0 with A(Q) = b.          (primal certificate, checked in 50 digits)
# Infeasible <=  exists y with M(y) = sum_j y_j A_j  PSD as a Gram form and y.b < 0   (dual certificate)
import sys, numpy as np, cvxpy as cp, mpmath as mp
mp.mp.dps = 50
def cheb(n):                      # monomial coeffs (low->high) of T_n, exact integers
    a, b = [1], [0, 1]
    if n == 0: return a
    for _ in range(n - 1): a, b = b, [ -x for x in a + [0, 0]][:len(b)+1]; b = [ (2*([0]+a)[i] if i < len(a)+1 else 0) - (b[i] if i < len(b) else 0) for i in range(len(a)+1)] if False else b
    return b
def T(n):
    P = [[1], [0, 1]]
    for m in range(2, n + 1):
        nxt = [0] * (m + 1)
        for i, c in enumerate(P[m-1]): nxt[i+1] += 2 * c
        for i, c in enumerate(P[m-2]): nxt[i] -= c
        P.append(nxt)
    return P[n]
def pmul(p, q):
    r = [mp.mpf(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, c in enumerate(q): r[i+j] += a * c
    return r
def pint(p, lo, hi):
    return sum(c * (hi**(i+1) - lo**(i+1)) / (i + 1) for i, c in enumerate(p))
def setup(k, t, D, prec=True):
    phi = mp.acos(mp.mpf(t)) / k                    # + side: phi in (0, pi/(2k))
    th = [phi + 2*mp.pi*j/k for j in range(k)]
    pts = sorted([(mp.cos(a), mp.sin(a)) for a in th])
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    dy = [ys[j+1] - ys[j] for j in range(k-1)]
    sgn = mp.sign(dy[0]) * (-1)**(k-1)
    b = [sgn * d for d in dy]
    base = [mp.mpf(c) for c in T(k)]; base[0] -= mp.mpf(t)
    h = D // 2; Tm = [[mp.mpf(c) for c in T(a)] for a in range(h+1)]
    A = [[[None]*(h+1) for _ in range(h+1)] for _ in range(k-1)]
    for a in range(h+1):
        for c in range(a, h+1):
            f = pmul(base, pmul(Tm[a], Tm[c]))
            for j in range(k-1):
                A[j][a][c] = A[j][c][a] = pint(f, xs[j], xs[j+1])
    return A, b, h
def tofloat(A): return np.array([[[float(v) for v in r] for r in M] for M in A])
def primal(k, t, D):
    A, b, h = setup(k, t, D); Af = tofloat(A); bf = np.array([float(v) for v in b])
    sc = 1/np.abs(bf); Q = cp.Variable((h+1, h+1), symmetric=True); s = cp.Variable(); kap = cp.Variable()
    cons = [cp.sum(cp.multiply(Af[j], Q)) * sc[j] == kap * bf[j] * sc[j] for j in range(k-1)]
    cp.Problem(cp.Maximize(s), cons + [cp.trace(Q) == 1, kap >= 0, Q - s*np.eye(h+1) >> 0]).solve(solver='CLARABEL')
    if s.value is None or s.value <= 0 or kap.value <= 0: return ('no primal', s.value)
    Q0 = mp.matrix((Q.value / kap.value).tolist())
    # exact-ish correction onto A(Q) = b, minimal Frobenius norm, in 50 digits
    m = k - 1; r = [sum(A[j][a][c]*Q0[a, c] for a in range(h+1) for c in range(h+1)) - b[j] for j in range(m)]
    G = mp.matrix(m, m)
    for i in range(m):
        for j in range(m): G[i, j] = sum(A[i][a][c]*A[j][a][c] for a in range(h+1) for c in range(h+1))
    lam = mp.lu_solve(G, mp.matrix([-v for v in r]))
    Q1 = Q0.copy()
    for a in range(h+1):
        for c in range(h+1): Q1[a, c] += sum(lam[j]*A[j][a][c] for j in range(m))
    res = max(abs(sum(A[j][a][c]*Q1[a, c] for a in range(h+1) for c in range(h+1)) - b[j]) for j in range(m))
    ev = mp.eigsy(Q1)[0]; lmin = min(ev[i] for i in range(h+1)); scale = max(abs(ev[i]) for i in range(h+1))
    return ('FEASIBLE' if lmin > 0 else 'unverified', float(lmin/scale), float(res))
def dual(k, t, D):
    A, b, h = setup(k, t, D); Af = tofloat(A); bf = np.array([float(v) for v in b])
    sc = 1/np.abs(bf); y = cp.Variable(k-1); s = cp.Variable()
    M = sum(y[j]*sc[j]*Af[j] for j in range(k-1))
    cp.Problem(cp.Maximize(s), [y @ (bf*sc) == -1, cp.norm(y, 'inf') <= 1e4, M - s*np.eye(h+1) >> 0]).solve(solver='CLARABEL')
    if s.value is None or s.value <= 0: return ('no dual', s.value)
    yv = [mp.mpf(float(v)) * mp.mpf(float(c)) for v, c in zip(y.value, sc)]
    Mm = mp.matrix(h+1, h+1)
    for a in range(h+1):
        for c in range(h+1): Mm[a, c] = sum(yv[j]*A[j][a][c] for j in range(k-1))
    ev = mp.eigsy(Mm)[0]; lmin = min(ev[i] for i in range(h+1)); scale = max(abs(ev[i]) for i in range(h+1))
    yb = sum(yv[j]*b[j] for j in range(k-1))
    return ('INFEASIBLE' if lmin > 0 and yb < 0 else 'unverified', float(lmin/scale), float(yb))
if __name__ == '__main__':
    k = int(sys.argv[1])
    for t in [float(x) for x in sys.argv[2].split(',')]:
        for D in [int(x) for x in sys.argv[3].split(',')]:
            p = primal(k, t, D)
            out = p if p[0] == 'FEASIBLE' else dual(k, t, D)
            print(f"k={k} t={t:.5f} deg P={k+1+D:2d}: {out}", flush=True)
