# Height alignment for three points with fixed abscissas: least ratio  rho_n = min_p int_{I1}|w|p^2 / int_{I2}|w|p^2 , deg p <= n.
import mpmath as mp
mp.mp.dps = 120
def polymul(a, b):
    r = [mp.mpf(0)] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b): r[i + j] += u * v
    return r
def moments(x, n, lo, hi, sgn):
    om = [mp.mpf(1)]
    for xj in x: om = polymul(om, [-xj, mp.mpf(1)])
    mom = lambda m: sgn * sum(c * (hi**(i + m + 1) - lo**(i + m + 1)) / (i + m + 1) for i, c in enumerate(om))
    return mp.matrix(n + 1, n + 1, ) if False else mp.matrix([[mom(i + j) for j in range(n + 1)] for i in range(n + 1)])
def rho(x, n):
    x = [mp.mpf(v) for v in x]
    G1 = moments(x, n, x[0], x[1], +1); G2 = moments(x, n, x[1], x[2], -1)      # w > 0 on I1, < 0 on I2 for three nodes
    L = mp.cholesky(G2); Li = mp.inverse(L); M = Li * G1 * Li.T; ev = mp.eigsy((M + M.T) / 2, eigvals_only=True)
    return min(ev), max(ev)
for x in ((-1, 0, 1), (-1, -0.2, 1), (-1, 0.5, 1)):
    gam = mp.acosh(1 + 2 * (mp.mpf(x[2]) - x[1]) / (mp.mpf(x[1]) - x[0])); prev = None; out = []
    for n in (4, 8, 12, 16, 20):
        lo, hi = rho(x, n); v = mp.log(1 / lo)
        if prev: out.append(float((v - prev[1]) / (2 * n - prev[0])))
        prev = (2 * n, v)
    print('abscissas', x, ': growth of log(1/rho) per unit of deg g:', [round(o, 4) for o in out], '  prediction arccosh(1 + 2|I2|/|I1|) =', mp.nstr(gam, 5))
