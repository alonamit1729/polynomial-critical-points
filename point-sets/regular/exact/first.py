# First crossovers from the closed form  s^3 g_t = (2k-1) t U_{k-2} - c_t,  c_t = (k+1)(k-1+t^2)/k   (need g <= 0).
#  even k, t<0:  degree 2k-1 works  iff  (2k-1)|t| mu_k  <= c_t,  mu_k  = -min U_{k-2}
#  odd  k     :  degree 2k   works  iff  (2k-1)|t| rho_k <= c_t,  rho_k = min_{nu>=0} max_x [U_{k-2}(x) - nu U_{k-1}(x)]
#  => |t| <= tau,  tau = smaller root of (k+1) t^2 - k(2k-1) kappa t + (k+1)(k-1) = 0
import mpmath as mp, sympy as sp
mp.mp.dps = 30
X = sp.symbols('x')
def maxpoly(c):       # max over the real line of a polynomial (list, high->low), negative even leading term
    d = [c[i] * (len(c) - 1 - i) for i in range(len(c) - 1)]
    rts = [r.real for r in mp.polyroots(d, maxsteps=500, extraprec=200) if abs(r.imag) < mp.mpf(10)**-20]
    vals = [(mp.polyval(c, r), r) for r in rts]; return max(vals)
def coeffs(expr): return [mp.mpf(sp.Rational(a)) for a in sp.Poly(expr, X).all_coeffs()]
def rho(k):
    a = coeffs(sp.chebyshevu(k - 2, X)); b = coeffs(sp.chebyshevu(k - 1, X))
    f = lambda nu: maxpoly([-nu * b[i] + ([mp.mpf(0)] + a)[i] for i in range(len(b))])[0]
    lo, hi = mp.mpf('1e-6'), mp.mpf(5)
    for _ in range(160):
        p, q = lo + (hi - lo) * mp.mpf('0.382'), lo + (hi - lo) * mp.mpf('0.618')
        if f(p) < f(q): hi = q
        else: lo = p
    return f((lo + hi) / 2), (lo + hi) / 2
def mu(k):
    a = coeffs(-sp.chebyshevu(k - 2, X)); return maxpoly(a)[0]
def tau(k, kap): 
    A, B, C = k + 1, k * (2*k - 1) * kap, (k + 1) * (k - 1); return (B - mp.sqrt(B*B - 4*A*C)) / (2*A)
table = {3: 0.64389, 4: 0.6, 5: 0.36756, 6: 0.44072}
for k in range(3, 13):
    if k % 2:
        r, nu = rho(k); print(f'k={k:2d} odd : rho = {mp.nstr(r, 14)} (nu = {mp.nstr(nu, 8)})  tau = {mp.nstr(tau(k, r), 12)}', '  table:', table.get(k, ''))
    else:
        m = mu(k); print(f'k={k:2d} even: mu  = {mp.nstr(m, 14)}                    tau- = {mp.nstr(tau(k, m), 12)}', '  table:', table.get(k, ''))
print('pentagon guess (45 - sqrt(1769))/8 =', mp.nstr((45 - mp.sqrt(1769)) / 8, 12), ' hexagon (165 - sqrt(23305))/28 =', mp.nstr((165 - mp.sqrt(23305)) / 28, 12))
