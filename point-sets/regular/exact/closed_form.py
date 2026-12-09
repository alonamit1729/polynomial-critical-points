# Claim: the unique polynomial H of degree <= 2k-1 with H(x_j)=y_j, H'(x_j)=0 at the vertices of the k-gon is
#   H = (T_{k-1} - t x)/s + (T_k - t) (k t T_{k-1} - (k-1+t^2) x) / (k s^3),   s = sin(k phi), t = cos(k phi)
# and  H' = (T_k - t) g_t,   g_t = [ (2k-1) t U_{k-2}(x) - (k+1)(k-1+t^2)/k ] / s^3 .
import sympy as sp, mpmath as mp
x, t = sp.symbols('x t')
for k in range(3, 13):
    T = lambda n: sp.chebyshevt(n, x); U = lambda n: sp.chebyshevu(n, x)
    # s^3 * H, using s^2 = 1 - t^2  (a polynomial in x and t)
    s3H = (1 - t**2) * (T(k-1) - t*x) + (T(k) - t) * (k*t*T(k-1) - (k-1+t**2)*x) / k
    s3g = (2*k-1) * t * U(k-2) - sp.Rational(k+1, k) * (k-1+t**2)
    ident = sp.expand(sp.diff(s3H, x) - (T(k) - t) * s3g)
    # values at the nodes, numerically, at a random rotation
    mp.mp.dps = 40; phi = mp.mpf('0.137') * mp.pi / k * 2; tv = mp.cos(k*phi); sv = mp.sin(k*phi)
    Hn = sp.lambdify((x, t), s3H, 'mpmath')
    err = max(abs(Hn(mp.cos(phi + 2*mp.pi*j/k), tv) / sv**3 - mp.sin(phi + 2*mp.pi*j/k)) for j in range(k))
    print(k, 'H\' = (T_k - t) g_t identically:', ident == 0, '| max |H(x_j) - y_j| =', mp.nstr(err, 3))
