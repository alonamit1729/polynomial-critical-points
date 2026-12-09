# Is there any t > tau_13 at which degree 15 realizes the hexagon?  Blocking argument:
#  degree <= 15:  s^3 G = G0 + b0*K1 + b1*K(y),  K(y) = y*(K1 + 2W),  leading coeff of K(y) is 480 > 0, so b1 <= 0.
#  At a root y* of K1:  s^3 G(y*) = G0(y*) + 2*b1*y* W(y*).   If G0(y*) > 0 and W(y*) < 0 this is > 0: no realization.
import mpmath as mp
mp.mp.dps = 40
W  = lambda y, t: 32*y**3 - 48*y**2 + 18*y - 1 - t
K1 = lambda y, t: 416*y**3 - 432*y**2 + 90*y - 1 - t
G0 = lambda y, t: 11*t*(16*y**2 - 12*y + 1) - mp.mpf(7)/6*(5 + t*t)
ystar = lambda t: max(r.real for r in mp.polyroots([416, -432, 90, -1 - t], maxsteps=200, extraprec=80) if abs(r.imag) < 1e-25)
# exact crossover: G0(y*(t), t) = 0
tau = mp.findroot(lambda t: G0(ystar(t), t), 0.4958832)
print('tau_13 =', mp.nstr(tau, 20), '  y* =', mp.nstr(ystar(tau), 15))
# resultant: tau_13 as an algebraic number
import sympy as sp
y, t = sp.symbols('y t')
res = sp.factor(sp.resultant(416*y**3 - 432*y**2 + 90*y - 1 - t, 6*(11*t*(16*y**2 - 12*y + 1)) - 7*(5 + t**2), y))
print('resultant in t:', res)
for f, _ in sp.factor_list(res)[1]:
    rts = [r for r in sp.Poly(f, t).nroots(n=25) if abs(sp.im(r)) < 1e-20 and 0 < sp.re(r) < 1]
    print('   factor degree', sp.Poly(f, t).degree(), ' roots in (0,1):', [sp.N(r, 18) for r in rts])
bad = []
N = 4000
for i in range(1, N):
    tv = tau + (1 - tau) * mp.mpf(i) / N; ys = ystar(tv)
    if not (G0(ys, tv) > 0 and W(ys, tv) < 0): bad.append(float(tv))
print('t in (tau_13, 1) sampled at', N - 1, 'points; points where the blocking condition fails:', len(bad))
tv = tau + mp.mpf('1e-12'); ys = ystar(tv); print('just above tau: G0(y*) =', mp.nstr(G0(ys, tv), 5), ' W(y*) =', mp.nstr(W(ys, tv), 8))
print('d/dt of G0(y*(t),t) at tau:', mp.nstr(mp.diff(lambda s: G0(ystar(s), s), tau), 8))
