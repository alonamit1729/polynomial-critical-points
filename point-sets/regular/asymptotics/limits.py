import numpy as np, json, scipy.linalg as sla
from numpy.polynomial import legendre as Lg
from scipy.special import sici
from asym import jac, gram, top, cross
# ---- (a) square, t>0: two-sided bound  zeta/sqrt(1+zeta) <= tan(phi_a) <= zeta,  zeta = least positive zero of P'_{2a+3}
sqp = json.load(open('asym_sqp.json'))
print('square t>0:   a   degree   zeta_a        tan(phi_a)     lower bound     zeta*(4a+7)/pi')
for d, ph in sqp[:8] + sqp[-3:]:
    a = (d - 5) // 4; n = 2 * a + 3
    r = Lg.legroots(Lg.legder([0] * n + [1])); z = min(v for v in r.real if v > 1e-12)
    print(f'           {a:4d}  {d:5d}   {z:.10f}  {np.tan(ph):.10f}  {z/np.sqrt(1+z):.10f}  {z*(4*a+7)/np.pi:.8f}', 'OK' if z/np.sqrt(1+z) <= np.tan(ph) <= z else 'VIOLATED')
# ---- (b) second term: pi/phi_d - d  ->  2 + Cin(2 pi)/pi ?
Cin = np.euler_gamma + np.log(2*np.pi) - sici(2*np.pi)[1]
print('\npredicted shift 2 + Cin(2pi)/pi =', 2 + Cin/np.pi)
d = np.array([x[0] for x in sqp], float); v = np.pi / np.array([x[1] for x in sqp]) - d
for i in range(len(d) - 3, len(d) - 1):
    A = (v[i] - v[i+1]) / (1/d[i] - 1/d[i+1]); print('   Richardson from degrees', int(d[i]), int(d[i+1]), ': limit', v[i+1] - A/d[i+1])
# ---- (c) edge constants
def rich(dd, vv, shift):       # fit v = C + A/(d+shift)  on the last pairs
    out = []
    for i in range(len(dd) - 3, len(dd) - 1):
        A = (vv[i] - vv[i+1]) / (1/(dd[i]+shift) - 1/(dd[i+1]+shift)); out.append(vv[i+1] - A/(dd[i+1]+shift))
    return out
tri = json.load(open('asym_tri.json')); sqm = json.load(open('asym_sqm.json'))
dt = np.array([x[0] for x in tri], float); vt = np.array([x[1] for x in tri]) * dt**2
dm = np.array([x[0] for x in sqm], float); vm = np.array([x[1] for x in sqm]) * dm**2
Ct, Cs = rich(dt, vt, 0)[-1], rich(dm, vm, 0)[-1]
print('\ntriangle  phi_d d^2 ->', rich(dt, vt, 0), '\nsquare t<0 phi_d d^2 ->', rich(dm, vm, 0), '\nratio', Cs / Ct, ' (2/sqrt 3 =', 2/np.sqrt(3), ')')
print('c* from triangle:', Ct * 2/np.sqrt(3), '  from square:', Cs)
# third family: p of degree n on [0,1], maximize int_0^delta u(delta-u)p^2 / int_delta^1 u(u-delta)p^2 ; ratio 2 ; c = 4 n^2 delta
def model(delta, n):
    B = jac(n, 0.0, 1.0, 0, 2); N = n + 8
    return top(gram(B, 0, delta, lambda u: u*(delta-u), N), gram(B, delta, 1, lambda u: u*(u-delta), N)) - 2.0
ns = [40, 80, 160, 320]; cs = []
for n in ns:
    dl = cross(lambda x: model(x, n), 30.0/(4*n*n), 5.0/(4*n*n)); cs.append(4*n*n*dl)
print('model problem 4 n^2 delta_n:', cs, ' Richardson:', [cs[i+1] + (cs[i+1]-cs[i])*ns[i]/(ns[i+1]-ns[i]) for i in range(len(ns)-1)])
