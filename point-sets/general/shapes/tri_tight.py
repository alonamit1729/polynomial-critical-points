import sympy as sp, numpy as np
# tight condition for three points with x-order 1,2,3: gaps a=x2-x1, b=x3-x2; w1 = a^3(a+2b)/12, w2 = -b^3(b+2a)/12
X = sp.symbols('x1:4'); Y = sp.symbols('y1:4')
def F(X, Y):
    a, b = X[1]-X[0], X[2]-X[1]
    return sp.expand((Y[1]-Y[0])*b**3*(b+2*a) + (Y[2]-Y[1])*a**3*(a+2*b))
F0 = F(X, Y)
import itertools
for perm in itertools.permutations(range(3)):
    Fp = F([X[i] for i in perm], [Y[i] for i in perm])
    print(perm, 'F_perm == F' if sp.expand(Fp-F0)==0 else ('F_perm == -F' if sp.expand(Fp+F0)==0 else 'other'))
print(sp.factor(F0))
