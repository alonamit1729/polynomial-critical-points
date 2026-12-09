import numpy as np
rng=np.random.default_rng(7)
def tri_roots(P,N=200000):
    al=np.linspace(0,np.pi,N,endpoint=False)
    out=[]
    for mid in range(3):
        o=[j for j in range(3) if j!=mid]
        c,s=np.cos(al),np.sin(al)
        X=np.array([c*P[j,0]-s*P[j,1] for j in range(3)]); Y=np.array([s*P[j,0]+c*P[j,1] for j in range(3)])
        lo=np.where(X[o[0]]<X[o[1]],o[0],o[1]); hi=np.where(X[o[0]]<X[o[1]],o[1],o[0])
        idx=np.arange(N)
        xl,xm,xh=X[lo,idx],X[mid],X[hi,idx]; yl,ym,yh=Y[lo,idx],Y[mid],Y[hi,idx]
        ok=(xl<xm)&(xm<xh)
        a,b=xm-xl,xh-xm
        F=(ym-yl)*b**3*(b+2*a)+(yh-ym)*a**3*(a+2*b)
        F=np.where(ok,np.sign(F),0)
        ch=np.sum((F[:-1]*F[1:])<0)
        out.append(int(ch))
    return out
bad=0
for t in range(300):
    P=rng.normal(size=(3,2))
    r=tri_roots(P,40000)
    if r!=[1,1,1]: bad+=1; print(r)
print("triangles with per-arc counts != [1,1,1]:",bad)
# parallelogram: count solutions of tau = calG(sigma)
def G(s): return (5*s*s-1)/(s**3*(5-s*s))
bad=0
for t in range(300):
    A=rng.normal(size=2); B=rng.normal(size=2)
    al=np.linspace(0,np.pi,400000,endpoint=False); c,s=np.cos(al),np.sin(al)
    xa,ya=c*A[0]-s*A[1],s*A[0]+c*A[1]; xb,yb=c*B[0]-s*B[1],s*B[0]+c*B[1]
    sig=xa/xb
    # f = y_A*Omega(x_B) - y_B*Omega(x_A) style: use F=yA*den - yB*num in polynomial form
    # |sig|<1: tau=G(sig) <=> yB*sig^3(5-sig^2) - yA(5sig^2-1)=0 (times xb^5 scaling)
    Fin = yb*xa**3*(5*xb**2-xa**2) - ya*xb**3*(5*xa**2-xb**2)
    # symmetric in swapping (A,B) up to sign -> same formula covers |sig|>1
    sg=np.sign(Fin); ch=np.sum(sg[:-1]*sg[1:]<0)+(sg[-1]*sg[0]<0)  # F odd degree 6? check wrap
    print if False else None
    if ch!=4: bad+=1; print(ch)
print("parallelograms with count != 4:",bad)
