import sympy as sp, json, math
x,s=sp.symbols('x s',positive=True)
SUB={3:sp.sqrt(3),4:sp.sqrt(2),6:sp.Integer(1)}
SEXACT={3:r"\sqrt3",4:r"\sqrt2",5:r"\sqrt{\tfrac{5-\sqrt5}{2}}",6:"1",7:r"2\sin\tfrac{\pi}{7}",
        8:r"\sqrt{2-\sqrt2}",9:r"2\sin\tfrac{\pi}{9}",10:r"\tfrac{\sqrt5-1}{2}",11:r"2\sin\tfrac{\pi}{11}"}
SVAL={3:sp.sqrt(3),4:sp.sqrt(2),5:sp.sqrt((5-sp.sqrt(5))/2),6:sp.Integer(1),8:sp.sqrt(2-sp.sqrt(2)),10:(sp.sqrt(5)-1)/2}
def frac(q):
    q=sp.Rational(q); 
    if q.q==1: return str(q.p)
    return r"\tfrac{%d}{%d}"%(q.p,q.q)
def coefTex(q,first):
    q=sp.Rational(q); sg='-' if q<0 else ('' if first else '+'); q=abs(q)
    return sg+('' if q==1 else frac(q))
AEX={5:r"32(3-\sqrt5)\sqrt{\tfrac{5-\sqrt5}{2}}",8:r"448\,(17-12\sqrt2)",10:r"\tfrac{1152}{5}\,(123-55\sqrt5)"}
out={}
for n in range(4,13):
    k=n-1
    for mode in ('unit','side'):
        if mode=='unit': arg='x'; sym=None
        elif k in SUB:
            sv=SUB[k]; arg=('x' if sv==1 else sp.latex(sv)+r"\,x"); sym=sv
        else: arg=r"s x"; sym=s
        # derivative
        cd=sp.Rational(n*(n-2),n-1)
        dtex=r"P'(x)="+frac(cd)+r"\,T_{%d}(%s)"%(k,arg)
        # P = 1/(2(n-1) s) [ (n-2)T_n(sx) - n T_{n-2}(sx) ]
        g=math.gcd(n-2,n); A=(n-2)//g; B=n//g; D=2*(n-1)//g
        if mode=='unit' or sym==1: den=str(D)
        elif sym==s: den=r"%d\,s"%D
        else: den=r"%d%s"%(D,sp.latex(sym))
        inner=(r"%s T_{%d}(%s)"%(A if A!=1 else '',n,arg))+(r" - %s T_{%d}(%s)"%(B if B!=1 else '',n-2,arg))
        ptex=r"P(x)=\frac{1}{%s}\Big[%s\Big]"%(den,inner)
        # expanded
        S= sp.Integer(1) if mode=='unit' else (sym)
        P=sp.expand(((n-2)*sp.chebyshevt(n,S*x)-n*sp.chebyshevt(n-2,S*x))/(2*(n-1)*S))
        poly=sp.Poly(P,x)
        terms=[]
        for (m,),c in sorted(poly.terms(),reverse=True):
            c=sp.nsimplify(sp.radsimp(c)) if sym!=s else c
            if sym==s:
                r,pw=c.as_coeff_exponent(s); r=sp.Rational(r); pw=int(pw)
                ct=(coefTex(r,not terms)+(r"\,s^{%d}"%pw if pw>1 else (r"\,s" if pw==1 else ''))) if pw>=0 else (('-' if r<0 else ('' if not terms else '+'))+r"\frac{%s}{%s}"%(abs(r).p,str(abs(r).q)+r"\,s"))
            else:
                c=sp.simplify(c)
                if c.is_Rational: ct=coefTex(c,not terms)
                else:
                    r,rest=c.as_coeff_Mul(); r=sp.Rational(r)
                    ct=(('-' if r<0 else ('' if not terms else '+'))+(r'\tfrac{%s%s}{%d}'%('' if abs(r).p==1 else abs(r).p,sp.latex(rest),abs(r).q) if abs(r).q!=1 else ('' if abs(r)==1 else str(abs(r).p))+sp.latex(rest)))
            xt= 'x' if m==1 else ('' if m==0 else 'x^{%d}'%m)
            if ct in ('','+','-') and m==0: ct+='1'
            terms.append(ct+(r"\," if ct and ct[-1] not in '+-' and xt else '')+xt)
        etex="P(x)="+" ".join(terms)
        # leading coefficient
        lead=sp.Rational((n-2)*2**(n-2),n-1)
        if mode=='unit': a=lead; atex=frac(a); aval=float(a)
        else:
            sv=SVAL.get(k)
            aval=float(lead*(2*sp.sin(sp.pi/k))**k)
            if k in AEX: atex=AEX[k]
            elif sv is not None:
                av=sp.nsimplify(sp.radsimp(sp.expand(lead*sv**k)))
                atex=sp.latex(av)
            else:
                atex=frac(lead)+r"\,s^{%d}"%k
            # check
        R=1.0 if mode=='unit' else 1/(2*math.sin(math.pi/k))
        side=2*math.sin(math.pi/k) if mode=='unit' else 1.0
        out[f"{n}{mode[0]}"]=dict(d=dtex,p=ptex,e=etex,a=atex,aval=aval,
            s=(None if mode=='unit' or k in SUB else r"s=2\sin\tfrac{\pi}{%d}"%k+(r"="+SEXACT[k] if k in (5,8,10) else '')+r"\approx %.6f"%(2*math.sin(math.pi/k))),
            R=R,side=side)
        # numeric verify expanded & lead
        f=sp.lambdify(x,P.subs(s,2*sp.sin(sp.pi/k)))
        assert abs(float(sp.Poly(P.subs(s,2*sp.sin(sp.pi/k)),x).LC())-aval)<1e-9*max(1,aval),(n,mode)
json.dump(out,open('data.json','w'),indent=0)
for kk in ['4u','4s','6s','8s','11s','12s','9s']: print(kk,out[kk])
