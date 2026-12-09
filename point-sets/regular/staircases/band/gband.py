import json, sys, numpy as np, gn
# usage: gband.py n side D phi_start phi_end out.json [M]
n=int(sys.argv[1]); side=sys.argv[2]; D=int(sys.argv[3]); a=float(sys.argv[4]); b=float(sys.argv[5]); out=sys.argv[6]
M=int(sys.argv[7]) if len(sys.argv)>7 else 60
rows=[]
for j in range(1,M+1):
    phi=a+(b-a)*j/M; rigid=(j==M)
    try: r=gn.members(phi,n,D,rigid=rigid)
    except Exception as ex: print('fail',j,ex,flush=True); continue
    rows.append(dict(phi=phi,t=float(np.cos(n*phi)),deg=n+1+D,rigid=rigid,c=r['c'].tolist(),gh=[v.tolist() for k,v in r.items() if k!='c']))
json.dump(rows,open(out,'w')); print('done',out,len(rows),flush=True)
