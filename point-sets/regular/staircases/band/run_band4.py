import json, sys, numpy as np, big4 as big3
thr={}
for D in (2,4,6,8,10,12): d=json.loads(open(f'thr3_{D}.txt').read()); thr[d[0]]=d[1]
D=int(sys.argv[1]); M=70
phi_start=np.pi/6 if D==2 else thr[D-2]; phi_end=thr[D]
rows=[]
if D==2:
    r=big3.members(np.pi/6,0); F,res,gm=r['c']
    rows.append(dict(phi=np.pi/6,t=0.0,deg=4,c=F.tolist(),gh=[],res=res,gm=gm,rigid=True))
for j in range(1,M+1):
    phi=phi_start-(phi_start-phi_end)*j/M
    r=big3.members(phi,D,rigid=(j==M))
    F,res,gm=r['c']
    gh=[v[0].tolist() for k,v in r.items() if k!='c']
    worst=max([res]+[v[1] for v in r.values()]); gmin=min([gm]+[v[2] for v in r.values()])
    rows.append(dict(phi=phi,t=float(np.cos(3*phi)),deg=4+D,c=F.tolist(),gh=gh,res=worst,gm=gmin,rigid=(j==M)))
json.dump(rows,open(f'band_{D}.json','w'))
print(D,'done',max(r['res'] for r in rows),min(r['gm'] for r in rows),flush=True)
