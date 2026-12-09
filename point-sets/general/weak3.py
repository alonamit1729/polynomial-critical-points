import numpy as np, weak, json, sys
k = int(sys.argv[1]); ts = np.r_[-np.linspace(0.97, 0.02, 60), np.linspace(0.02, 0.97, 60)]; out = []
for t in ts:
    th = np.arccos(t)/k + 2*np.pi*np.arange(k)/k; r = weak.weak_degree(np.c_[np.cos(th), np.sin(th)], 22)
    out.append([float(t)] + [None if not np.isfinite(r[key]) else int(r[key]) for key in ((1,1),(2,1),(1,2),(2,2))]); print(out[-1], flush=True)
json.dump(out, open(f'weak_poly_{k}.json', 'w'))
