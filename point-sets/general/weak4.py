import numpy as np, weak, general as G, stair, json
T = stair.make(5, 1, 2.0)
# exceptional angles in (-90, 90]: a pair vertical, or a pair level (only x-neighbours matter for "level", checked on the fly)
ev = []
for i in range(5):
    for j in range(i):
        d = T[i] - T[j]; psi = np.arctan2(d[1], d[0]); ev.append(('vertical', (np.pi/2 - psi + np.pi/2) % np.pi - np.pi/2)); ev.append(('level', (-psi + np.pi/2) % np.pi - np.pi/2))
al = np.radians(np.linspace(-89.75, 89.75, 360)); rows = []
for a in al:
    R = G.rot(T, a); mid = weak.types(R); r = weak.weak_degree(R, 18)
    vals = [None if not np.isfinite(v) else int(v) for v in (r[(1,1)], r[(2,1)], r[(1,2)], r[(2,2)])]
    rows.append([float(a), ''.join('x' if m == 1 else 'i' for m in mid), vals]); print(rows[-1], flush=True)
json.dump({'T': T.tolist(), 'events': ev, 'rows': rows}, open('weak_circle_5.json', 'w'))
