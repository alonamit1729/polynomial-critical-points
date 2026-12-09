import json, numpy as np, glob
from compute import events as _e
def segs(d):
    # split rows into arcs between exceptional angles; within an arc, list maximal runs and find local minima that are not at a critical angle
    ev = sorted(a for t, a in d['events']); rows = [r for r in d['rows'] if r]
    out = []
    for field in ('w', 's'):
        cur = []; prev_seg = None
        def flush(cur):
            vals = [(r['a'], r.get(field)) for r in cur if r.get(field) is not None and not r['a'] in d['cr']]
            # compress into runs
            runs = []
            for a, v in vals:
                if runs and runs[-1][0] == v: runs[-1][2] = a
                else: runs.append([v, a, a])
            for i in range(1, len(runs) - 1):
                if runs[i][0] < runs[i-1][0] and runs[i][0] < runs[i+1][0]:
                    # a dip; is it the global minimum of this arc (the bottom of the staircase)? then it's normal
                    if runs[i][0] > min(r[0] for r in runs):
                        out.append((field, runs[i-1][0], runs[i][0], runs[i+1][0], round(np.degrees(runs[i][1]), 2), round(np.degrees(runs[i][2]), 2)))
        for r in rows:
            seg = sum(1 for e in ev if e < r['a'])
            if seg != prev_seg and cur: flush(cur); cur = []
            prev_seg = seg; cur.append(r)
        flush(cur)
    return out
for f in sorted(glob.glob('out_*.json')):
    d = json.load(open(f)); o = segs(d)
    if o: print(d['key'], o)
