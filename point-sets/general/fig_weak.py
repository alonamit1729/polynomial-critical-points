import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import general as G
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6,'mathtext.fontset':'cm'})
INK='#1E1810'; ACC='#B85820'; FAINT='#8A7D66'
d = json.load(open('weak_circle_5.json')); T = np.array(d['T']); rows = d['rows']
a = np.degrees([r[0] for r in rows]); typ = [r[1] for r in rows]
wk = np.array([min([v for v in r[2] if v is not None], default=np.nan) for r in rows], float)
std = np.array([r[2][0] if (r[1] == 'xxx' and r[2][0] is not None) else np.nan for r in rows], float)
zig = np.array([t == 'xxx' for t in typ])
order = [tuple(np.argsort(G.rot(T, r[0])[:, 0])) for r in rows]
fig, ax = plt.subplots(figsize=(6.6, 2.7))
for i in range(len(a) - 1):
    if order[i] != order[i+1]: ax.axvline((a[i] + a[i+1]) / 2, color=ACC, lw=0.7, ls=':')
    elif typ[i] != typ[i+1]: ax.axvline((a[i] + a[i+1]) / 2, color=FAINT, lw=0.7, ls=':')
# shade the directions in which the set is a zigzag
st = None
for i in range(len(a) + 1):
    z = zig[i] if i < len(a) else False
    if z and st is None: st = a[i]
    if not z and st is not None: ax.axvspan(st - 0.25, a[i-1] + 0.25, color='#F2EBD9', zorder=0); st = None
seg = np.r_[0, np.where([order[i] != order[i+1] or typ[i] != typ[i+1] for i in range(len(a) - 1)])[0] + 1, len(a)]
for s, e in zip(seg[:-1], seg[1:]):
    ax.step(a[s:e], wk[s:e], where='mid', color=INK, lw=1.0)
    ax.step(a[s:e], std[s:e], where='mid', color=ACC, lw=1.0, alpha=0.9, ls=(0, (3, 1.5)))
ax.plot([0], [6], 'o', ms=3.6, color=ACC, zorder=5)
ax.set_xlim(-90, 90); ax.set_ylim(5, 30); ax.set_yticks(range(6, 31, 4)); ax.set_xticks(range(-90, 91, 30))
ax.set_xlabel('rotation (degrees)', fontsize=7.5); ax.set_ylabel('least degree', fontsize=7.5); ax.tick_params(labelsize=6.5); ax.grid(axis='y', color='#ddd', lw=0.4); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('fig-weak.pdf')
print('zigzag fraction', zig.mean(), ' types seen:', sorted(set(typ)))
print('where weak < ordinary on zigzag directions:', int(np.nansum(wk[zig] < std[zig])), 'of', int(zig.sum()))
