import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6,'mathtext.fontset':'cm'})
INK='#1E1810'; ACC='#B85820'; FAINT='#8A7D66'
files = ['stair_4_1_2.0.json', 'stair_5_1_2.0.json', 'stair_6_1_2.0.json']
fig, axs = plt.subplots(2, 3, figsize=(6.6, 3.9), gridspec_kw={'height_ratios': [1, 1.25]})
for c, f in enumerate(files):
    d = json.load(open(f)); T = np.array(d['T']); T = T[np.argsort(T[:, 0])]; k = len(T); ax = axs[0, c]
    om = np.poly(T[:, 0]); Om = np.polyint(om); sc = (T[1, 1] - T[0, 1]) / (np.polyval(Om, T[1, 0]) - np.polyval(Om, T[0, 0]))
    xx = np.linspace(T[0, 0] - 0.12, T[-1, 0] + 0.12, 400); yy = T[0, 1] + sc * (np.polyval(Om, xx) - np.polyval(Om, T[0, 0]))
    ax.plot(xx, yy, color=FAINT, lw=0.8); ax.plot(T[:, 0], T[:, 1], 'o', ms=3.6, color=ACC, zorder=5)
    ax.set_ylim(T[:, 1].min() - 0.5, T[:, 1].max() + 0.5); ax.set_aspect('equal', adjustable='datalim'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'{k} points, degree {k+1}', fontsize=8.5)
    ax = axs[1, c]; rows = [(np.degrees(a), v) for a, v in d['rows'] if v and v > 0]
    a = np.array([r[0] for r in rows]); v = np.array([r[1] for r in rows]); m = np.abs(a) > 1e-9
    for side in (a < -1e-9, a > 1e-9): ax.step(a[side], v[side], where='mid', color=INK, lw=1.0)
    ax.plot([0], [k + 1], 'o', ms=3.6, color=ACC, zorder=5)
    for end, lab in ((d['end_minus'], 'left'), (d['end_plus'], 'right')):
        ax.axvline(np.degrees(end[0]), color=FAINT, lw=0.7, ls=':'); 
        ax.text(np.degrees(end[0]), 31.2, end[1].replace('vertical', 'collision').replace('horizontal', 'alignment'), fontsize=6.2, color=FAINT, ha='left' if lab == 'left' else 'right', va='bottom')
    ax.set_ylim(k - 1, 31); ax.set_yticks(range(k + 1, 31, 4)); ax.grid(axis='y', color='#ddd', lw=0.4); ax.set_axisbelow(True)
    ax.set_xlabel('rotation (degrees)', fontsize=7.5); ax.tick_params(labelsize=6.5)
    if c == 0: ax.set_ylabel('least degree', fontsize=7.5)
fig.tight_layout(); fig.savefig('fig-general.pdf')
