import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6,'mathtext.fontset':'cm'})
INK='#1E1810'; ACC='#B85820'; FAINT='#8A7D66'
panels = [('pentagon', 5, 'gen_5p.json', 0.0), ('heptagon', 7, 'gen_7p.json', 0.0), ('hexagon, $t>0$', 6, 'gen_6p.json', 0.0), ('hexagon, $t<0$', 6, 'gen_6m.json', np.pi/6)]
fig, axs = plt.subplots(2, 2, figsize=(6.6, 3.7))
for ax, (name, k, f, deg_end) in zip(axs.ravel(), panels):
    rows = json.load(open(f)); c = np.pi/(2*k); start = abs(c - deg_end)
    dist = lambda ph: abs(ph - deg_end)
    rows = [(k + 1 + D, dist(ph)) for D, t, ph in rows if abs(t) > 0.01]
    prev = start; ds = []; gs = []
    for d, x in rows:
        ds.append(d); gs.append(np.degrees(prev - x)); prev = x
    gs = np.array(gs); col = [ACC if g > 0.25 else INK for g in gs]
    ax.bar(ds, np.maximum(gs, 0), width=1.3, color=col, lw=0)
    for d, g in zip(ds, gs):
        if g < 1e-5: ax.plot([d], [0], marker='o', ms=2.6, mfc='white', mec=INK, mew=0.6, clip_on=False, zorder=5)
    ax.set_yscale('symlog', linthresh=0.01); ax.set_ylim(0, 12); ax.set_yticks([0, 0.01, 0.1, 1, 10]); ax.set_yticklabels(['0', '0.01', '0.1', '1', '10'])
    ax.set_title(name, fontsize=8.5); ax.set_xlabel('degree', fontsize=7.5); ax.set_ylabel('rotation gained (degrees)', fontsize=7)
    ax.tick_params(labelsize=6.5); ax.set_xticks(ds[::2] if len(ds) > 10 else ds); ax.grid(axis='y', color='#ddd', lw=0.4); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('fig-gains.pdf')
