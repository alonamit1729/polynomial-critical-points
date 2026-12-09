# Point sets as extremal points of polynomials

Alon Amit, Claude Fable 5.2, Claude Opus 5.5. *Hexagon* [2612.00385](https://hexagonmath.org/2612.00385), December 2026 (v2);
the code for that version is tag [`point-sets-v1`](https://github.com/alonamit1729/polynomial-critical-points/releases/tag/point-sets-v1).

- Paper: [`paper/point-sets.pdf`](paper/point-sets.pdf), source `paper/point-sets.tex` plus `paper/sec-*.tex`
  (build with `latexmk -pdf point-sets.tex` in `paper/`).
- Interactive companion: <https://affinemess.com/regular-polygon-polynomials.html>.
- [`superseded/`](superseded/) holds the earlier paper on regular polygons alone, which this one replaces.

## Setup

Python 3.13 with the packages in `requirements.txt` (`pip install -r requirements.txt`). Every script is run
from its own folder (`cd regular/exact && python3 closed_form.py`); the figure scripts are run from `paper/`
(`cd paper && python3 figures/figs2.py`) and write the figure PDFs there. Scripts marked *fast* finish in
seconds to a minute; the semidefinite runs (*slow*) take minutes to hours and wrote the `.json` and `.log`
files next to them, so their results can be read without rerunning them.

## Results and the files behind them

Results are named by their LaTeX labels (`thm:...`, `obs:...`), which stay fixed when numbering changes.

### Part I: general point sets

| Result | Files | |
|---|---|---|
| Tight triangles: the tightness condition is one polynomial in the coordinates (Theorem `thm:triangles`) | `general/shapes/tri_tight.py` | fast, exact |
| Every triangle has exactly 3 tight orientations: per-arc monotonicity check, and exact root counts on random triangles | `general/shapes/arcproof_check.py`, `general/shapes/counts.py` … `counts5.py`, `disc.py`, `harm.py`, `hpos.py` | exact root counting |
| Every parallelogram has exactly 4 tight orientations (Theorem `thm:parallelograms`) | `general/shapes/para.py` | fast, exact |
| Realizability, weak realizations, the general solver used throughout Part I | `general/general.py`, `general/weak.py`, `general/asym.py` (Jacobi bases, Gram matrices) | library |
| Staircases of general sets (Figure `fig-general`) | `general/stair.py` → `general/stair_*.json`, `general/fig_general.py` | slow |
| Realizability need not be monotone (Figure `fig-weak`) | `general/weak4.py` → `general/weak_circle_5.json`, `general/fig_weak.py` | slow |
| Regular polygons, realizability (Observation `obs:weakpoly`) | `general/weak3.py` → `general/weak_poly_{4,5,6}.json` (+ logs), `general/weak2.py` | slow |
| Logarithmic growth at height alignments (Observation `obs:green`) | `general/loglaw.py` | 120-digit arithmetic |
| A dip in the realizable staircase of a kite (Example `ex:kite`) | `general/kite_exact.py` | fast, rational arithmetic |
| Monotonicity of `d_s` along strongly realizable arcs, 17 shapes; both staircases of a random 5-point set (Figure `fig-both`) | `general/shapes/shapes.py`, `compute.py` → `out_*.json`, `dips.py`, `dipzoom.py`; figure `paper/figures/fig_both.py` | slow |
| Sizes of the jumps at tight orientations (Observation `obs:jumps`) | `general/shapes/jumps.py` → `jumps_*.json`, `windows.py` | slow |
| Central symmetry: steps of four for a parallelogram (Section `sec:symmetry`, the check after Theorem `thm:par4`) | `general/tests3.py` | slow |
| First jump: the rotation derivative and the end-flat hypothesis (Section `sec:firstjump`) | `general/tests4.py`, `general/tests2.py` | |

### Part II: regular polygons

| Result | Files | |
|---|---|---|
| The candidate of degree `2k-1` in closed form (Theorem `thm:closed`) | `regular/exact/closed_form.py` | fast, checks `k ≤ 12` symbolically |
| First steps: triangle `(15-√97)/8`, square `-3/5` (Theorem `thm:near0`) and the first crossovers for `k ≤ 12` | `regular/exact/tri_inv.py`, `sq.py`, `sqplus.py`, `exact.py`, `verify_exact.py`, `first.py`; even `k`, `t > 0`: `evenplus.py` | fast, exact |
| Exact formulas shown in the applet's centred view | `regular/exact/applet_exact.py` | fast |
| Hexagon: 13 to 17 skipping 15 (Proposition `prop:hex`) | `regular/hexagon/hex13.py`, `hex15.py` | fast |
| Hexagon sliver: certificates in 50-digit arithmetic (Section `sec:staircases`, Appendix) | `regular/hexagon/certify_sliver.py` | slow |
| Hexagon long-range patterns (Observation `obs:hex`) | `regular/hexagon/hexab.py` → `hexab_6{m,p}.json`, logs; `regular/staircases/sdp/gen_6{m,p}.json` | slow |
| Staircases and ends of steps (Figure `fig-staircases`, Table `tab:crossovers`) | `regular/staircases/band/` (pipeline `gn.py`, `big*.py`, `run_band*.py`, `gband.py`, `polish.py`, `assemble.py`; outputs `band*.json`, `thr*.txt`, logs) → `data/regular-polygons/data-{3,4,5,6}.json`; figure `paper/figures/figs2.py` | slow |
| Step ends are open: at each crossover the lower-degree limit has extra flat points, and the next degree (skipping a degree where Part II says so) realizes the polygon there; the square at `t = -3/5` exactly in degree 9 | `regular/staircases/band/step_ends.py` → fields `flat` and `nx` of the step-end rows in `data/regular-polygons/data-k.json`, log `step_ends.log` | slow (a few minutes) |
| Gains per two degrees (Figure `fig-gains`) | `regular/staircases/sdp/gen.py` → `gen_*.json` (+ logs), `fig_gains.py` | slow |
| Envelopes of the families (Figure `fig-envelopes`) and stiff segments (Observation `obs:stiff`) | `regular/staircases/band/env.py` → `data/regular-polygons/env-{3,4,5,6}.json`; `stiff.py`, `truerange.py`; figure `paper/figures/figs.py` | slow |
| Asymptotics: crossovers to degree 805 by the eigenvalue formulation (Theorem `thm:pi`, Observations "Second term", `obs:edge`) | `regular/asymptotics/asym.py` → `asym_{tri,sqp,sqm}.json`, `tri.log`, `sqp.log`, `sqm.log`; the eigenvalue route for triangle and square `two.py`; bounds and limits `limits.py`; SDP cross-check `regular/staircases/sdp/chk.py` | slow / fast |
| Interior ties: the band-limited model (Proposition `prop:interior`, Conjecture `conj:interior`) | `regular/asymptotics/bulk.py` | |
| Figures `fig-chebyshev`, `fig-square` | `paper/figures/figs.py` | fast |

`asym.py` (Jacobi bases and Gram matrices) is copied into each folder that imports it, so every folder runs on
its own; the copies are identical.

## Data

`data/regular-polygons/` holds the computed staircases and families (`data-k.json`) and the family envelopes
(`env-k.json`) for `k = 3, …, 6`. The website applet loads the same files from
`affinemess-website/tools/regular-polygon-polynomials/`; keep the two copies identical.
