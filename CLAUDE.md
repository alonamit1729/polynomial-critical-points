# polynomial-critical-points: rules for every Claude session

This repo holds the papers on polynomials with prescribed critical points ("point sets as extremal points of
polynomials" and any sequels or side notes) together with everything needed to check them: LaTeX source,
compiled PDF, programs, data, certificates, logs. It is the **only** home for that material. The website repo
`alonamit1729/affinemess-website` only *shows* it (the applet `regular-polygon-polynomials.html`, the PDF on the
Papers tab).

## Layout

- One folder per paper, named after the paper's `.tex` file: `point-sets/`. A new paper gets a new folder
  `<name>/` with `paper/<name>.tex` and `.pdf`, its programs and data, and a `README.md` that maps each result
  of the paper to the file that proves or computes it and says how to run it.
- A side note that belongs to one paper lives inside that paper's folder.
- Code shared between papers stays where it was first written, imported by relative path. Move it into a shared
  folder only when a third paper needs it, and then update every importer in the same commit.
- Add a row for every new folder to the table in the top-level `README.md`.

## Changing things

- Never change a computation silently. If a program changes, rerun what depends on it and update its logs and
  outputs in the same commit; say in the commit message what was rerun.
- A paper's PDF is rebuilt from its `.tex` in the same commit as any change to the `.tex`
  (`latexmk -pdf <name>.tex` in `paper/`); don't commit LaTeX aux files. Figures are rebuilt by the scripts in
  `paper/figures/`, run from `paper/`.
- Cross-references in the LaTeX are written out (`Lemma~\ref{...}`), not with `cleveref`: Hexagon's build
  rendered every `\cref` as "Theorem".
- `point-sets/data/regular-polygons/` is also what the website applet loads (`tools/regular-polygon-polynomials/`
  in `affinemess-website`). If it changes here, copy it there in the same piece of work, and vice versa.
- Don't commit generated files over 1 MB unless they are needed to check the paper; gzip large JSONL. Files too
  large for git go on a GitHub release **of this repository**, tagged `<paper>-<what>-v<n>`, with a
  `SHA256SUMS` file among the assets and committed in the folder. Releases are made by Alon on github.com.
- Never rewrite history or force-push: papers cite commits and tags here.
- Commit only the paths you meant to change (`git add <paths>`, never `git add -A`); fetch and rebase onto
  `origin/main` right before pushing, since several sessions may work here. Push straight to `main`.

## Links and versions

- Papers cite this repository as `https://github.com/alonamit1729/polynomial-critical-points/tree/main/<folder>`;
  when a version is submitted or posted (Hexagon, arXiv, a journal), tag it (`point-sets-v1`, …) and cite the tag
  in that version.
- Before posting a version, check that every URL in its `.tex` resolves.
