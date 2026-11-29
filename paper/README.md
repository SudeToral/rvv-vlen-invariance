# Report source

- `main.tex`: IEEEtran conference source (6 pages); the bibliography is inline. `main.pdf` is the built report.
- `fig0-teaser.tex`, `fig1-lanes.tex`, `fig3-tiles-schedule.tex`: TikZ figures included with `\input`.
- `instructions-per-mac.pdf`: Fig. 4, plotted from `data/prompt_instr_per_mac.csv`.
- `data/`: CSV data behind the figures and tables. `teaser.csv` is produced by
  `kernel-study/determinism/teaser_data.py` from `kernel-study/evidence/teaser-q14-2026-11-12/`; the other CSVs name
  their evidence in a `source` column or come from the folders listed in the top-level README.

Build: `pdflatex main.tex` twice, or `tectonic main.tex`, or upload the folder to Overleaf.
