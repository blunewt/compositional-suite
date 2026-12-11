# Changelog

## 1.1.0 — unreleased

Batch Simulator
- Scan any parameter: the feed (as before), one reactivity ratio, the DP or
  conversion of a block, the target Đ or Ctr, with linear or logarithmic
  spacing. In target-Đ mode Ctr is solved for every point when the scan
  changes block 1. Chain files and the summary record the scanned value.
- New *Descriptors vs scan* tab: κ*, U and ⟨L⟩ against the scanned value and
  the path through (κ*, U). *Add scan to 3D Descriptor Space* loads every
  point as one group.
- Dispersity is set as in the Simulator: a target Đ (now the default; Ctr is
  solved for block 1), a chain transfer constant, or ideal exchange. Batch
  recipes save the mode; 1.0 recipes open in Ctr mode as before.
- Batches run in the background; the Run button becomes *Cancel Batch*
  (points already running on other cores finish and are kept).
- Every scan point reports composition, DPn, Đ, κ*, U, ⟨L⟩ and, for two
  monomers, the best-matching structural-deviation target with ⟨SD⟩ and the
  shares of excellent and poor chains. They appear in a *Summary* table and in
  `batch_summary.csv` (with the batch recipe in `batch_summary.meta.json`).
- The batch plot shows the instantaneous incorporation over 2 % conversion
  windows, coloured by scan point with a labelled colour bar. It previously
  interpolated per-step values that jumped between 0 and 1.
- *Export plot data (Excel)* names every scan point and its scanned value
  and exports the plotted windows, the per-step occurrence and the summary on
  separate sheets (all points of a non-feed scan were labelled with the same feed).
- Parallel workers are started with "spawn" on every platform (forking the
  multi-threaded GUI on Linux could deadlock).

Reactivity-ratio library
- 416 determinations from the Polymer Handbook table added for 24 key monomers
  (styrene, MMA, acrylonitrile, vinyl acetate, vinyl chloride, butadiene, ...),
  only rows whose primary reference has a high-confidence DOI: 544 entries for
  58 monomers and 211 pairs (was 128, 47 and 68). New monomers include
  acrylonitrile, butadiene, isoprene, vinyl chloride and vinylidene chloride.
- Curated entries rank before Handbook entries, so the default for every pair
  of 1.0 is unchanged. Selection rules: docs/REACTIVITY_LIBRARY.md.

RAFT agents
- *From RAFT agent…* (Simulator, Chain Transfer) fills the per-monomer Ctr from
  48 published transfer constants of 29 RAFT agents (Moad, Rizzardo and Thang,
  Polymer 2008, Tables 9, 14 and 21, with the primary reference of each). The
  entries used are recorded as `ctr_sources` in recipes and dataset provenance.
  See docs/RAFT_AGENTS.md.

Simulator and Analysis
- *Also keep at conv. (%)*: one run also yields the ensembles at earlier
  conversions (e.g. 50, 70, 90 %), each the same recipe stopped there. They are
  logged with DPn, Đ, κ*, U and ⟨L⟩ and added to the 3D Descriptor Space next to
  the final ensemble. Recipes store them per block (`snapshots`), and the
  command line writes `chains_block<b>_at<x>pct.csv`. Seeded runs are unchanged.
- New *Composition along chain* panel (selectable; the previous absolute-position
  density is still available): the fraction of each monomer against normalised
  chain position, for any number of monomers.
- The Analysis tab shows a composition heatmap along the chain for three or
  more monomers, where the mirrored density plot has no room.
- After block 1 in target-Đ mode the log reports the simulated Đ next to the
  target and flags differences above 0.02 (the dispersity law is approximate for
  short chains at low conversion).

Fixes
- Monomer occurrence counted the start of the run twice, so its first point
  was zero; each step's occurrence is now paired with the conversion reached
  at the end of that step.
- *Analysis → Export Data (CSV)* writes the sequences with the provenance
  header and `.meta.json` sidecar of the analysed ensemble.
- Labels with "&" showed an underscore; two Matplotlib warnings removed; an
  unused λ-era plotting function removed.

Packaging
- `pyproject.toml` declares the licence as an SPDX expression
  (`license = "MIT"`, `license-files = ["LICENSE"]`, PEP 639) instead of the
  table form and licence classifier, which setuptools stops supporting in
  2027. Building from source now needs setuptools 77 or later (pip fetches it
  automatically).
- The data folder is declared as a package, so setuptools includes the data
  tables deliberately instead of warning about them.
- LICENSE names version 1.1.0 in the DTU notice; a test keeps LICENSE and
  README in step with `__version__`.
- The Windows and macOS builds bundle the shared Cython helpers of pandas and
  scipy (`_cyutility`), without which a local build crashed at start-up, and
  the Windows build now runs a recipe through the finished `.exe` before it is
  attached to a release (the macOS build already did).

Documentation
- Citing: the README and *Help → How to Cite* ask users to cite the software
  and the version they used (each release archived on Zenodo with a DOI)
  instead of a paper in preparation. The program's citation uses the title in
  CITATION.cff, so it matches the Zenodo record, and its BibTeX separates the
  authors with "and" as BibTeX requires; a test keeps the two in step.
- CITATION.cff has an abstract and keywords; the library documentation gives
  the correct number of monomer pairs (68).

## 1.0.0 — first public release

Simulation
- Kinetic Monte Carlo simulation of ideal living (RAFT-type) copolymerization
  in the terminal model, for any number of monomers (2–8 in the interface).
- Multi-block synthesis with exact degree-of-polymerization stoichiometry and
  optional removal of leftover monomer between blocks.
- Dispersity set by a target value (default) or a chain transfer constant
  C_tr; C_tr is obtained analytically from the target dispersity.
- Recipes (JSON/YAML) and a headless command-line runner for scripted and
  cluster use; fixed seeds make runs reproducible.

Reactivity ratios
- Built-in curated library of 128 reactivity-ratio determinations (47
  monomers) from the primary literature; a default entry is proposed per
  monomer pair and every entry can be chosen in the library browser. Local
  tables can be added.

Analysis
- Composition, chain-length distribution, M_n and Đ; consumption and drift
  plots; positional monomer density; sequence heat maps.
- Sequence descriptors κ* (neighbour correlation), U (order) and ⟨L⟩ (mean
  run length), comparable across numbers of monomers (docs/DESCRIPTORS.md).
- Structural deviation against gradient, block–gradient, block–gradient–block
  and diblock targets after Conka et al.; cone of heterogeneity (two-monomer
  systems).
- 3D Descriptor Space tab: every simulated block is added automatically;
  ensembles can be renamed, regrouped and exported together (ZIP).
- Batch Simulator for parameter sweeps, run in parallel.

Exports and reproducibility
- Chain CSV files with a provenance header and JSON sidecar; SVG figures with
  embedded metadata; interactive 3D HTML (optional plotly).

Installation
- DTU copyright notice in the LICENSE, the README, the About dialog and the
  Windows executable's file properties (with product name and version).
- The Windows executable reports start-up errors in a message box and in
  `%LOCALAPPDATA%\CompositionalSuite\crash.log` instead of failing silently.
- The Windows icon file uses the classic layout (bitmap frames below 256 px,
  PNG at 256 px); the build log reports whether the icon was embedded.
- Program icon and logo: window and taskbar icon, icons embedded in the Windows
  executable and the macOS app, logo in the README.
- A standalone Windows executable and a macOS application (Apple silicon),
  built by the CI workflow and attached to each release;
  run from a checkout with `pip install -r requirements.txt`; pip install.
