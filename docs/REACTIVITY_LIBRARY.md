# Reactivity-ratio library

The program ships a library of terminal-model reactivity ratios with 544
determinations for 58 monomers (211 monomer pairs), each with its primary
reference:

- **Curated** (`own_curated`, ids `OWN-…`): 128 determinations for 47 monomers,
  compiled by the authors from the primary literature (DOI where available).
  It includes monomers used in our own work, such as acrylic and methacrylic
  acid, maleic anhydride, saccharin methacrylamide, AMPS, NIPAM and charged
  (meth)acrylates and methacrylamides.
- **Polymer Handbook selection** (`polymer_handbook`, ids `PH-…`, added in
  1.1.0): 416 determinations from the reactivity-ratio table of the Polymer
  Handbook (Greenley, 4th ed.) for 24 key monomers, see below. Only rows
  whose primary reference was matched to a DOI with **high** confidence are
  included; the reference and DOI are those of the original paper.

| File | Contents |
|---|---|
| `compositional_suite/data/reactivity_ratios.csv` | 128 curated + 416 Handbook rows |

Browse it under **Help → Reactivity Ratio Library** and fill r_ij with
**From library…**. Users can add their own tables in the same CSV format
(**Help → Reactivity Ratio Library → Add library file…**); these are loaded
alongside the shipped library on that computer only.

Reactivity ratios depend on temperature, solvent, pH and fitting method: pick the
determination that matches your conditions and cite its primary reference.

## Polymer Handbook selection

Key monomers: styrene, methyl methacrylate, acrylonitrile, vinyl acetate, vinyl
chloride, methyl acrylate, vinylidene chloride, methacrylic acid, n-butyl
acrylate, ethyl acrylate, butadiene, N-vinylpyrrolidone, acrylamide, maleic
anhydride, methacrylonitrile, acrylic acid, α-methylstyrene, ethylene,
2-vinylpyridine, 4-vinylpyridine, 2-hydroxyethyl methacrylate, n-butyl
methacrylate, glycidyl methacrylate and isoprene: the monomers with the most
determinations in the Handbook table, limited to widely used ones.

A Handbook row is included when its DOI was matched with high confidence, both
ratios are present and non-negative, both monomers are key monomers or already
in the curated library (at least one a key monomer), and no curated row gives
the same pair from the same paper. The Handbook prints every determination
under both monomers; one copy is kept. Where the two printed copies give
different 95 % intervals (an OCR error in one of them), the row is flagged
`ci_differs_in_mirrored_copy`. Monomer names follow the library's catalogue;
`raw_monomer_1/2` keep the Handbook spelling, `dataset_detail` the Handbook
page and reference number, and `handbook_conv_flag` the Handbook's "Conv."
column. The Handbook table gives no temperature or solvent.

Added monomers: acrylonitrile, butadiene, ethylene, glycidyl methacrylate,
isoprene, methacrylonitrile, α-methylstyrene, vinyl chloride, vinylidene
chloride, 2- and 4-vinylpyridine.

## Columns

Required: `id`, `monomer_1`, `monomer_2`, `r1`, `r2`, `usable`, `dataset`.
Optional columns are shown in the library browser when present.

| Column | Meaning |
|---|---|
| `id` | unique entry id (`OWN-0001`… curated, `PH-00001`… Handbook) |
| `monomer_1`, `abbr_1`, `monomer_2`, `abbr_2` | monomer names and abbreviations |
| `r1`, `r2` | reactivity ratios, r1 for monomer 1 |
| `r1_ci95`, `r2_ci95` | ±95 % confidence intervals, where reported |
| `temperature_C`, `solvent`, `conditions`, `method` | experimental conditions as reported |
| `model` | `terminal` (only terminal-model entries are used in simulations) |
| `usable` | `yes` if both ratios are present, non-negative and terminal-model |
| `flags` | semicolon-separated notes, e.g. `penultimate_model_fit` |
| `reference`, `doi` | primary reference and its DOI |
| `dataset` | source: `own_curated` or `polymer_handbook` |
| `handbook_conv_flag`, `dataset_detail`, `raw_monomer_1/2`, `doi_confidence` | Handbook rows: "Conv." column, page and reference number, names as printed, DOI match |

## Default entry for a pair

Lookups are orientation-aware. Usable entries are ranked: curated entries before
Handbook entries (so the Handbook only supplies defaults for pairs the curated
table does not cover, and every default of 1.0 is unchanged); within each,
unflagged first, then the narrowest reported 95 % intervals relative to r, then
the temperature closest to 60 °C, then entries with a DOI. The first is
proposed; every determination is listed in the dialog. For three or more monomers the matrix is assembled pairwise
from binary entries.
