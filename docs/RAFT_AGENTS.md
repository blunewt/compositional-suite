# Chain transfer constants of RAFT agents

**Simulator → Chain Transfer (Ctr) → From RAFT agent…** fills the
per-monomer chain transfer constants from published values, so you can pick an
agent instead of typing a number.

| File | Contents |
|---|---|
| `compositional_suite/data/raft_ctr.csv` | 48 values for 29 agents (dithioesters, trithiocarbonates, xanthates, dithiocarbamates) with styrene, MMA, MA, n-BA, t-BA, dodecyl acrylate and vinyl acetate |

## Source

The transfer-constant tables of G. Moad, E. Rizzardo and S. H. Thang,
*Radical addition–fragmentation chemistry in polymer synthesis*, Polymer 2008,
49, 1079–1131: Table 9 (dithioesters), Table 14 (trithiocarbonates) and
Table 21 (dithiocarbamates and xanthates). Every row keeps the **primary
reference** cited there (column `reference`); cite that paper in published
work. The 2012 chapter by the same authors (Polymer Science: A Comprehensive
Reference, 3.07, Table 10) repeats the dithioester values without changes.

## What the numbers mean

A RAFT agent's transfer constant is Ctr = k_tr/k_p. It depends on the
propagating radical, so each row is one agent with one monomer, and the
program's Ctr_i (chain ends terminated in monomer i) is taken from the agent's
row for monomer i.

| Column | Meaning |
|---|---|
| `ctr_app` | apparent transfer constant of the initial agent, as published |
| `ctr`, `ctr_reverse` | main-equilibrium Ctr and C−tr where reported (macro-RAFT agents, or estimated by kinetic simulation) |
| `basis` | how the value was obtained: apparent; macro-RAFT agent; from k_add, φ and k_p; kinetic simulation (actual values may be higher) |
| `temperature_C`, `note` | conditions and the review's footnotes |

The value applied is `ctr` where reported, else `ctr_app`: the engine uses one
exchange constant for every chain end throughout, which is the main
equilibrium. `~`, `>`, `≥` and `<` mark approximate values and bounds; the
number itself is applied and the qualifier is shown. Values below the input's
minimum (0.01) are applied as 0.01 and logged.

When the monomers were named with **From library…**, the dialog proposes the
agent with the best data for all of them (a main-equilibrium Ctr before an
apparent one, an exact value before a bound, the temperature nearest 60 °C)
and the matching row for each monomer. Any row can be chosen instead, or a
monomer left at its current value.

Choosing an agent switches off target-Đ and ideal-exchange mode. The entries
used are recorded as `ctr_sources` (e.g. `{"1": "RAFT-015"}`) in recipes and
in the provenance of exported datasets, as long as the values are not edited
by hand.

## Limits

- Measured at the stated temperature, mostly in homopolymerization; a Ctr
  changes with temperature, solvent and the penultimate unit. Treat the values
  as indicative.
- Data exist for few agent–monomer pairs; there are none, for example, for
  acrylic acid or acrylamides.

## Why conventional transfer constants are not included

Transfer constants of solvents, thiols, alcohols, cobalt catalytic chain
transfer agents and of transfer to polymer describe **irreversible** transfer:
the chain that transfers is terminated and a new one starts. Compositional
Suite simulates ideal living (RAFT) polymerization without dead chains, and
its Ctr is the constant of reversible, degenerative exchange. Entering a
conventional constant there would describe a polymerization the program does
not model.
