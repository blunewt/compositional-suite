"""
headless.py
-----------
Engine orchestration without any Qt dependency.

This module is the seam that lets the simulation run in three contexts from a
single code path:

* the GUI ("Run Batch Simulation") — imports :func:`run_batch_point` and farms
  scan points out to a ``ProcessPoolExecutor``;
* parallel workers — each subprocess imports only this module + ``recipe_io`` +
  ``simulation_engine`` (no PyQt5, pandas or scipy), keeping spawn cheap;
* the command line — ``compositional-suite-cli --config exp.json --out ./run/`` (or
  ``python -m compositional_suite.headless``) runs :func:`main` here, so HPC sweeps
  and CI never launch Qt.

Everything here is picklable / importable with no side effects.
"""

import os
import sys
import random
import argparse
import logging

import numpy as np

from . import simulation_engine
from . import recipe_io

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core multi-block runner
# ---------------------------------------------------------------------------

def run_blocks(params: dict, blocks: list):
    """
    Runs a full (potentially multi-block) polymerisation on a fresh engine.

    Args:
        params: dict accepted by ``SimulationEngine`` (N_MONs, N_CHAINs,
                R_values, Ctr).
        blocks: list of {mrs, dp, conversion, purge[, snapshots]} dicts; the
                ensembles at ``snapshots`` (conversions in %) are kept in
                ``engine.snapshots``.

    Returns:
        (engine, statuses, block_plot) where
          * statuses   – list of "ok"/"stuck" per block
          * block_plot – list of (conv_hist, amounts_hist, initial_amounts)
                         per block, for downstream consumption plots.
    """
    eng = simulation_engine.SimulationEngine(params)
    statuses = []
    block_plot = []
    for i, b in enumerate(blocks):
        mrs = list(b["mrs"])
        dp = int(b["dp"])
        conv = float(b["conversion"])
        snaps = b.get("snapshots")
        if i == 0:
            conv_hist, amounts_hist, status = eng.initialize_chains(mrs, dp, conv,
                                                                    snapshots=snaps)
        else:
            conv_hist, amounts_hist, status = eng.add_new_block(
                mrs, dp, conv, purge_monomers=bool(b.get("purge", False)), snapshots=snaps
            )
        statuses.append(status)
        block_plot.append(
            (conv_hist, amounts_hist, list(eng.initial_monomer_amounts_in_block))
        )
    return eng, statuses, block_plot


# ---------------------------------------------------------------------------
# Per-ensemble summary (one row per batch scan point)
# ---------------------------------------------------------------------------

def ensemble_summary(chains: list, n_mons: int, with_sd: bool = True) -> dict:
    """
    The numbers a batch summary reports for one ensemble: chain count, DPn,
    dispersity, composition, the descriptors kappa*, U and <L>, and for
    two-monomer ensembles the structural deviation against the best-matching
    standard target.

    ``analysis`` (pandas) and ``sd_metrics`` are imported here rather than at
    module level, so workers that only simulate stay light; a worker process
    pays the import once.
    """
    from . import analysis
    row = {"n_chains": len(chains)}
    if not chains:
        return row
    pdi = analysis.calculate_pdi(chains)
    row["DPn"] = float(pdi["Mn_DP"])
    row["dispersity"] = float(pdi["PDI"])
    counts = np.bincount(np.concatenate([np.asarray(c, dtype=np.int64) for c in chains]),
                         minlength=n_mons + 1)[1:n_mons + 1]
    total = max(int(counts.sum()), 1)
    for i, c in enumerate(counts):
        row[f"F_M{i + 1}"] = float(c) / total
    row["kappa_star"] = float(analysis.calculate_kappa_metrics(chains)["kappa_star"])
    row["U"] = float(analysis.calculate_uncertainty_coefficient(chains))
    row["mean_run_length"] = float(analysis.calculate_mean_run_length(chains))
    if with_sd and n_mons == 2:
        from . import sd_metrics
        try:
            ev = sd_metrics.evaluate(chains)
        except ValueError as exc:                # e.g. a homopolymer
            row["SD_note"] = str(exc)
        else:
            best = min(ev.targets.values(), key=lambda m: m.sd_mean)
            row["SD_best_target"] = best.name
            row["SD_mean"] = float(best.sd_mean)
            row["SD_frac_excellent"] = float(best.frac_excellent)
            row["SD_frac_poor"] = float(best.frac_poor)
            if ev.best_f_Gr is not None:
                row["SD_best_fGr_scan"] = float(ev.best_f_Gr)
    return row


def resolve_target_dispersity(target_pdi: float, blocks: list) -> float:
    """
    Ctr that gives ``target_pdi`` for block 1 (closed-form dispersity law), as
    the Simulator does. Raises ValueError when the target lies at or below the
    Poisson floor for that block.
    """
    b0 = blocks[0]
    ctr = simulation_engine.ctr_for_target_dispersity(
        float(target_pdi), float(b0["dp"]), float(b0["conversion"]))
    if ctr is None:
        floor = simulation_engine.dispersity_floor(float(b0["dp"]), float(b0["conversion"]))
        raise ValueError(f"target dispersity {target_pdi:.3f} is unreachable for block 1 "
                         f"(DP {b0['dp']}, {b0['conversion']}% conversion): the narrowest "
                         f"possible is {floor:.4f}")
    return float(ctr)


# ---------------------------------------------------------------------------
# Parallel batch worker (picklable, runs in a subprocess)
# ---------------------------------------------------------------------------

def run_batch_point(task: dict) -> dict:
    """
    Runs one scan point of a batch sweep and writes its CSV (with metadata).

    Designed to be dispatched through ``ProcessPoolExecutor``: ``task`` is a
    plain dict and the return value contains only picklable primitives (no
    ``Polymer`` objects, no numpy arrays beyond nested lists).

    ``task`` keys:
        params         – engine params dict
        blocks         – list of block dicts
        scan_block_idx – which block's mrs to override with scan_mrs
        scan_mrs       – the monomer ratios for this scan point
        prune_dp       – minimum DP for export
        output_dir     – where to write the CSV (or None to skip writing)
        index          – 0-based scan index (echoed back for ordering)
        target_pdi     – optional: solve Ctr for this block-1 dispersity
                         (overrides params["Ctr"])
        summary        – optional (default True): compute ``ensemble_summary``
        with_sd        – optional (default True): include SD in the summary
    """
    params = dict(task["params"])  # copy so we can mutate the seed per-task
    blocks = task["blocks"]
    scan_block_idx = task["scan_block_idx"]
    scan_mrs = list(task["scan_mrs"])
    prune_dp = task.get("prune_dp", 0)
    output_dir = task.get("output_dir")
    task_index = task.get("index", 0)

    # Derive a per-scan-point seed from the base seed so each point is
    # independently reproducible regardless of worker scheduling.
    if params.get("seed") is not None:
        params["seed"] = int(params["seed"]) + task_index

    n_mons = params["N_MONs"]
    n_chains = params["N_CHAINs"]
    ctr = params["Ctr"]
    effective_seed = params.get("seed")

    # Build the effective recipe with the scanned block's feed overridden.
    eff_blocks = []
    for i, b in enumerate(blocks):
        nb = dict(b)
        if i == scan_block_idx:
            nb["mrs"] = scan_mrs
        eff_blocks.append(nb)

    target_pdi = task.get("target_pdi")
    if target_pdi is not None:
        params["Ctr"] = resolve_target_dispersity(target_pdi, eff_blocks)
        ctr = params["Ctr"]

    eng, statuses, block_plot = run_blocks(params, eff_blocks)

    conv_hist, amounts_hist, initial_amounts = block_plot[scan_block_idx]

    chains = [p.asArray() for p in eng.polymerArray if p.len() >= prune_dp]
    csv_path = None
    if chains and output_dir:
        mrs_tag = "_".join(f"{m:.1f}" for m in scan_mrs)
        scan = task.get("scan") or {}
        scan_tag = ""
        if scan.get("parameter") not in (None, "feed"):
            # Points of a non-feed scan share the feed: name them by the scanned value.
            short = {"r": "r", "dp": "DP", "conversion": "conv",
                     "target_dispersity": "D", "ctr": "Ctr"}.get(scan["parameter"], "x")
            if scan["parameter"] == "r":
                short = scan.get("label", "r").split(" ")[0]
            scan_tag = f"_scan{short}{scan['value']:.4g}"
        fname = (f"NM{n_mons}_NC{n_chains}_B{len(blocks)}"
                 f"_MRs_{mrs_tag}{scan_tag}_Ctr{recipe_io.ctr_tag(ctr)}.csv")
        csv_path = os.path.join(output_dir, fname)
        meta = recipe_io.build_dataset_metadata(
            {"n_monomers": n_mons, "n_chains": n_chains,
             "r_values": params["R_values"], "ctr": ctr,
             "seed": effective_seed, "prune_dp": prune_dp,
             "monomer_names": task.get("monomer_names"),
             "r_sources": task.get("r_sources")},
            [dict(b) for b in eng.block_history],
            extra={"scan_block": scan_block_idx + 1,
                   "scan_mrs": [round(m, 2) for m in scan_mrs],
                   **({"scan": dict(task["scan"])} if task.get("scan") else {}),
                   **({"target_dispersity": float(target_pdi)}
                      if target_pdi is not None else {})},
        )
        recipe_io.write_chains_csv(csv_path, chains, metadata=meta)

    summary = None
    if task.get("summary", True):
        summary = ensemble_summary(chains, n_mons, with_sd=task.get("with_sd", True))

    return {
        "index": task.get("index", 0),
        "mrs": [round(m, 2) for m in scan_mrs],
        "conv_hist": list(conv_hist),
        "amounts_hist": np.asarray(amounts_hist).tolist(),
        "initial_amounts": list(initial_amounts),
        "statuses": statuses,
        "n_exported": len(chains),
        "csv_path": csv_path,
        "ctr": recipe_io.ctr_to_json(ctr),
        "seed": effective_seed,
        "summary": summary,
        "scan": dict(task["scan"]) if task.get("scan") else None,
    }


_SUMMARY_TAIL = ("n_chains", "DPn", "dispersity")
_SUMMARY_DESCRIPTORS = ("kappa_star", "U", "mean_run_length")
_SUMMARY_SD = ("SD_best_target", "SD_mean", "SD_frac_excellent", "SD_frac_poor",
               "SD_best_fGr_scan", "SD_note")


def write_batch_summary(path: str, results: list, n_mons: int, metadata: dict = None) -> list:
    """
    Writes one CSV row per scan point (in scan order) and, with ``metadata``,
    a ``.meta.json`` sidecar holding the batch recipe. Returns the column names.
    """
    import csv
    import json
    rows = sorted(results, key=lambda r: r["index"])
    scanned = next((r["scan"] for r in rows if r.get("scan")), None)
    scan_cols = ["scan_parameter", "scan_value"] if scanned else []
    cols = (["scan_point"] + scan_cols + [f"feed_M{i + 1}" for i in range(n_mons)] + ["Ctr", "seed"]
            + list(_SUMMARY_TAIL) + [f"F_M{i + 1}" for i in range(n_mons)]
            + list(_SUMMARY_DESCRIPTORS))
    if any(any(k in (r.get("summary") or {}) for k in _SUMMARY_SD) for r in rows):
        cols += list(_SUMMARY_SD)
    cols.append("chains_csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            summ = r.get("summary") or {}
            vals = {"scan_point": r["index"] + 1, "Ctr": r.get("ctr"), "seed": r.get("seed"),
                    "chains_csv": os.path.basename(r["csv_path"]) if r.get("csv_path") else ""}
            vals.update({f"feed_M{i + 1}": m for i, m in enumerate(r["mrs"])})
            if r.get("scan"):
                vals.update(scan_parameter=r["scan"].get("label", r["scan"].get("parameter")),
                            scan_value=float(r["scan"]["value"]))
            vals.update(summ)
            w.writerow(["" if vals.get(c) is None else
                        (f"{vals[c]:.6g}" if isinstance(vals[c], float) else vals[c])
                        for c in cols])
    if metadata:
        with open(recipe_io.sidecar_path(path), "w", encoding="utf-8") as jf:
            json.dump(metadata, jf, indent=2)
    return cols


# ---------------------------------------------------------------------------
# Single-recipe headless run (CLI)
# ---------------------------------------------------------------------------

def run_from_recipe(recipe: dict, out_dir: str, prune_dp: int = None,
                    seed: int = None):
    """
    Runs a single ensemble described by ``recipe`` and writes it to ``out_dir``.

    The seed precedence is: ``--seed`` CLI override > recipe ``global.seed`` >
    no seeding. The effective seed is recorded in the dataset metadata.

    Returns (engine, statuses, chains, csv_path).
    """
    recipe = recipe_io.resolve_library_r_values(recipe)
    params = recipe_io.engine_params_from_recipe(recipe)
    if seed is not None:
        params["seed"] = int(seed)
    effective_seed = params.get("seed")

    blocks = recipe["blocks"]
    eng, statuses, _ = run_blocks(params, blocks)

    g = recipe["global"]
    prune = g.get("prune_dp", 0) if prune_dp is None else prune_dp
    chains = [p.asArray() for p in eng.polymerArray if p.len() >= prune]

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "chains.csv")
    meta = recipe_io.build_dataset_metadata(
        {"n_monomers": params["N_MONs"], "n_chains": params["N_CHAINs"],
         "r_values": params["R_values"], "ctr": params["Ctr"],
         "seed": effective_seed, "prune_dp": prune,
         "monomer_names": g.get("monomer_names"), "r_sources": g.get("r_sources")},
        eng.block_history,
    )
    recipe_io.write_chains_csv(csv_path, chains, metadata=meta)
    for snap in eng.snapshots:
        snap_chains = [c for c in snap["chains"] if len(c) >= prune]
        name = f"chains_block{snap['block']}_at{snap['requested']:g}pct.csv"
        snap_meta = dict(meta, blocks=[dict(b) for b in eng.block_history[:snap["block"]]],
                         snapshot={"block": snap["block"], "requested": snap["requested"],
                                   "conversion": round(snap["conversion"], 3)})
        snap_meta["blocks"][-1]["conversion"] = round(snap["conversion"], 3)
        recipe_io.write_chains_csv(os.path.join(out_dir, name), snap_chains, metadata=snap_meta)
    return eng, statuses, chains, csv_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    """
    Headless command-line entry point.

    Example:
        compositional-suite-cli --config exp.json --out ./run1/ --seed 7
    """
    parser = argparse.ArgumentParser(
        prog="compositional-suite-cli",
        description="Run a Compositional Suite simulation headlessly from a recipe file "
                    "(JSON or YAML). No GUI is launched.",
    )
    parser.add_argument("--config", required=True,
                        help="Path to a recipe file (.json / .yaml).")
    parser.add_argument("--out", default="./run/",
                        help="Output directory for chains.csv + metadata "
                             "(default: ./run/).")
    parser.add_argument("--prune", type=int, default=None,
                        help="Override the minimum DP for export.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed the RNGs for a reproducible run.")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress the metrics summary.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(levelname)s  %(message)s")

    try:
        recipe = recipe_io.load_recipe(args.config)
    except Exception as exc:
        print(f"ERROR: could not load recipe '{args.config}': {exc}", file=sys.stderr)
        return 2
    for note in recipe.get("_migration_notes", []):
        print(f"NOTE: {note}", file=sys.stderr)

    try:
        recipe = recipe_io.resolve_library_r_values(recipe)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for warning in simulation_engine.check_r_values(recipe["global"]["r_values"]):
        print(f"WARNING: {warning}", file=sys.stderr)

    eng, statuses, chains, csv_path = run_from_recipe(
        recipe, args.out, prune_dp=args.prune, seed=args.seed
    )

    if any(s == "stuck" for s in statuses):
        print(f"WARNING: {statuses.count('stuck')} block(s) terminated early "
              f"(stuck).", file=sys.stderr)

    print(f"Wrote {len(chains)} chains to {csv_path}")
    print(f"Metadata sidecar: {recipe_io.sidecar_path(csv_path)}")
    if eng.snapshots:
        print(f"Snapshots: {len(eng.snapshots)} file(s) chains_block*_at*pct.csv "
              f"(the same recipe stopped at those conversions)")

    if not args.quiet and chains:
        # analysis is only imported here (main process), keeping workers light.
        from . import analysis
        pdi = analysis.calculate_pdi(chains)
        comp = analysis.calculate_average_composition(chains)
        comp_str = ", ".join(f"M{k}: {v:.1f}%" for k, v in comp.items())
        print(f"  Mn(DP)={pdi['Mn_DP']:.2f}  PDI={pdi['PDI']:.3f}")
        print(f"  Composition: {comp_str}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
