"""Features and fixes of release 1.1.0: occurrence start row, provenance of Analysis
exports, and the achieved-versus-target dispersity report."""
import json
import time

import numpy as np
import pytest

from compositional_suite import analysis, recipe_io, simulation_engine as se


# --- monomer occurrence -------------------------------------------------------

def _history():
    e = se.SimulationEngine({"N_MONs": 2, "N_CHAINs": 200, "R_values": [[1.0], [1.0]],
                             "Ctr": se.IDEAL_EXCHANGE, "seed": 3})
    conv, amounts, _ = e.initialize_chains([50, 50], 50, 60)
    return e, conv, np.asarray(amounts)


def test_occurrence_has_no_spurious_zero_first_point():
    e, conv, amounts = _history()
    occ = analysis.calculate_monomer_occurrence(e.initial_monomer_amounts_in_block, amounts)
    assert len(occ) == len(amounts) - 1               # one row per consumption step
    assert occ[0].sum() == pytest.approx(1.0)         # first step is a real step
    assert np.allclose(occ.sum(axis=1), 1.0)


def test_occurrence_still_accepts_history_without_start_row():
    e, conv, amounts = _history()
    with_start = analysis.calculate_monomer_occurrence(e.initial_monomer_amounts_in_block, amounts)
    legacy = analysis.calculate_monomer_occurrence(amounts[0], amounts[1:])
    assert np.allclose(with_start, legacy)


# --- provenance ---------------------------------------------------------------

def test_metadata_read_from_sidecar_or_header(tmp_path):
    meta = recipe_io.build_dataset_metadata(
        {"n_monomers": 2, "n_chains": 3, "r_values": [[1.0], [1.0]], "ctr": 10.0, "seed": 5},
        [{"mrs": [50, 50], "dp": 10, "conversion": 90}])
    p = tmp_path / "chains.csv"
    recipe_io.write_chains_csv(str(p), [[1, 2], [2, 1]], metadata=meta)
    assert recipe_io.read_dataset_metadata(str(p))["seed"] == 5           # sidecar
    (tmp_path / "chains.meta.json").unlink()
    header_only = recipe_io.read_dataset_metadata(str(p))                 # header lines
    assert header_only["seed"] == 5 and header_only["r_ij"] == [[1.0], [1.0]]
    plain = tmp_path / "plain.csv"
    plain.write_text("1,2,1\n2,2,1\n")
    assert recipe_io.read_dataset_metadata(str(plain)) is None


# --- GUI ----------------------------------------------------------------------

pytest.importorskip("PyQt5.QtWidgets")
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, monkeypatch):
    yes = staticmethod(lambda *a, **k: QMessageBox.Yes)
    for name in ("warning", "information", "critical", "question"):
        monkeypatch.setattr(QMessageBox, name, yes)
    from compositional_suite.app import CompositionalSuiteApp
    w = CompositionalSuiteApp()
    yield w
    w.close()


def _wait(app, cond, timeout=120):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.01)
        assert time.time() - t0 < timeout, "timed out"
    app.processEvents()


def _run_first_block(app, win):
    win.run_block()
    _wait(app, lambda: win.engine is not None and win.engine.block_num >= 1
          and win._sim_worker is not None and not win._sim_worker.isRunning()
          and win.polymerize_btn.isEnabled())


def test_target_dispersity_shortfall_is_flagged(app, win):
    # Short chains at low conversion: the dispersity law overestimates the
    # broadening, so the simulated Đ falls short of the target.
    win.n_chains_spin.setValue(1500)
    win.block_len_spin.setValue(20)
    win.conv_spin.setValue(40)
    _run_first_block(app, win)
    log = win.log_text.toPlainText()
    assert "Target Đ = 1.200, simulated Đ =" in log
    assert "differs from the target" in win.pdi_display.toolTip()
    win.reset_simulation()
    assert win.pdi_display.toolTip() == ""


def test_analysis_csv_export_carries_provenance(app, win, monkeypatch, tmp_path):
    win.n_chains_spin.setValue(200)
    win.block_len_spin.setValue(30)
    _run_first_block(app, win)
    _wait(app, lambda: win.loaded_polymers is not None and win._analysis_worker is None)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path)))
    win.export_analysis_csv()
    head = (tmp_path / "analysis_sequences.csv").read_text().splitlines()[:3]
    assert head[0] == "# Compositional Suite chain dataset"
    meta = json.loads((tmp_path / "analysis_sequences.meta.json").read_text())
    assert meta["blocks"][0]["dp"] == 30 and "Analysis tab" in meta["exported_from"]
    assert recipe_io.read_chains_csv(str(tmp_path / "analysis_sequences.csv")) == win.loaded_polymers


# --- composition along the chain ---------------------------------------------

def test_composition_profile_reads_a_diblock_and_sums_to_one():
    from compositional_suite import analysis
    chains = [[1] * 10 + [2] * 10] * 50 + [[1] * 5 + [2] * 5] * 50
    centres, frac, totals = analysis.composition_profile(chains, 2, num_bins=10)
    assert np.allclose(frac.sum(axis=0), 1.0)
    assert frac[0, 0] == 1.0 and frac[0, -1] == 0.0      # A at the start, B at the end
    assert totals.sum() == sum(len(c) for c in chains)


def test_composition_profile_matches_the_old_heatmap_loop():
    from compositional_suite import analysis
    rng = np.random.default_rng(0)
    chains = [list(rng.integers(1, 4, size=int(n))) for n in rng.integers(1, 60, size=200)]
    _c, frac, _t = analysis.composition_profile(chains, 3, num_bins=25)
    m = np.zeros((3, 25)); tot = np.zeros(25)
    for ch in chains:
        if len(ch) < 2:
            continue
        for i, mid in enumerate(ch):
            b = min(int(i / (len(ch) - 1) * 25), 24)
            m[mid - 1, b] += 1; tot[b] += 1
    assert np.allclose(frac, m / np.where(tot > 0, tot, 1))


def test_position_plot_selector(app, win):
    win.n_chains_spin.setValue(200)
    win.block_len_spin.setValue(30)
    _run_first_block(app, win)
    assert win.ax_pos_density.get_title() == "Composition Along the Chain"
    assert win.ax_pos_density.get_xlim() == (0.0, 1.0)
    win.position_plot_combo.setCurrentIndex(1)
    assert win.ax_pos_density.get_title() == "Monomer Positional Density"
    assert win._gather_simulator_recipe()["ui"]["position_plot"].startswith("Monomer density")


# --- Batch tab ----------------------------------------------------------------

def _run_batch(app, win):
    win.run_batch_simulation()
    _wait(app, lambda: getattr(win, "_batch_worker", None) is None)


def test_batch_defaults_to_target_dispersity_like_the_simulator(app, win, tmp_path):
    import csv
    assert win.disp_mode_combo_batch.currentIndex() == 0
    assert win.target_pdi_spin_batch.value() == pytest.approx(win.target_pdi_spin.value())
    win.n_chains_spin_batch.setValue(600)
    win.num_steps_spin.setValue(3)
    win.parallel_check.setChecked(False)
    win.output_dir_path = str(tmp_path)
    _run_batch(app, win)
    rows = list(csv.DictReader(open(tmp_path / "batch_summary.csv")))
    assert [r["scan_point"] for r in rows] == ["1", "2", "3"]
    blocks = [{"dp": b["dp"], "conversion": b["conv"]} for b in win._read_block_recipe()]
    from compositional_suite import headless
    expected = headless.resolve_target_dispersity(1.2, blocks)
    assert all(float(r["Ctr"]) == pytest.approx(expected, rel=1e-5) for r in rows)
    assert all(abs(float(r["dispersity"]) - 1.2) < 0.05 for r in rows)
    for key in ("kappa_star", "U", "mean_run_length", "F_M1", "SD_mean"):
        assert all(r[key] != "" for r in rows), key
    assert win.batch_summary_table.rowCount() == 3
    meta = json.loads((tmp_path / "batch_summary.meta.json").read_text())
    assert meta["recipe"]["ui"]["dispersity"]["mode"] == "target"
    # each chain file records the target it was made for
    chain_meta = json.loads(next(tmp_path.glob("NM*.meta.json")).read_text())
    assert chain_meta["target_dispersity"] == pytest.approx(1.2)


def test_batch_ideal_exchange_and_recipe_round_trip(app, win, tmp_path):
    win.disp_mode_combo_batch.setCurrentIndex(2)
    assert not win.ctr_spin_batch.isVisibleTo(win) and not win.target_pdi_spin_batch.isVisibleTo(win)
    recipe = win._gather_batch_recipe()
    assert recipe["global"]["ctr"] == "ideal"
    win.disp_mode_combo_batch.setCurrentIndex(1)
    win._apply_batch_recipe(recipe)
    assert win.disp_mode_combo_batch.currentIndex() == 2
    # an old (1.0) batch recipe with only a Ctr opens in Ctr mode
    recipe["ui"].pop("dispersity"); recipe["global"]["ctr"] = 25.0
    win._apply_batch_recipe(recipe)
    assert win.disp_mode_combo_batch.currentIndex() == 1 and win.ctr_spin_batch.value() == 25.0


def test_batch_can_be_cancelled(app, win, tmp_path):
    win.n_chains_spin_batch.setValue(400)
    win.num_steps_spin.setValue(6)
    win.parallel_check.setChecked(False)
    win.output_dir_path = str(tmp_path)
    win.run_batch_simulation()                          # starts the worker
    assert win.run_batch_btn.text() == "Cancel Batch"
    _wait(app, lambda: len(win._batch_run["results"]) >= 1)
    win.run_batch_simulation()                          # the same button cancels
    _wait(app, lambda: getattr(win, "_batch_worker", None) is None)
    assert 1 <= len(win.batch_results) < 6
    assert win.run_batch_btn.text() == "Run Batch Simulation" and win.run_batch_btn.isEnabled()
    meta = json.loads((tmp_path / "batch_summary.meta.json").read_text())
    assert meta["cancelled"] is True and meta["points_completed"] == len(win.batch_results)


@pytest.mark.skipif((__import__("os").cpu_count() or 1) < 2, reason="needs 2+ cores")
def test_batch_parallel_runs_and_cancels(app, win, tmp_path):
    win.n_chains_spin_batch.setValue(300)
    win.num_steps_spin.setValue(4)
    win.parallel_check.setChecked(True)
    win.output_dir_path = str(tmp_path)
    _run_batch(app, win)
    assert [r["index"] for r in win.batch_results] == [0, 1, 2, 3]   # scan order kept
    assert win.batch_summary_table.rowCount() == 4
    # cancel straight away: whatever was already running finishes, the rest is dropped
    win.num_steps_spin.setValue(40)
    win.run_batch_simulation()
    win.run_batch_simulation()
    _wait(app, lambda: getattr(win, "_batch_worker", None) is None, timeout=300)
    assert len(win.batch_results) < 40


def test_occurrence_pairs_with_the_conversion_at_the_end_of_each_step():
    e, conv, amounts = _history()
    occ = analysis.calculate_monomer_occurrence(e.initial_monomer_amounts_in_block, amounts)
    c, o = analysis.align_occurrence(conv, occ)
    assert len(c) == len(o) == len(conv) - 1 and c[0] == conv[1]


def test_batch_plot_and_excel_export_after_a_run(app, win, monkeypatch, tmp_path):
    pytest.importorskip("openpyxl")
    import pandas as pd
    win.n_chains_spin_batch.setValue(200)
    win.num_steps_spin.setValue(2)
    win.parallel_check.setChecked(False)
    win.output_dir_path = str(tmp_path)
    _run_batch(app, win)
    assert win.batch_ax.get_lines(), "batch occurrence plot is empty"
    out = tmp_path / "plot.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
    win.export_batch_plot_data()
    sheets = pd.read_excel(out, sheet_name=None)
    assert set(sheets) == {"Incorporation", "Occurrence per step", "Summary"}
    inc = sheets["Incorporation"]
    assert sorted(inc["scan_point"].unique()) == [1, 2]
    assert ((inc["F_M1"] + inc["F_M2"]).round(9) == 1).all()


def test_batch_excel_export_names_points_of_a_non_feed_scan(app, win, monkeypatch, tmp_path):
    pytest.importorskip("openpyxl")
    import pandas as pd
    win.n_chains_spin_batch.setValue(200)
    win.parallel_check.setChecked(False)
    win.output_dir_path = str(tmp_path)
    win.scan_param_combo.setCurrentIndex(1)
    win.param_start_spin.setValue(0.1); win.param_end_spin.setValue(10.0)
    win.param_steps_spin.setValue(3)
    _run_batch(app, win)
    out = tmp_path / "r.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
    win.export_batch_plot_data()
    inc = pd.read_excel(out, sheet_name="Incorporation")
    assert list(inc["label"].unique()) == ["r1 = 0.1", "r1 = 1", "r1 = 10"]
    assert sorted(inc["scan_value"].unique()) == pytest.approx([0.1, 1.0, 10.0])
    summ = pd.read_excel(out, sheet_name="Summary")
    assert list(summ["scan_value"]) == pytest.approx([0.1, 1.0, 10.0]) and "kappa_star" in summ


def test_binned_incorporation_is_smooth_and_follows_drift():
    e, conv, amounts = _history()                       # r = 1/1, 50:50: no drift
    x, occ = analysis.binned_incorporation(conv, amounts, width=5.0)
    assert np.allclose(occ.sum(axis=1), 1.0)
    assert np.all(np.abs(occ[:, 0] - 0.5) < 0.1)        # per-step values would jump 0 ↔ 1
    g = se.SimulationEngine({"N_MONs": 2, "N_CHAINs": 400, "R_values": [[5.0], [0.2]],
                             "Ctr": se.IDEAL_EXCHANGE, "seed": 2})
    c2, a2, _ = g.initialize_chains([50, 50], 60, 99)
    x2, o2 = analysis.binned_incorporation(c2, a2, width=5.0)
    assert o2[0, 0] > 0.7 and o2[-1, 0] < 0.2           # M1 first, M2 last


# --- RAFT-agent Ctr presets ------------------------------------------------------

def test_raft_table_rows_and_values():
    from compositional_suite import raft_agents as ra
    rows = ra.entries()
    assert len(rows) == 48 and len({e.id for e in rows}) == 48
    assert all(e.reference and e.source.startswith("Moad, Rizzardo, Thang") for e in rows)
    cdb = next(es for _k, n, _c, es in ra.agents() if n == "Cumyl dithiobenzoate")
    mma = ra.default_entry_for(cdb, "MMA")
    assert (mma.monomer, mma.ctr_app, mma.value, mma.value_kind) == (
        "Methyl methacrylate", "5.9", 56.0, "Ctr")              # main-equilibrium Ctr preferred
    sty = ra.default_entry_for(cdb, "Styrene")
    assert sty.value == 2000.0 and sty.temperature_C == "60"     # 60 °C row before 110 °C
    assert ra.get("RAFT-027").value_text() == ">=1000"           # bounds keep their qualifier
    assert ra.parse_value("<0.03") == (0.03, "<")


def test_ctr_from_raft_agent_fills_inputs_and_provenance(app, win, monkeypatch, tmp_path):
    from compositional_suite import library_dialogs, raft_agents as ra
    win._set_library_provenance("sim", ["Styrene", "Methyl methacrylate"], None)
    seen = {}

    def fake_exec(dlg):
        seen["agent"] = dlg.agent_combo.currentText()
        seen["slots"] = [c.currentData() for c in dlg.slot_combos]
        dlg._accept()
        return library_dialogs.QDialog.Accepted
    monkeypatch.setattr(library_dialogs.RaftAgentDialog, "exec_", fake_exec)
    assert win.target_pdi_check.isChecked()
    win.fill_ctr_from_raft_agent()
    # the agent with the best data for both named monomers: main-equilibrium Ctr at 60 °C
    assert seen["agent"].startswith("Cumyl dithiobenzoate")
    assert not win.target_pdi_check.isChecked() and not win.ctr_ideal_check.isChecked()
    assert [s.value() for s in win.ctr_inputs] == [2000.0, 56.0]
    srcs = win._current_ctr_sources()
    assert {k: ra.get(v).monomer for k, v in srcs.items()} == {"1": "Styrene", "2": "Methyl methacrylate"}
    assert "Cumyl dithiobenzoate" in win.ctr_source_label.text()
    # the run records them in recipes and exported metadata
    win.n_chains_spin.setValue(200)
    win.block_len_spin.setValue(30)
    _run_first_block(app, win)
    assert win._gather_simulator_recipe()["global"]["ctr_sources"] == srcs
    out = tmp_path / "c.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
    win.export_data()
    assert json.loads((tmp_path / "c.meta.json").read_text())["ctr_sources"] == srcs
    assert "# ctr_sources=" in out.read_text()


def test_hand_edit_drops_ctr_provenance(app, win, monkeypatch):
    from compositional_suite import library_dialogs
    monkeypatch.setattr(library_dialogs.RaftAgentDialog, "exec_",
                        lambda dlg: (dlg.slot_combos[0].setCurrentIndex(1), dlg._accept(),
                                     library_dialogs.QDialog.Accepted)[-1])
    win.fill_ctr_from_raft_agent()
    assert win._current_ctr_sources() == {"1": "RAFT-001"}      # first agent, first entry
    win.ctr_inputs[0].setValue(77.0)
    assert win._current_ctr_sources() is None
    assert "edited by hand" in win.ctr_source_label.text()


# --- WP5: scanning any parameter -------------------------------------------------

def _rows(path):
    import csv
    return list(csv.DictReader(open(path)))


def test_batch_scan_of_a_reactivity_ratio(app, win, tmp_path):
    win.n_chains_spin_batch.setValue(300)
    win.parallel_check.setChecked(False)
    win.output_dir_path = str(tmp_path)
    win.scan_param_combo.setCurrentIndex(1)                     # reactivity ratio
    assert win.param_log_check.isChecked()                      # log spacing proposed
    win.scan_r_combo.setCurrentIndex(0)                         # r1
    win.param_start_spin.setValue(0.1); win.param_end_spin.setValue(10.0)
    win.param_steps_spin.setValue(3)
    _run_batch(app, win)
    rows = _rows(tmp_path / "batch_summary.csv")
    assert [float(r["scan_value"]) for r in rows] == pytest.approx([0.1, 1.0, 10.0])
    assert rows[0]["scan_parameter"].startswith("r1")
    k = [float(r["kappa_star"]) for r in rows]
    assert k[0] < k[1] < k[2]                                   # blockier as r1 grows
    assert len(list(tmp_path.glob("NM*_scanr1*.csv"))) == 3     # one file per value
    meta = json.loads(next(tmp_path.glob("NM*_scanr10.1*.meta.json")).read_text())
    assert meta["r_ij"][0][0] == pytest.approx(0.1) and meta["scan"]["value"] == pytest.approx(0.1)
    assert win.batch_desc_fig.axes and win.batch_to_cs_btn.isEnabled()
    assert win.batch_summary_table.horizontalHeaderItem(1).text().startswith("r1")
    win.add_batch_to_descriptor_space()          # same feed at every point
    names = [n for files in win.descriptor_space_data.values() for n in files]
    assert sum(n.startswith("r1 = ") for n in names) == 3


def test_batch_scan_of_dp_solves_ctr_per_point(app, win, tmp_path):
    win.n_chains_spin_batch.setValue(400)
    win.parallel_check.setChecked(False)
    win.output_dir_path = str(tmp_path)
    win.scan_param_combo.setCurrentIndex(2)                     # block DP, target Đ mode
    win.param_start_spin.setValue(30); win.param_end_spin.setValue(120)
    win.param_steps_spin.setValue(3)
    _run_batch(app, win)
    rows = _rows(tmp_path / "batch_summary.csv")
    assert [r["scan_value"] for r in rows] == ["30", "75", "120"]
    ctr = [float(r["Ctr"]) for r in rows]
    assert len(set(ctr)) == 3                                   # solved for every DP
    assert all(abs(float(r["dispersity"]) - 1.2) < 0.06 for r in rows)
    assert float(rows[0]["DPn"]) < float(rows[2]["DPn"])


def test_batch_scan_of_ctr_and_recipe_round_trip(app, win, tmp_path):
    win.n_chains_spin_batch.setValue(300)
    win.parallel_check.setChecked(False)
    win.output_dir_path = str(tmp_path)
    win.scan_param_combo.setCurrentIndex(5)                     # Ctr
    win.param_start_spin.setValue(1.0); win.param_end_spin.setValue(100.0)
    win.param_steps_spin.setValue(3)
    recipe = win._gather_batch_recipe()
    _run_batch(app, win)
    rows = _rows(tmp_path / "batch_summary.csv")
    assert [float(r["Ctr"]) for r in rows] == pytest.approx([1.0, 10.0, 100.0])
    d = [float(r["dispersity"]) for r in rows]
    assert d[0] > d[1] > d[2]                                   # narrower with larger Ctr
    win.scan_param_combo.setCurrentIndex(0)
    win._apply_batch_recipe(recipe)
    assert win.scan_param_combo.currentIndex() == 5 and win.param_end_spin.value() == 100.0


def test_batch_scan_goes_to_the_descriptor_space(app, win, tmp_path):
    win.n_chains_spin_batch.setValue(200)
    win.num_steps_spin.setValue(3)
    win.parallel_check.setChecked(False)
    win.output_dir_path = str(tmp_path)
    _run_batch(app, win)
    before = sum(len(v) for v in win.descriptor_space_data.values())
    win.add_batch_to_descriptor_space()
    groups = win.descriptor_space_data
    assert sum(len(v) for v in groups.values()) == before + 3
    newest = [g for g, files in groups.items() if any(n.startswith("Feed of M1 (%) = ") for n in files)]
    assert newest, list(groups.items())[:1]


# --- WP6: conversion snapshots ----------------------------------------------------

def test_snapshots_do_not_change_a_seeded_run_and_match_a_stopped_run():
    def run(conv, snaps=None, seed=5):
        e = se.SimulationEngine({"N_MONs": 2, "N_CHAINs": 2000, "R_values": [[0.29], [0.02]],
                                 "Ctr": 20.0, "seed": seed})
        e.initialize_chains([35, 65], 100, conv, snapshots=snaps)
        return e
    plain, snapped = run(95), run(95, [50, 80])
    assert [p.asArray() for p in plain.polymerArray] == [p.asArray() for p in snapped.polymerArray]
    assert [round(s["conversion"]) for s in snapped.snapshots] == [50, 80]
    assert snapped.block_history[0]["snapshots"] == [50.0, 80.0]
    assert "snapshots" not in plain.block_history[0]
    stopped = run(50, seed=9)
    a = analysis.calculate_pdi(snapped.snapshots[0]["chains"])
    b = analysis.calculate_pdi([p.asArray() for p in stopped.polymerArray])
    assert a["Mn_DP"] == pytest.approx(b["Mn_DP"], abs=0.5)
    assert a["PDI"] == pytest.approx(b["PDI"], abs=0.03)


def test_cli_writes_snapshot_files(tmp_path):
    from compositional_suite import headless
    recipe = {"schema_version": 2,
              "global": {"n_monomers": 2, "n_chains": 300, "r_values": [[0.5], [0.5]],
                         "ctr": 10.0, "seed": 3},
              "blocks": [{"mrs": [50, 50], "dp": 40, "conversion": 90, "snapshots": [30, 60]}]}
    recipe_io.validate_recipe(recipe)
    eng, _st, _chains, _p = headless.run_from_recipe(recipe, str(tmp_path))
    files = sorted(p.name for p in tmp_path.glob("chains_block1_at*pct.csv"))
    assert files == ["chains_block1_at30pct.csv", "chains_block1_at60pct.csv"]
    meta = json.loads((tmp_path / "chains_block1_at30pct.meta.json").read_text())
    assert meta["snapshot"]["requested"] == 30 and meta["blocks"][0]["conversion"] == pytest.approx(30, abs=0.5)
    bad = json.loads(json.dumps(recipe)); bad["blocks"][0]["snapshots"] = [95]
    with pytest.raises(ValueError):
        recipe_io.validate_recipe(bad)


def test_simulator_snapshots_go_to_the_descriptor_space(app, win):
    win.n_chains_spin.setValue(300)
    win.block_len_spin.setValue(40)
    win.conv_spin.setValue(90)
    win.snapshot_edit.setText("30, 60")
    _run_first_block(app, win)
    names = [n for files in win.descriptor_space_data.values() for n in files]
    assert sum(n.endswith(" at 30%") or n.endswith(" at 60%") for n in names) == 2
    assert "Snapshot at 30.0% conversion" in win.log_text.toPlainText()
    recipe = win._gather_simulator_recipe()
    assert recipe["blocks"][0]["snapshots"] == [30.0, 60.0]
    win.snapshot_edit.setText("95")
    assert win._parse_snapshots(90.0) is None              # above the block's conversion
