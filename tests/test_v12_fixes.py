"""Fixes made for release 1.2.0: occurrence start row, provenance of Analysis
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
