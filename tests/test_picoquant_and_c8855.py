"""Comprehensive tests for integrated PicoQuant (g^(2) + Lifetime + .ptu/.phu) and Hamamatsu C8855-01."""

from __future__ import annotations

import os
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from src.analysis.pq_file_io import (
    StreamingCrossCorrelator,
    TY_EMPTY8,
    TY_FLOAT8,
    TY_INT8,
    correlate_ptu_t2,
    encode_timestamps_to_ph300_t2,
    export_g2_csv,
    export_histogram_csv,
    load_phu,
    load_ptu_t2,
    write_minimal_ptu_t2,
)
from src.analysis.tcspc_analysis import analyze_lifetime_histogram, fit_antibunching
from src.config import AppConfig, CounterConfig, PicoHarpConfig
from src.core.workflow_engine import WorkflowEngine
from src.drivers.counter_c8855 import CounterC8855Driver
from src.drivers.dispenser_sc210 import DispenserSC210
from src.drivers.picoharp300 import LivePicoHarpSettings, PicoHarp300Driver
from src.drivers.stage_fc401 import StageFC401
from src.drivers.thorcam import ThorCamDriver
from src.models import ScatterSpot
from src.sim_world import VirtualSampleWorld


def _write_synthetic_phu(path: Path, counts: np.ndarray, res_ps: float = 16.0) -> None:
    hdr = struct.Struct("<32siI8s")

    def _tag(name: str, typ: int, val: bytes, idx: int = -1) -> bytes:
        return hdr.pack(name.encode("latin1")[:32].ljust(32, b"\x00"), idx, typ, val)

    arr = np.asarray(counts, dtype="<u4")
    with path.open("wb") as f:
        f.write(b"PQHISTO\x00")
        f.write(b"1.0.00\x00\x00")
        f.write(_tag("HistoResult_NumberOfCurves", TY_INT8, struct.pack("<q", 1)))
        f.write(_tag("HistoResult_BitsPerBin", TY_INT8, struct.pack("<q", 32)))
        f.write(_tag("HistResDscr_HistogramBins", TY_INT8, struct.pack("<q", int(arr.size)), idx=0))
        f.write(_tag("HistResDscr_MDescResolution", TY_FLOAT8, struct.pack("<d", res_ps * 1e-12), idx=0))
        f.write(_tag("MeasDesc_AcquisitionTime", TY_INT8, struct.pack("<q", 5000)))
        f.write(_tag("Header_End", TY_EMPTY8, b"\x00" * 8))
        arr.tofile(f)


def test_ptu_roundtrip_streaming_correlator_and_antibunching_fit(tmp_path: Path) -> None:
    """Synthetic T2 timestamps -> .ptu -> StreamingCrossCorrelator -> antibunching fit."""
    rng = np.random.default_rng(123)
    # Generate 2.0 s of timestamps with 50 kHz/ch across >2 wraparounds (4 ps ticks)
    dur_ticks = int(2.0 / 4e-12)
    t0 = np.sort(rng.integers(0, dur_ticks, size=60_000, dtype=np.int64))
    t1 = np.sort(rng.integers(0, dur_ticks, size=60_000, dtype=np.int64))
    recs, _ = encode_timestamps_to_ph300_t2(t0, t1)
    ptu_path = tmp_path / "test_t2.ptu"
    write_minimal_ptu_t2(ptu_path, recs, global_res_s=4e-12, acq_time_ms=2000)

    loaded = load_ptu_t2(ptu_path)
    assert loaded.num_records == recs.size
    corr = correlate_ptu_t2(loaded, window_ns=100.0, bin_width_ps=2000.0, chunk_size=10_000)
    assert corr.n_ch0 == t0.size
    assert corr.n_ch1 == t1.size
    tau_ns, counts, g2 = corr.get_g2(use_baseline=False)
    assert tau_ns.size == 100
    assert float(np.median(g2)) == pytest.approx(1.0, abs=0.25)

    # Verify antibunching model fit on clean dip curve
    tau_clean = np.linspace(-100.0, 100.0, 201)
    g2_clean = 1.0 - (1.0 - 0.12) * np.exp(-np.abs(tau_clean - 1.5) / 10.0)
    fit = fit_antibunching(tau_clean, g2_clean)
    assert fit is not None
    assert fit.g2_zero == pytest.approx(0.12, abs=0.02)
    assert fit.tau_c_ns == pytest.approx(10.0, abs=0.3)
    assert fit.tau0_ns == pytest.approx(1.5, abs=0.2)
    assert fit.r_squared > 0.99

    csv_path = tmp_path / "g2.csv"
    export_g2_csv(csv_path, tau_ns, counts, g2, metadata={"source": "unit_test"})
    assert csv_path.is_file()


def test_phu_load_and_lifetime_exponential_fit(tmp_path: Path) -> None:
    """Synthetic single-exponential TCSPC decay -> .phu -> lifetime tau & FWHM extraction."""
    res_ps = 16.0
    n_bins = 4096
    t_ns = np.arange(n_bins, dtype=np.float64) * (res_ps / 1000.0)
    t_peak = 10.0
    true_tau = 4.2
    irf = np.exp(-0.5 * ((t_ns - t_peak) / 0.08) ** 2)
    decay = np.where(t_ns >= t_peak, np.exp(-(t_ns - t_peak) / true_tau), 0.0)
    counts = np.round(5000.0 * (0.2 * irf + decay) + 5.0).astype(np.uint32)

    phu_path = tmp_path / "decay.phu"
    _write_synthetic_phu(phu_path, counts, res_ps=res_ps)
    curves = load_phu(phu_path)
    assert len(curves) == 1
    assert curves[0].resolution_ps == pytest.approx(res_ps)

    stats = analyze_lifetime_histogram(curves[0].time_ns, curves[0].counts, do_fit=True)
    assert stats.total_counts > 0
    assert stats.tau_ns is not None
    assert stats.tau_ns == pytest.approx(true_tau, rel=0.08)
    assert stats.fwhm_ps is not None and stats.fwhm_ps > 0.0
    assert stats.r_squared is not None and stats.r_squared > 0.98

    csv_path = tmp_path / "lt.csv"
    export_histogram_csv(csv_path, curves[0].time_ns[:100], curves[0].counts[:100])
    assert csv_path.is_file()


def test_picoharp_driver_live_sessions_and_sync_divider_invariant() -> None:
    """Shared PicoHarp300Driver supports g2_t2, g2_hist, and lifetime live modes while enforcing sync_divider=1 for workflow."""
    world = VirtualSampleWorld(seed=7)
    world.populate_default_sample()
    cfg = PicoHarpConfig(simulation=True, sync_divider=1)
    drv = PicoHarp300Driver(cfg, sim_world=world, sim_time_scale=0.01, seed=7)
    drv.connect()
    try:
        # 1) Live T2 g^(2)
        drv.start_live_session(LivePicoHarpSettings(live_mode="g2_t2", acq_time_ms=5000, corr_window_ns=100.0, corr_bin_ps=1000.0))
        time.sleep(0.08)
        snap_t2 = drv.poll_live_session()
        assert snap_t2.live_mode == "g2_t2"
        assert snap_t2.x_ns.size > 20
        assert snap_t2.total_counts > 0
        drv.stop_live_session()

        # 2) Live Lifetime with sync_divider=4
        drv.start_live_session(LivePicoHarpSettings(live_mode="lifetime", acq_time_ms=5000, binning=2, sync_divider=4))
        time.sleep(0.08)
        snap_lt = drv.poll_live_session()
        assert snap_lt.live_mode == "lifetime"
        assert snap_lt.total_counts > 0
        # Calling workflow acquire_histogram automatically stops live session and keeps sync_divider=1
        tau, cnts, r0, r1 = drv.acquire_histogram(0.5)
        assert drv.is_live_running is False
        assert drv.sync_divider == 1
        assert tau.size > 10 and cnts.size == tau.size
        assert r0 >= 0.0 and r1 >= 0.0
    finally:
        drv.disconnect()


def test_counter_c8855_sim_streaming_dark_peak_and_workflow_alignment() -> None:
    """CounterC8855Driver simulates VirtualSampleWorld PL, dark/peak hold, and drives Step 3 alignment."""
    world = VirtualSampleWorld(seed=11)
    world.populate_default_sample()
    em = world.emitters[0]
    world.set_stage_position(em.x_um, em.y_um)

    cfg = CounterConfig(enabled=True, simulation=True, gate_time_code=12, use_for_alignment=True)
    counter = CounterC8855Driver(cfg, sim_world=world, sim_time_scale=0.01, seed=11)
    counter.connect()
    try:
        s1 = counter.measure_single()
        assert s1.raw_count > 0
        assert s1.net_cps > 0.0

        counter.set_dark_cps(500.0)
        s2 = counter.measure_single()
        assert s2.net_cps == pytest.approx(max(0.0, s2.raw_cps - 500.0))

        counter.start_continuous(max_points=4, gate_time_code=11)
        deadline = time.monotonic() + 3.0
        while counter.is_running and time.monotonic() < deadline:
            time.sleep(0.02)
        snap = counter.get_snapshot()
        assert snap.total_samples >= 6
        assert snap.peak_cps > 0.0

        # Step 3 alignment via C8855-01
        app_cfg = AppConfig()
        app_cfg.counter.enabled = True
        app_cfg.counter.use_for_alignment = True
        app_cfg.workflow.screen_chunk_s = 0.5
        app_cfg.workflow.screen_max_s = 1.0
        app_cfg.workflow.deep_measure_s = 0.0

        stage = StageFC401(app_cfg.stage, sim_world=world, sim_time_scale=0.001)
        disp = DispenserSC210(app_cfg.dispenser, sim_world=world, sim_time_scale=0.001)
        cam = ThorCamDriver(app_cfg.camera, app_cfg.calibration, sim_world=world)
        ph = PicoHarp300Driver(app_cfg.picoharp, sim_world=world, sim_time_scale=0.001, seed=11)
        stage.connect()
        disp.connect()
        cam.connect()
        ph.connect()
        try:
            engine = WorkflowEngine(app_cfg, stage, disp, cam, ph, counter=counter)
            spot = ScatterSpot(
                spot_id=1,
                stage_x_um=em.x_um + 0.2,
                stage_y_um=em.y_um - 0.15,
                map_px_x=100.0,
                map_px_y=100.0,
                scatter_intensity=500.0,
                fwhm_um=0.6,
            )
            results = engine.run_single_photon_search_only([spot])
            assert len(results) == 1
            assert results[0].aligned_x_um is not None
            assert abs(results[0].aligned_x_um - em.x_um) < 0.35
            assert abs(results[0].aligned_y_um - em.y_um) < 0.35
        finally:
            stage.disconnect()
            disp.disconnect()
            cam.disconnect()
            ph.disconnect()
    finally:
        counter.disconnect()


def test_gui_integrated_picoquant_and_c8855_tabs(tmp_path: Path) -> None:
    """MainWindow exposes all 4 view tabs and drives PicoQuantPanel (.ptu + live) and CounterPanel cleanly."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.stage.simulation = True
    cfg.dispenser.simulation = True
    cfg.camera.simulation = True
    cfg.picoharp.simulation = True
    cfg.counter.simulation = True
    cfg.counter.enabled = True

    win = MainWindow(config=cfg)
    try:
        assert win.view_tabs.count() == 5
        assert "PicoQuant" in win.view_tabs.tabText(2)
        assert "C8855" in win.view_tabs.tabText(3)
        assert "スマホ" in win.view_tabs.tabText(4)

        # Offline .ptu load in PicoQuantPanel
        rng = np.random.default_rng(9)
        t0 = np.sort(rng.integers(0, int(0.5 / 4e-12), size=4000, dtype=np.int64))
        t1 = np.sort(rng.integers(0, int(0.5 / 4e-12), size=4000, dtype=np.int64))
        recs, _ = encode_timestamps_to_ph300_t2(t0, t1)
        ptu_path = tmp_path / "gui_test.ptu"
        write_minimal_ptu_t2(ptu_path, recs, global_res_s=4e-12, acq_time_ms=500)
        win.picoquant_panel.load_offline_file(ptu_path)
        assert win.picoquant_panel._last_plot_x.size > 10

        # Live PicoQuant start/poll/stop
        win._on_pq_live_start(LivePicoHarpSettings(live_mode="lifetime", acq_time_ms=2000, binning=2))
        time.sleep(0.06)
        win._on_pq_live_poll()
        win._on_pq_live_stop()
        assert win.picoharp is not None and not win.picoharp.is_live_running

        # Live C8855-01 start/poll/stop
        win._on_counter_start({"gate_time_code": 11, "transfer_mode": 1, "trigger_mode": 0, "max_points": 3})
        time.sleep(0.12)
        win._on_counter_poll()
        win._on_counter_stop()
        assert win.counter is not None and not win.counter.is_running

        # E-STOP & close cleanup
        win.trigger_estop()
        app.processEvents()
    finally:
        win.close()
        app.processEvents()
