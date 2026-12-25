from __future__ import annotations

import threading
import pytest

from src.config import AppConfig
from src.core.auto_align import AutoAligner
from src.core.workflow_engine import WorkflowEngine
from src.drivers.dispenser_sc210 import DispenserSC210
from src.drivers.picoharp300 import PicoHarp300Driver
from src.drivers.stage_fc401 import StageFC401
from src.drivers.thorcam import ThorCamDriver
from src.models import EmergencyStopError, ScatterSpot, SpotStatus, WorkflowPhase
from src.sim_world import VirtualSampleWorld


def test_auto_aligner_recovers_offset_emitter() -> None:
    world = VirtualSampleWorld(seed=1)
    world.populate_default_sample()
    stage = StageFC401(AppConfig().stage, sim_world=world, sim_time_scale=0.0)
    ph = PicoHarp300Driver(AppConfig().picoharp, sim_world=world, sim_time_scale=0.0, seed=2)
    stage.connect()
    ph.connect()

    # Emitter 0 is at scatter (0,0) with PL offset (0.15, -0.10)
    res = AutoAligner.align_spot(stage, ph, 0.0, 0.0, search_radius_um=0.8, coarse_step_um=0.2, fine_step_um=0.05)
    assert res.success is True
    assert abs(res.aligned_x_um - 0.15) < 0.12
    assert abs(res.aligned_y_um - (-0.10)) < 0.12


def test_nearest_neighbor_ordering() -> None:
    spots = [
        ScatterSpot(1, 100.0, 0.0, 0, 0, 1000, 1.0),
        ScatterSpot(2, 10.0, 0.0, 0, 0, 1000, 1.0),
        ScatterSpot(3, 25.0, 0.0, 0, 0, 1000, 1.0),
    ]
    ordered = WorkflowEngine.order_spots_nearest_neighbor(spots, (0.0, 0.0))
    assert [s.spot_id for s in ordered] == [2, 3, 1]


def test_full_pipeline_with_pauses_and_estop() -> None:
    world = VirtualSampleWorld(seed=42)
    world.populate_default_sample()
    cfg = AppConfig()
    cfg.workflow.enable_dispense_step = False
    cfg.workflow.screen_chunk_s = 3.0
    cfg.workflow.screen_max_s = 6.0
    cfg.workflow.deep_measure_s = 6.0

    stage = StageFC401(cfg.stage, sim_world=world, sim_time_scale=0.0)
    disp = DispenserSC210(cfg.dispenser, sim_world=world, sim_time_scale=0.0)
    cam = ThorCamDriver(cfg.camera, cfg.calibration, sim_world=world, seed=3)
    ph = PicoHarp300Driver(cfg.picoharp, sim_world=world, sim_time_scale=0.0, seed=4)
    for hw in (stage, disp, cam, ph):
        hw.connect()
    stage.set_needle_interlock(lambda: disp.needle_retracted)

    pauses: list[WorkflowPhase] = []

    def resume_hook(phase: WorkflowPhase, _msg: str) -> bool:
        pauses.append(phase)
        return True

    engine = WorkflowEngine(cfg, stage, disp, cam, ph)
    stitched, spots = engine.run_full_pipeline(wait_for_resume=resume_hook)
    assert pauses == [WorkflowPhase.WAIT_RED_LASER, WorkflowPhase.WAIT_EXCITATION_LASER]
    assert stitched.tile_count >= 1
    sp_spots = [s for s in spots if s.status == SpotStatus.SINGLE_PHOTON]
    mp_spots = [s for s in spots if s.status == SpotStatus.MULTI_PHOTON]
    low_spots = [s for s in spots if s.status == SpotStatus.LOW_SIGNAL]
    assert len(sp_spots) == 3
    assert len(mp_spots) == 2
    assert len(low_spots) == 1

    # Emergency stop cancels cleanly and is NOT silently cleared by run_full_pipeline()
    engine.request_stop(emergency=True)
    with pytest.raises(EmergencyStopError):
        engine.run_scatter_scan_only()
    with pytest.raises(EmergencyStopError):
        engine.run_full_pipeline()


def test_workflow_unmeasured_spot_time_weighting_and_analysis_regressions() -> None:
    import math
    import struct
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    import numpy as np

    from src.analysis.g2_analyzer import G2Analyzer
    from src.analysis.tttr_correlator import correlate_t2_timestamps, read_ptu_t2
    from src.models import ExcitationMode

    class _DummyStage:
        is_connected = True

        def get_position_um(self):
            return (0.0, 0.0)

        def move_abs_um(self, x, y, wait=True, stop_event=None):
            return (x, y)

        def stop(self, emergency=False):
            pass

        def reset_stop(self):
            pass

    class _NoAcqPH:
        def get_count_rates(self):
            return (500.0, 500.0)

        def acquire_histogram(self, d, stop_event=None):
            raise AssertionError("acquire_histogram must not run when screen_max_s <= 0")

    cfg0 = AppConfig()
    cfg0.workflow.screen_max_s = 0.0
    cfg0.workflow.deep_measure_s = 0.0
    cfg0.workflow.min_signal_cps = 100.0
    cfg0.workflow.align_search_radius_um = 0.0
    cfg0.workflow.align_fine_step_um = 0.0
    out0 = WorkflowEngine(cfg0, _DummyStage(), None, None, _NoAcqPH()).run_single_photon_search_only(
        [ScatterSpot(1, 0.0, 0.0, 0.0, 0.0, 1000.0, 1.0)]
    )
    assert out0[0].status == SpotStatus.SKIPPED
    assert out0[0].status != SpotStatus.MULTI_PHOTON

    class _VarRatePH:
        def __init__(self) -> None:
            self.calls = 0

        def get_count_rates(self):
            return (500.0, 500.0)

        def acquire_histogram(self, duration_s, stop_event=None):
            self.calls += 1
            tau = np.arange(-20.0, 21.0, 1.0)
            cnt = np.full_like(tau, 10.0)
            cnt[20] = 6.0  # inconclusive so both chunks execute
            rate = 1000.0 if self.calls == 1 else 5000.0
            return tau, cnt, rate, rate

    cfg_w = AppConfig()
    cfg_w.workflow.screen_chunk_s = 3.0
    cfg_w.workflow.screen_max_s = 4.0
    cfg_w.workflow.deep_measure_s = 4.0
    cfg_w.workflow.min_signal_cps = 100.0
    cfg_w.workflow.align_search_radius_um = 0.0
    cfg_w.workflow.align_fine_step_um = 0.0
    out_w = WorkflowEngine(cfg_w, _DummyStage(), None, None, _VarRatePH()).run_single_photon_search_only(
        [ScatterSpot(1, 0.0, 0.0, 0.0, 0.0, 1000.0, 1.0)]
    )
    assert out_w[0].g2_result is not None
    assert out_w[0].g2_result.ch0_cps == pytest.approx(2000.0, abs=1e-6)

    cfg_bad = AppConfig()
    cfg_bad.workflow.screen_chunk_s = 0.0
    cfg_bad.workflow.screen_max_s = 3.0
    cfg_bad.workflow.min_signal_cps = 100.0
    cfg_bad.workflow.align_search_radius_um = 0.0
    cfg_bad.workflow.align_fine_step_um = 0.0
    with pytest.raises(ValueError):
        WorkflowEngine(cfg_bad, _DummyStage(), None, None, _VarRatePH()).run_single_photon_search_only(
            [ScatterSpot(1, 0.0, 0.0, 0.0, 0.0, 1000.0, 1.0)]
        )

    # G2Analyzer: NaN/inf/negative sanitized cleanly, flat multi-photon fit kept, asymmetric pulsed unclipped
    tau = np.arange(-10.0, 11.0, 1.0)
    assert G2Analyzer.analyze_histogram(tau, np.full_like(tau, np.nan), 0, 0, 1).decision == "low_signal"
    assert G2Analyzer.analyze_histogram(tau, np.full_like(tau, np.inf), 0, 0, 1).decision == "low_signal"
    assert (
        G2Analyzer.analyze_histogram(
            tau, np.full_like(tau, 20.0), 0, 0, 1, ExcitationMode.PULSED, pulse_period_ns=float("inf")
        ).decision
        == "low_signal"
    )
    tau_long = np.arange(-100.0, 101.0, 1.0)
    flat_clean = 400.0 * (1.0 - 0.04 * np.exp(-np.abs(tau_long) / 7.5))
    res_flat = G2Analyzer.analyze_histogram(tau_long, flat_clean, 30000.0, 30000.0, 5.0, ExcitationMode.CW)
    assert res_flat.g2_zero == pytest.approx(0.96, abs=0.02)
    assert res_flat.lifetime_ns == pytest.approx(7.5, abs=0.5)
    assert res_flat.decision == "multi_photon"

    t_asym = np.arange(-12.5, 61.0, 0.5)
    c_asym = np.array([100.0 * math.exp(-0.5 * ((t - round(t / 12.5) * 12.5) / 1.0) ** 2) for t in t_asym])
    c_asym[np.abs(t_asym) < 5.0] *= 0.5
    res_asym = G2Analyzer.analyze_histogram(t_asym, c_asym, 10000, 10000, 5.0, ExcitationMode.PULSED, pulse_period_ns=12.5)
    assert res_asym.g2_zero == pytest.approx(0.50, abs=0.01)

    # TTTR correlator int64 precision at t = 20,000 s (> 9,007 s float64 threshold)
    base = 20_000_000_000_000_000
    t0 = np.array([base], dtype=np.int64)
    t1 = np.array([base - 1500, base - 501, base - 500, base + 500, base + 501, base + 1500], dtype=np.int64)
    _, cnt = correlate_t2_timestamps(t0, t1, max_lag_ns=2.0, bin_ns=1.0)
    assert int(cnt.sum()) == 6 and cnt.tolist() == [0, 2, 1, 2, 1]

    with tempfile.TemporaryDirectory() as d:
        bad_ptu = Path(d) / "bad.ptu"
        bad_hdr = b"PQTTTR\x00\x00" + b"1.0.00\x00\x00"
        bad_hdr += b"BadStr".ljust(32, b"\x00") + struct.pack("<iIq", -1, 0x4001FFFF, -5)
        bad_ptu.write_bytes(bad_hdr)
        with pytest.raises(ValueError):
            read_ptu_t2(bad_ptu)

    # main.py CLI safety validations
    for bad_args in (["--sim", "--hardware"], ["--config", "definitely_missing_xyz.json"], ["--t2-bin", "0"]):
        proc = subprocess.run([sys.executable, "main.py", *bad_args], capture_output=True, text=True)
        assert proc.returncode != 0
