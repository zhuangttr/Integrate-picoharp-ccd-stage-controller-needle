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

    # Emergency stop cancels cleanly
    engine.request_stop(emergency=True)
    with pytest.raises(EmergencyStopError):
        engine.run_scatter_scan_only()
