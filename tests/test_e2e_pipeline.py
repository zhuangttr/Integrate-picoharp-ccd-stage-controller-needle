from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import AppConfig
from src.core.workflow_engine import WorkflowEngine
from src.drivers.dispenser_sc210 import DispenserSC210
from src.drivers.picoharp300 import PicoHarp300Driver
from src.drivers.stage_fc401 import StageFC401
from src.drivers.thorcam import ThorCamDriver
from src.io.session_store import SessionStore
from src.models import EmergencyStopError, SpotStatus
from src.sim_world import VirtualSampleWorld


def _make_sim_stack(
    tmp_path: Path,
    *,
    excitation_mode: str = "cw",
    enable_dispense: bool = True,
    populate_default: bool = True,
):
    cfg = AppConfig()
    cfg.output_root = str(tmp_path)
    cfg.stage.simulation = True
    cfg.dispenser.simulation = True
    cfg.camera.simulation = True
    cfg.picoharp.simulation = True
    cfg.picoharp.excitation_mode = excitation_mode
    cfg.workflow.screen_chunk_s = 1.0
    cfg.workflow.screen_max_s = 2.0
    cfg.workflow.deep_measure_s = 4.0
    cfg.workflow.enable_dispense_step = enable_dispense
    cfg.workflow.pause_for_red_laser = False
    cfg.workflow.pause_for_excitation_laser = False
    cfg.workflow.dispense_rows = 2
    cfg.workflow.dispense_cols = 2
    cfg.workflow.dispense_origin_x_um = 0.0
    cfg.workflow.dispense_origin_y_um = 0.0
    cfg.workflow.dispense_pitch_x_um = 40.0
    cfg.workflow.dispense_pitch_y_um = 40.0
    cfg.workflow.scan_x_min_um = -15.0
    cfg.workflow.scan_x_max_um = 95.0
    cfg.workflow.scan_y_min_um = -15.0
    cfg.workflow.scan_y_max_um = 55.0

    world = VirtualSampleWorld(seed=42)
    if populate_default:
        world.populate_default_sample()

    stage = StageFC401(cfg.stage, sim_world=world, sim_time_scale=0.001)
    disp = DispenserSC210(cfg.dispenser, sim_world=world, sim_time_scale=0.001)
    cam = ThorCamDriver(cfg.camera, cfg.calibration, sim_world=world, seed=42)
    ph = PicoHarp300Driver(cfg.picoharp, sim_world=world, sim_time_scale=0.003, seed=42)

    for hw in (stage, disp, cam, ph):
        hw.connect()
    stage.set_needle_interlock(lambda: disp.needle_retracted)
    return cfg, world, stage, disp, cam, ph


def test_e2e_full_4step_cw_pipeline_and_red_marked_outputs(tmp_path: Path) -> None:
    cfg, world, stage, disp, cam, ph = _make_sim_stack(
        tmp_path,
        excitation_mode="cw",
        enable_dispense=True,
        populate_default=True,
    )
    try:
        # Verify Sync Divider = 1 ("None") is enforced for photon correlation
        assert ph.sync_divider == 1

        with SessionStore(tmp_path) as store:
            engine = WorkflowEngine(cfg, stage, disp, cam, ph, session_store=store)
            stitched_map, spots = engine.run_full_pipeline()
            store.flush(timeout=20.0)

            assert stitched_map is not None
            assert stitched_map.image.ndim == 2
            assert len(spots) >= 3

            sp_spots = [s for s in spots if s.status == SpotStatus.SINGLE_PHOTON]
            assert len(sp_spots) >= 3, f"Expected >=3 single-photon emitters, got {len(sp_spots)}"
            for sp in sp_spots:
                assert sp.g2_result is not None
                assert sp.g2_result.g2_zero < cfg.workflow.single_photon_threshold

            # Verify output files: annotated red-marker PNG, 16-bit TIFF, CSV, checkpoint JSON
            annotated_png = store.maps_dir / "annotated_single_photon_map.png"
            raw_tif = store.maps_dir / "stitched_map.tif"
            csv_path = store.session_dir / "single_photon_candidates.csv"
            ckpt_path = store.session_dir / "checkpoint.json"

            assert annotated_png.exists() and annotated_png.stat().st_size > 1024
            assert raw_tif.exists() and raw_tif.stat().st_size > 1024
            assert csv_path.exists()
            assert ckpt_path.exists()

            # Verify prominent red marker pixels exist in the annotated PNG
            rgb = np.asarray(Image.open(annotated_png).convert("RGB"))
            red_mask = (rgb[:, :, 0] > 200) & (rgb[:, :, 1] < 80) & (rgb[:, :, 2] < 80)
            assert int(red_mask.sum()) > 100, "Annotated PNG must contain prominent RED markers"

            # Verify CSV contains confirmed single-photon rows
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            sp_rows = [r for r in rows if r.get("status") == SpotStatus.SINGLE_PHOTON.value]
            assert len(sp_rows) == len(sp_spots)

            # Verify checkpoint JSON parses cleanly
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            assert ckpt["spot_count"] == len(spots)

        # Safety check: needle must remain retracted after workflow completion
        assert disp.needle_retracted is True
    finally:
        for hw in (stage, disp, cam, ph):
            hw.disconnect()


def test_e2e_pulsed_mode_pipeline(tmp_path: Path) -> None:
    cfg, world, stage, disp, cam, ph = _make_sim_stack(
        tmp_path,
        excitation_mode="pulsed",
        enable_dispense=False,
        populate_default=True,
    )
    try:
        assert ph.sync_divider == 1
        engine = WorkflowEngine(cfg, stage, disp, cam, ph, session_store=None)
        stitched_map, spots = engine.run_full_pipeline()

        assert stitched_map is not None
        sp_spots = [s for s in spots if s.status == SpotStatus.SINGLE_PHOTON]
        assert len(sp_spots) >= 3
        for sp in sp_spots:
            assert sp.g2_result is not None
            assert sp.g2_result.excitation_mode.value == "pulsed"
            assert sp.g2_result.g2_zero < 0.5
    finally:
        for hw in (stage, disp, cam, ph):
            hw.disconnect()


def test_e2e_estop_interrupts_mid_workflow_safely(tmp_path: Path) -> None:
    cfg, world, stage, disp, cam, ph = _make_sim_stack(
        tmp_path,
        excitation_mode="cw",
        enable_dispense=True,
        populate_default=True,
    )
    try:
        engine = WorkflowEngine(cfg, stage, disp, cam, ph)

        def trigger_estop() -> None:
            time.sleep(0.05)
            engine.request_stop(emergency=True)

        t = threading.Thread(target=trigger_estop, daemon=True)
        t.start()

        with pytest.raises(EmergencyStopError):
            engine.run_full_pipeline()

        t.join(timeout=2.0)
        assert disp.needle_retracted is True
    finally:
        for hw in (stage, disp, cam, ph):
            hw.disconnect()
