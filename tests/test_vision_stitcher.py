from __future__ import annotations

import numpy as np
import pytest

from src.config import CameraConfig
from src.drivers.thorcam import ThorCamDriver
from src.models import CalibrationModel
from src.sim_world import VirtualSampleWorld
from src.vision.scatter_stitcher import ScatterStitcher


def test_tile_grid_stitching_and_spot_detection() -> None:
    world = VirtualSampleWorld(seed=7)
    world.populate_default_sample()
    cal = CalibrationModel(
        laser_center_px=(320.0, 240.0),
        pixel_to_stage_matrix=((0.10, 0.0), (0.0, 0.10)),
        image_width_px=640,
        image_height_px=480,
    )
    cam = ThorCamDriver(CameraConfig(simulation=True), cal, sim_world=world, seed=123)
    cam.connect()

    tiles = ScatterStitcher.compute_tile_grid(-20.0, 100.0, -20.0, 60.0, cal, overlap_ratio=0.2)
    assert len(tiles) >= 4

    frames = [cam.capture_frame(pt.x_um, pt.y_um) for pt in tiles]
    stitched = ScatterStitcher.stitch_frames(frames, cal)
    assert stitched.tile_count == len(frames)
    assert stitched.image.dtype == np.uint16

    spots = ScatterStitcher.detect_scatter_spots(stitched, sigma_threshold=5.0, min_separation_um=3.0)
    assert len(spots) == len(world.emitters)

    for em in world.emitters:
        dists = [np.hypot(sp.stage_x_um - em.x_um, sp.stage_y_um - em.y_um) for sp in spots]
        assert min(dists) < 0.5


def test_affine_calibration_recovery() -> None:
    true_m = np.array([[0.098, -0.012], [0.015, 0.102]])
    laser_center = (315.0, 245.0)
    px_pts = [(100.0, 100.0), (500.0, 120.0), (140.0, 400.0), (520.0, 390.0)]
    st_pts = []
    for u, v in px_pts:
        dx, dy = true_m @ np.array([u - laser_center[0], v - laser_center[1]])
        st_pts.append((10.0 + float(dx), -5.0 + float(dy)))

    recovered = ScatterStitcher.calibrate_affine_from_points(px_pts, st_pts, laser_center, (480, 640))
    rec_m = np.array(recovered.pixel_to_stage_matrix)
    assert np.allclose(rec_m, true_m, atol=1e-4)


def test_auto_pixel_calibrator_recovers_rotated_flipped_matrix_and_tile_layout() -> None:
    from src.config import StageConfig
    from src.drivers.stage_fc401 import StageFC401
    from src.sim_world import VirtualEmitter
    from src.vision.auto_calibrator import AutoPixelCalibrator

    world = VirtualSampleWorld(seed=99)
    world.emitters = [
        VirtualEmitter(-8.0, -5.0, 22000.0, 1.0),
        VirtualEmitter(6.0, 7.0, 25000.0, 1.2),
        VirtualEmitter(-4.0, 10.0, 18000.0, 0.9),
        VirtualEmitter(12.0, -6.0, 20000.0, 1.1),
    ]
    # True rotated & Y-flipped optical calibration (1280x1024 camera)
    true_m = ((0.18, -0.025), (-0.020, -0.175))
    true_cal = CalibrationModel(
        laser_center_px=(640.0, 512.0),
        pixel_to_stage_matrix=true_m,
        image_width_px=1280,
        image_height_px=1024,
    )
    stage = StageFC401(StageConfig(simulation=True, settle_ms=1), sim_world=world, sim_time_scale=0.0)
    cam = ThorCamDriver(
        CameraConfig(simulation=True, width_px=1280, height_px=1024),
        true_cal,
        sim_world=world,
        seed=55,
    )
    stage.connect()
    cam.connect()
    stage.move_abs_um(2.0, -1.0)

    # Start from wrong default calibration (640x480, 0.10 um/px)
    wrong_cal = CalibrationModel()
    res = AutoPixelCalibrator.calibrate_live(stage, cam, wrong_cal, step_um=15.0)
    rec_m = np.array(res.calibration.pixel_to_stage_matrix)
    assert np.allclose(rec_m, np.array(true_m), atol=0.005)
    assert (res.calibration.image_width_px, res.calibration.image_height_px) == (1280, 1024)
    assert stage.get_position_um() == pytest.approx((2.0, -1.0), abs=1e-6)

    # Edge-to-edge layout check: 500x400 um with ~230x179 um FOV @ 15% overlap -> minimal 3x3 tiles
    layout = ScatterStitcher.estimate_tile_layout(0.0, 500.0, 0.0, 400.0, res.calibration, overlap_ratio=0.15)
    assert layout["nx"] == 3
    assert layout["ny"] == 3
    assert layout["total_tiles"] == 9
    stage.disconnect()
    cam.disconnect()


def test_inverted_high_mag_two_spots_never_double_counted() -> None:
    """Reproduces real DCC1545M high-mag inverted-X setup: 2 true spots must be detected as 2, not 4."""
    from src.config import AppConfig
    from src.core.workflow_engine import WorkflowEngine
    from src.drivers.stage_fc401 import StageFC401
    from src.sim_world import VirtualEmitter

    world = VirtualSampleWorld(seed=12)
    # Two bright spots 5 um apart (like the real fiber scatter photo)
    world.emitters = [
        VirtualEmitter(0.0, 0.0, 24000.0, 0.6),
        VirtualEmitter(5.0, 0.0, 26000.0, 0.7),
    ]
    # True optical calibration: high mag (-0.037 um/px X-inverted, +0.037 um/px Y) on 1280x1024
    true_cal = CalibrationModel(
        laser_center_px=(640.0, 512.0),
        pixel_to_stage_matrix=((-0.037, 0.0), (0.0, 0.037)),
        image_width_px=1280,
        image_height_px=1024,
    )

    cfg = AppConfig()
    cfg.camera.width_px = 1280
    cfg.camera.height_px = 1024
    cfg.camera.overlap_ratio = 0.10
    cfg.workflow.scan_mode = "tile_grid"
    cfg.workflow.scan_tiles_x = 3
    cfg.workflow.scan_tiles_y = 1
    cfg.workflow.auto_calibrate_before_scan = True
    cfg.workflow.cal_step_um = 5.0
    cfg.workflow.min_spot_separation_um = 1.5
    # Intentionally start AppConfig with wrong default calibration (+0.10 um/px, 640x480)
    cfg.calibration = CalibrationModel()

    stage = StageFC401(cfg.stage, sim_world=world, sim_time_scale=0.0)
    cam = ThorCamDriver(cfg.camera, true_cal, sim_world=world, seed=13)
    stage.connect()
    cam.connect()
    stage.move_abs_um(2.5, 0.0)

    # Keep camera's internal rendering truth separate while WorkflowEngine updates cfg.calibration
    class _RealLikeCam:
        def __init__(self, inner: ThorCamDriver) -> None:
            self._inner = inner
            self.calibration = cfg.calibration

        def capture_frame(self, sx: float, sy: float):
            return self._inner.capture_frame(sx, sy)

    engine = WorkflowEngine(cfg, stage, None, _RealLikeCam(cam), None)
    stitched, spots = engine.run_scatter_scan_only()

    assert engine.calibration_verified is True
    assert stitched.tile_count == 3
    assert cfg.calibration.pixel_to_stage_matrix[0][0] == pytest.approx(-0.037, abs=0.003)
    assert len(spots) == 2
    stage.disconnect()
    cam.disconnect()
