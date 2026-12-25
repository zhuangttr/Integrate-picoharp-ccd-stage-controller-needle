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


def test_stitcher_and_calibrator_edge_cases() -> None:
    from src.models import CameraFrame, StitchedMap
    from src.vision.auto_calibrator import AutoPixelCalibrator

    # um_per_px <= 0 rejected explicitly
    with pytest.raises(ValueError):
        ScatterStitcher.detect_scatter_spots(StitchedMap(np.zeros((16, 16), dtype=np.uint16), 0, 10, 0, 10, 0.0))

    # Interior tile shifted by reg_dx=+10 px inside a 3-tile canvas must not be clipped at fixed ROI edge
    cal = CalibrationModel(
        laser_center_px=(50.0, 50.0),
        pixel_to_stage_matrix=((1.0, 0.0), (0.0, 1.0)),
        image_width_px=100,
        image_height_px=100,
    )
    im1 = np.full((100, 100), 100.0, dtype=np.float32)
    im1[45:55, 70:80] = 5000.0
    im2 = np.full((100, 100), 100.0, dtype=np.float32)
    im2[45:55, 10:20] = 5000.0  # overlaps im1 shifted -10 px -> reg_dx = +10 px
    im2[45:55, 92:98] = 8000.0  # moves from global 142..148 to 152..158 (inside 200-px canvas)
    im3 = np.full((100, 100), 100.0, dtype=np.float32)
    stm = ScatterStitcher.stitch_frames(
        [
            CameraFrame(im1, 0.0, 0.0, 30.0, 0.0),
            CameraFrame(im2, 50.0, 0.0, 30.0, 1.0),
            CameraFrame(im3, 100.0, 0.0, 30.0, 2.0),
        ],
        cal,
    )
    assert int(stm.image[50, 152:159].max()) > 500

    # NaN image and tiny 6x6 image must return cleanly without NaN peak or wrapped slice
    nan_img = np.full((64, 64), 10.0)
    nan_img[10, 10] = np.nan
    assert AutoPixelCalibrator.measure_pixel_shift(nan_img, nan_img) == ((0.0, 0.0), 0.0)

    s6 = np.zeros((6, 6), dtype=np.float64)
    s6[2, 2] = 100.0
    s6[3, 3] = 50.0
    (du6, dv6), resp6 = AutoPixelCalibrator.measure_pixel_shift(s6, s6)
    assert abs(du6) < 0.5 and abs(dv6) < 0.5 and resp6 > 0.5

    # Soft-limit-clamped zero-displacement move must be skipped rather than accepted as dS=(0,0)
    class _ClampedStage:
        def move_abs_um(self, x: float, y: float, wait: bool = True, stop_event=None):
            return (0.0, 0.0)

    class _DummyCam:
        def capture_frame(self, sx: float, sy: float):
            return CameraFrame(im1, sx, sy, 30.0, 0.0)

    with pytest.raises(RuntimeError):
        AutoPixelCalibrator._probe_axis_shift(_ClampedStage(), _DummyCam(), 0.0, 0.0, im1, "x", 5.0, 3.0, None)

    # Sub-pixel DFT shift sign & accuracy and template caching match
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    ref = 100.0 + 5000.0 * np.exp(-0.5 * ((xx - 60.0) ** 2 + (yy - 50.0) ** 2) / 4.0)
    mov = 100.0 + 5000.0 * np.exp(-0.5 * ((xx - 72.3) ** 2 + (yy - 43.6) ** 2) / 4.0)
    (du, dv), resp = AutoPixelCalibrator.measure_pixel_shift(ref, mov)
    assert du == pytest.approx(12.3, abs=0.1)
    assert dv == pytest.approx(-6.4, abs=0.1)
    assert resp > 0.95
    tpl = AutoPixelCalibrator._prepare_fft_template(ref)
    assert AutoPixelCalibrator._measure_shift_from_template(tpl, mov) == ((du, dv), resp)


def test_real_8bit_dark_field_detection_and_saturated_blob_merging() -> None:
    from pathlib import Path
    from src.models import StitchedMap
    from src.vision.auto_calibrator import AutoPixelCalibrator
    from src.vision.scatter_stitcher import ScatterStitcher

    # Synthetic 8-bit dark frame (med=1, max=3) -> 0 false spots
    rng = np.random.default_rng(7)
    dark = rng.choice([0, 1, 2], size=(1024, 1280), p=[0.05, 0.93, 0.02]).astype(np.uint16)
    dark[200, 300] = 3
    sm_dark = StitchedMap(dark, 0.0, 659.0, 0.0, 527.0, 0.5155, bit_depth=8)
    assert ScatterStitcher.detect_scatter_spots(sm_dark, max_spots=200, fiber_band_only=False) == []
    assert ScatterStitcher.detect_scatter_spots(sm_dark, max_spots=200, fiber_band_only=True) == []

    # Synthetic 8-bit dark background + 1 wide saturated double-lobed blob (255) + 2 faint spots (max=6, max=9)
    scene = np.full((1024, 3000), 1, dtype=np.uint16)
    yy, xx = np.mgrid[0:1024, 0:3000]
    blob = 260.0 * np.exp(-0.5 * ((xx - 800.0) ** 2 + (yy - 500.0) ** 2) / (18.0 ** 2))
    blob += 260.0 * np.exp(-0.5 * ((xx - 826.0) ** 2 + (yy - 500.0) ** 2) / (18.0 ** 2))
    faint1 = 5.0 * np.exp(-0.5 * ((xx - 1600.0) ** 2 + (yy - 502.0) ** 2) / (5.0 ** 2))
    faint2 = 8.0 * np.exp(-0.5 * ((xx - 2400.0) ** 2 + (yy - 505.0) ** 2) / (5.0 ** 2))
    scene = np.clip(np.rint(scene + blob + faint1 + faint2), 0, 255).astype(np.uint16)
    sm_scene = StitchedMap(scene, 0.0, 2999 * 0.5155, 0.0, 1023 * 0.5155, 0.5155, bit_depth=8)
    for fb in (False, True):
        found = ScatterStitcher.detect_scatter_spots(
            sm_scene, sigma_threshold=5.0, min_separation_um=3.0, max_spots=200, fiber_band_only=fb, sort_by_x=True
        )
        assert len(found) == 3
        assert abs(found[0].map_px_x - 813.0) < 3.0 and abs(found[0].map_px_y - 500.0) < 2.0
        assert found[0].scatter_intensity > 240.0
        assert abs(found[1].map_px_x - 1600.0) < 4.0
        assert abs(found[2].map_px_x - 2400.0) < 4.0

    # Narrow overlap strip (62 px wide) background sigma adaptation preserves correlation peak
    strip_ref = np.full((512, 62), 1.0, dtype=np.float32)
    ys, xs = np.mgrid[0:512, 0:62].astype(np.float32)
    strip_ref += 120.0 * np.exp(-0.5 * ((xs - 28.0) ** 2 + (ys - 240.0) ** 2) / 9.0)
    strip_mov = np.roll(strip_ref, 5, axis=1)
    (sdx, sdy), sresp = AutoPixelCalibrator.measure_overlap_shift(strip_ref, strip_mov)
    assert sdx == pytest.approx(5.0, abs=0.2) and abs(sdy) < 0.2 and sresp > 0.9

    # Verify real session TIFFs if present on this machine
    dark_tif = Path("sessions/session_20261221_202830_948190/maps/stitched_map.tif")
    real_tif = Path("sessions/session_20261221_203238_409005/maps/stitched_map.tif")
    if dark_tif.is_file() and real_tif.is_file():
        from PIL import Image

        arr_d = np.asarray(Image.open(dark_tif))
        sm_d = StitchedMap(arr_d, 0.0, (arr_d.shape[1] - 1) * 0.5155, 0.0, (arr_d.shape[0] - 1) * 0.5155, 0.5155, bit_depth=8)
        assert ScatterStitcher.detect_scatter_spots(sm_d, max_spots=200, fiber_band_only=False) == []
        assert ScatterStitcher.detect_scatter_spots(sm_d, max_spots=200, fiber_band_only=True) == []

        arr_r = np.asarray(Image.open(real_tif))
        sm_r = StitchedMap(arr_r, 0.0, (arr_r.shape[1] - 1) * 0.5155, 0.0, (arr_r.shape[0] - 1) * 0.5155, 0.5155, bit_depth=8)
        for fb in (False, True):
            sp_r = ScatterStitcher.detect_scatter_spots(sm_r, max_spots=200, fiber_band_only=fb, sort_by_x=True)
            assert len(sp_r) == 3
            assert abs(sp_r[0].map_px_x - 3789.0) < 3.0 and abs(sp_r[0].map_px_y - 485.0) < 3.0
            assert sp_r[0].scatter_intensity > 240.0
            assert abs(sp_r[1].map_px_x - 4955.0) < 10.0
            assert abs(sp_r[2].map_px_x - 5738.0) < 10.0


def test_single_frame_horizontal_fiber_band_detection_and_zero_overlap_stitch() -> None:
    from src.models import CameraFrame

    cal = CalibrationModel(
        laser_center_px=(640.0, 512.0),
        pixel_to_stage_matrix=((0.52, 0.0), (0.0, 0.52)),
        image_width_px=1280,
        image_height_px=1024,
    )
    img = np.full((1024, 1280), 40.0, dtype=np.float32)
    yy, xx = np.mgrid[0:1024, 0:1280].astype(np.float32)
    # Horizontal nanofiber line at y=500 with two bright QDs, plus one off-fiber dust spot at y=100
    img += 12.0 * np.exp(-0.5 * ((yy - 500.0) / 3.0) ** 2)
    img += 3000.0 * np.exp(-0.5 * ((xx - 300.0) ** 2 + (yy - 500.0) ** 2) / 9.0)
    img += 2500.0 * np.exp(-0.5 * ((xx - 900.0) ** 2 + (yy - 502.0) ** 2) / 9.0)
    img += 4000.0 * np.exp(-0.5 * ((xx - 600.0) ** 2 + (yy - 100.0) ** 2) / 9.0)  # off-fiber dust

    frame = CameraFrame(image=img.astype(np.uint16), stage_x_um=100.0, stage_y_um=20.0, exposure_ms=30.0, timestamp=0.0)
    spots, band = ScatterStitcher.detect_spots_in_frame(
        frame, cal, sigma_threshold=5.0, min_separation_um=3.0, fiber_band_only=True, fiber_band_half_px=120
    )
    assert band is not None and band[0] < 500 < band[1]
    assert len(spots) == 2  # off-fiber dust at y=100 is excluded!
    xs = sorted(sp.map_px_x for sp in spots)
    assert xs[0] == pytest.approx(300.0, abs=0.5)
    assert xs[1] == pytest.approx(900.0, abs=0.5)
    # Stage X matches calibration X = S + 0.52 * (u - 640)
    sxs = sorted(sp.stage_x_um for sp in spots)
    assert sxs[0] == pytest.approx(100.0 + 0.52 * (300.0 - 640.0), abs=0.5)
    assert sxs[1] == pytest.approx(100.0 + 0.52 * (900.0 - 640.0), abs=0.5)

    # Zero-overlap horizontal 3x1 tile grid steps cleanly by exact FOV width with zero overlap
    tiles = ScatterStitcher.compute_adjacent_tile_grid(0.0, 0.0, 3, 1, cal, overlap_ratio=0.0, anchor="center")
    assert len(tiles) == 3
    assert tiles[1].x_um - tiles[0].x_um == pytest.approx(1280.0 * 0.52, abs=1e-3)
    assert tiles[2].y_um == pytest.approx(0.0, abs=1e-6)
    frames_1d = [CameraFrame(img.astype(np.uint16), pt.x_um, pt.y_um, 30.0, 0.0) for pt in tiles]
    stitched_1d = ScatterStitcher.stitch_frames(frames_1d, cal)
    assert stitched_1d.tile_count == 3
    assert stitched_1d.image.shape[0] == 1024
    assert stitched_1d.image.shape[1] >= 1280 * 3 - 2


def test_auto_full_x_stage_limit_panorama_and_ridge_guard(tmp_path) -> None:
    """Verify A (live FOV) -> B (stage limits) -> B/A tile count -> seamless stitch -> CSV coordinate recording."""
    from src.config import AppConfig
    from src.core.workflow_engine import WorkflowEngine
    from src.drivers.stage_fc401 import StageFC401
    from src.io.session_store import SessionStore
    from src.models import StitchedMap
    from src.sim_world import VirtualEmitter
    from src.vision.auto_calibrator import AutoPixelCalibrator

    # 1) Ridge guard: uniform horizontal glowing fiber must NOT cause spurious horizontal shift
    yy, xx = np.mgrid[0:256, 0:96].astype(np.float32)
    fiber_ref = 40.0 + 25.0 * np.exp(-0.5 * ((yy - 128.0) / 3.0) ** 2)
    fiber_mov = 40.0 + 25.0 * np.exp(-0.5 * ((yy - 125.0) / 3.0) ** 2)
    (rdu, rdv), _rresp = AutoPixelCalibrator.measure_overlap_shift(fiber_ref, fiber_mov)
    assert abs(rdu) < 1e-6  # no false horizontal ridge slide
    assert rdv == pytest.approx(-3.0, abs=0.4)  # vertical fiber alignment still detected

    # 2) Full A -> B -> B/A workflow across stage X limits [-1200, +1200] um at fixed Y = 45 um
    world = VirtualSampleWorld(seed=31)
    true_emitters = [
        VirtualEmitter(-900.0, 45.0, 26000.0, 1.5),
        VirtualEmitter(-300.0, 46.0, 24000.0, 1.5),
        VirtualEmitter(250.0, 44.5, 25000.0, 1.5),
        VirtualEmitter(950.0, 45.0, 28000.0, 1.5),
    ]
    world.emitters = list(true_emitters)

    true_cal = CalibrationModel(
        laser_center_px=(640.0, 512.0),
        pixel_to_stage_matrix=((-0.52, 0.0), (0.0, 0.52)),
        image_width_px=1280,
        image_height_px=1024,
    )
    cfg = AppConfig()
    cfg.stage.x_min_um = -1200.0
    cfg.stage.x_max_um = 1200.0
    cfg.stage.y_min_um = -500.0
    cfg.stage.y_max_um = 500.0
    cfg.camera.width_px = 1280
    cfg.camera.height_px = 1024
    cfg.camera.overlap_ratio = 0.05
    cfg.workflow.scan_mode = "auto_full_x"
    cfg.workflow.auto_calibrate_before_scan = True
    cfg.workflow.cal_step_um = 20.0
    cfg.workflow.fiber_band_only = True
    cfg.workflow.fiber_band_half_px = 120
    cfg.workflow.min_spot_separation_um = 5.0
    # Start with wrong default calibration so Step A genuinely derives A from bright-spot shift + pixel count
    cfg.calibration = CalibrationModel()

    stage = StageFC401(cfg.stage, sim_world=world, sim_time_scale=0.0)
    cam = ThorCamDriver(cfg.camera, true_cal, sim_world=world, seed=32)
    stage.connect()
    cam.connect()
    # Start near +X limit (where +20 um would exceed soft limit; calibrator must safely probe -20 um!)
    stage.move_abs_um(1190.0, 45.0)

    class _RealLikeCam:
        def __init__(self, inner: ThorCamDriver) -> None:
            self._inner = inner
            self.calibration = cfg.calibration

        def capture_frame(self, sx: float, sy: float):
            return self._inner.capture_frame(sx, sy)

    with SessionStore(tmp_path / "sessions") as store:
        engine = WorkflowEngine(cfg, stage, None, _RealLikeCam(cam), None, session_store=store)
        stitched, spots = engine.run_scatter_scan_only()
        store.flush(timeout=15.0)

        assert engine.calibration_verified is True
        fov_x, _ = cfg.calibration.fov_um()
        assert fov_x == pytest.approx(1280.0 * 0.52, abs=10.0)
        # B = 2400 um, A = 665.6 um, overlap 5% -> 4 tiles
        assert stitched.tile_count == 4
        assert stitched.x_min_um <= -1195.0 and stitched.x_max_um >= 1195.0
        assert len(spots) == len(true_emitters)
        # Sorted left-to-right along fiber
        assert [sp.spot_id for sp in spots] == [1, 2, 3, 4]
        assert all(spots[i].stage_x_um < spots[i + 1].stage_x_um for i in range(len(spots) - 1))
        for em, sp in zip(true_emitters, spots):
            assert sp.stage_x_um == pytest.approx(em.x_um, abs=1.0)
            assert sp.stage_y_um == pytest.approx(em.y_um, abs=1.0)
        # Coordinates and annotated panorama automatically persisted
        assert (store.session_dir / "all_spots.csv").exists()
        assert (store.session_dir / "checkpoint.json").exists()
        assert (store.maps_dir / "stitched_map.tif").exists()
        assert (store.maps_dir / "annotated_single_photon_map.png").exists()

    stage.disconnect()
    cam.disconnect()

    # 3) Tilted-fiber tracking across wide stitched panorama (> 2048 px)
    w_wide, h_wide = 5120, 1024
    yy_w, xx_w = np.mgrid[0:h_wide, 0:w_wide].astype(np.float32)
    y_line = 420.0 + (160.0 / float(w_wide)) * xx_w
    wide_img = 50.0 + 18.0 * np.exp(-0.5 * ((yy_w - y_line) / 3.0) ** 2)
    qd_xs = [600.0, 1900.0, 3200.0, 4500.0]
    for qx in qd_xs:
        qy = 420.0 + (160.0 / float(w_wide)) * qx
        wide_img += 3500.0 * np.exp(-0.5 * ((xx_w - qx) ** 2 + (yy_w - qy) ** 2) / 9.0)
    # Off-fiber bright dust far from the tilted fiber
    wide_img += 5000.0 * np.exp(-0.5 * ((xx_w - 2500.0) ** 2 + (yy_w - 90.0) ** 2) / 9.0)
    wide_map = StitchedMap(wide_img.astype(np.uint16), 0.0, (w_wide - 1) * 0.52, 0.0, (h_wide - 1) * 0.52, 0.52, 4)
    wide_spots = ScatterStitcher.detect_scatter_spots(
        wide_map, sigma_threshold=5.0, min_separation_um=5.0, fiber_band_only=True, fiber_band_half_px=80, sort_by_x=True
    )
    assert len(wide_spots) == 4
    for qx, sp in zip(qd_xs, wide_spots):
        assert sp.map_px_x == pytest.approx(qx, abs=1.0)
