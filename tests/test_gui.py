from __future__ import annotations

import os
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from src.config import AppConfig
from src.gui.calibration_dialog import CalibrationDialog
from src.gui.g2_canvas import G2Canvas
from src.gui.main_window import MainWindow
from src.gui.map_canvas import MapCanvas
from src.models import ExcitationMode, G2Result, ScatterSpot, SpotStatus, StitchedMap


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_map_canvas_red_markers_and_pick(qapp: QApplication) -> None:
    canvas = MapCanvas(show_toolbar=False)
    img = np.full((100, 120), 400, dtype=np.uint16)
    smap = StitchedMap(img, 0.0, 60.0, 0.0, 50.0, 0.5, tile_count=2)
    tau = np.linspace(-20.0, 20.0, 81)
    g2 = G2Result(tau, np.ones_like(tau), np.ones_like(tau), 0.14, 0.02, 3.0, True, "single_photon", 10.0, 1000, 20000, 20000, ExcitationMode.CW)
    spots = [
        ScatterSpot(1, 20.0, 25.0, 40.0, 50.0, 20000.0, 2.0, SpotStatus.SINGLE_PHOTON, 20.0, 25.0, 40000.0, g2),
        ScatterSpot(2, 45.0, 35.0, 90.0, 70.0, 25000.0, 2.5, SpotStatus.MULTI_PHOTON),
    ]
    canvas.set_map(smap, spots)
    assert canvas.single_photon_count == 1
    picked = canvas.pick_nearest_spot(20.2, 25.1)
    assert picked == 1
    assert canvas.pick_nearest_spot(58.0, 48.0) is None
    # update_stage_position keeps existing image/artists instead of clearing axes
    marker_before = canvas._stage_marker
    im_before = canvas._im_artist
    canvas.update_stage_position(12.5, 17.5)
    assert canvas._stage_marker is marker_before
    # set_map with same StitchedMap reuses imshow artist instead of rebuilding image
    canvas.set_map(smap, spots)
    assert canvas._im_artist is im_before
    # Right-click must not select spots
    from types import SimpleNamespace

    selected_ids: list[int] = []
    clicked_coords: list[tuple[float, float]] = []
    canvas.spot_selected.connect(selected_ids.append)
    canvas.coord_clicked.connect(lambda x, y: clicked_coords.append((x, y)))
    canvas._on_canvas_click(SimpleNamespace(button=3, inaxes=canvas.ax, xdata=20.0, ydata=25.0))
    assert selected_ids == []
    # Left-click on empty map emits coord_clicked
    canvas._on_canvas_click(SimpleNamespace(button=1, inaxes=canvas.ax, xdata=58.0, ydata=48.0))
    assert clicked_coords == [(58.0, 48.0)]
    # Wide strip (> 6:1) uses block-max downsampling and auto aspect without freezing
    wide_img = np.zeros((128, 6000), dtype=np.uint16)
    wide_img[64, 3000] = 50000
    wide_map = StitchedMap(wide_img, -15000.0, 15000.0, -320.0, 320.0, 5.0, tile_count=10)
    canvas.set_map(wide_map, [])
    assert canvas._im_artist.get_array().shape[1] <= 4096
    assert int(np.max(canvas._im_artist.get_array())) == 50000
    assert canvas.ax.get_aspect() == "auto"
    canvas.close()


def test_g2_canvas_calibration_and_main_window(qapp: QApplication, tmp_path) -> None:
    g2_canvas = G2Canvas()
    tau = np.linspace(-20.0, 20.0, 81)
    fit = 1.0 - 0.85 * np.exp(-np.abs(tau) / 3.0)
    g2_canvas.update_g2(G2Result(tau, fit, fit, 0.15, 0.03, 3.0, True, "single_photon", 10.0, 1200, 22000, 22000))
    data_line_before = g2_canvas._data_line
    fit_line_before = g2_canvas._fit_line
    assert "SINGLE PHOTON" in g2_canvas.ax.get_title()
    g2_canvas.update_g2(G2Result(tau, fit, fit, 0.42, 0.15, 3.0, False, "inconclusive", 10.0, 120, 5000, 5000))
    assert g2_canvas._data_line is data_line_before
    assert g2_canvas._fit_line is fit_line_before
    assert "INCONCLUSIVE" in g2_canvas.ax.get_title()
    assert "MULTI-PHOTON" not in g2_canvas.ax.get_title()
    g2_canvas.update_g2(G2Result(tau, fit, fit, float("nan"), float("nan"), 3.0, False, "low_signal", 10.0, 0, 50, 50))
    assert "LOW SIGNAL" in g2_canvas.ax.get_title()
    assert "N/A" in g2_canvas.ax.get_title()
    g2_canvas.close()

    from src.models import CalibrationModel

    dlg = CalibrationDialog()
    model = dlg.compute_calibration()
    assert model.um_per_px() == pytest.approx(0.10, abs=1e-4)
    dlg.points_table.item(0, 0).setText("")
    with pytest.raises(ValueError):
        dlg.compute_calibration()
    dlg.close()

    # Preserves custom rotated/scaled matrix when reopened
    custom_cal = CalibrationModel(
        laser_center_px=(300.0, 200.0),
        pixel_to_stage_matrix=((0.08, -0.02), (0.02, 0.08)),
    )
    dlg2 = CalibrationDialog(custom_cal)
    preserved = dlg2.compute_calibration()
    assert np.allclose(preserved.pixel_to_stage_matrix, custom_cal.pixel_to_stage_matrix, atol=1e-4)
    dlg2.close()

    cfg = AppConfig()
    cfg.output_root = str(tmp_path / "sessions")
    win = MainWindow(cfg)
    win.trigger_estop()
    assert "E-STOP" in win.status_label.text()
    assert win.control_panel.estop_reset_btn.isEnabled() is True
    win.reset_estop()
    assert win.control_panel.estop_reset_btn.isEnabled() is False

    # Reconnect must NOT silently clear E-STOP latch
    win.trigger_estop()
    win._reconnect_hardware_manual()
    assert win._estop_latched is True
    assert win.control_panel.estop_reset_btn.isEnabled() is True
    win.reset_estop()

    # Verify manual stage move + Corner A/B coordinate scan range + camera preview
    win._ensure_hardware(new_session=False)
    assert win.stage is not None
    win.stage.move_abs_um(-200.0, -50.0)
    win._register_current_corner("a")
    win.stage.move_abs_um(400.0, 150.0)
    win._register_current_corner("b")
    win.control_panel.apply_to_config(win.config)
    assert win.config.workflow.scan_mode == "bounds"
    assert win.config.workflow.scan_x_min_um == pytest.approx(-200.0)
    assert win.config.workflow.scan_x_max_um == pytest.approx(400.0)
    assert win.config.workflow.scan_y_min_um == pytest.approx(-50.0)
    assert win.config.workflow.scan_y_max_um == pytest.approx(150.0)

    # Verify raw & processed camera preview rendering + 12-bit saturation calculation + exposure lock + cache
    win._capture_single_preview()
    assert win.camera_preview.image_label.pixmap() is not None
    win.camera_preview.processed_chk.setChecked(True)
    assert "処理画像" in win.camera_preview.info_label.text()
    base_pix_before = win.camera_preview._base_pixmap
    win.camera_preview.resize(640, 480)
    assert win.camera_preview._base_pixmap is base_pix_before
    sat_img = np.zeros((32, 32), dtype=np.uint16)
    sat_img[0, 0] = 4095
    win.camera_preview.update_frame(sat_img, "12bit test", bit_depth=12)
    assert "飽和=1px" in win.camera_preview.info_label.text()
    # FC-401 fast safe pacing defaults & floor >= 20 ms, preserving higher move_go_delay_ms
    assert win.control_panel.stage_cmd_delay_spin.minimum() >= 20
    assert win.control_panel.stage_cmd_delay_spin.value() == 40
    assert win.control_panel.stage_poll_spin.minimum() >= 20
    assert win.control_panel.stage_poll_spin.value() == 50
    win.config.stage.move_go_delay_ms = 1500
    win.control_panel.apply_to_config(win.config)
    assert win.config.stage.command_delay_ms >= 20
    assert win.config.stage.move_go_delay_ms == 1500
    assert win.config.stage.poll_interval_ms >= 20
    win.camera_preview.set_controls_busy(True)
    assert win.camera_preview.exposure_spin.isEnabled() is False
    win.camera_preview.set_controls_busy(False)
    assert win.camera_preview.exposure_spin.isEnabled() is True

    # Verify 1-click single-frame spot detection & click-to-coordinate & laser-center pick on CameraPreviewPanel
    win._capture_single_preview()
    win._detect_spots_from_current_frame()
    assert "1枚輝点検出完了" in win.status_label.text()
    win._on_camera_pixel_clicked(320.0, 240.0)
    assert "クリック座標" in win.status_label.text() or "輝点 #" in win.status_label.text()

    # Laser center registration snaps to bright laser spot near click
    laser_img = np.full((128, 128), 20, dtype=np.uint16)
    laser_img[42:47, 73:78] = 4000
    win.camera_preview.update_frame(laser_img, "laser test", bit_depth=12)
    u_snap, v_snap = win.camera_preview._snap_peak_near(72.0, 46.0)
    assert u_snap == pytest.approx(75.0, abs=0.5)
    assert v_snap == pytest.approx(44.0, abs=0.5)
    win._on_laser_center_picked(u_snap, v_snap)
    assert win.config.calibration.laser_center_px[0] == pytest.approx(75.0, abs=0.5)
    assert win.config.calibration.laser_center_px[1] == pytest.approx(44.0, abs=0.5)

    # Auto full-X B/A scan mode hides manual range boxes & recalculates when stage limit changes
    auto_idx = win.control_panel.scan_mode_combo.findData("auto_full_x")
    assert auto_idx >= 0
    win.control_panel.scan_mode_combo.setCurrentIndex(auto_idx)
    assert win.control_panel.bounds_widget.isHidden() is True
    assert win.control_panel.tiles_x_spin.isHidden() is True
    assert "B/A=" in win.control_panel.tile_summary_op_label.text()
    prev_summary = win.control_panel.tile_summary_op_label.text()
    win.control_panel.stage_limit_spin.setValue(5000.0)
    assert win.control_panel.tile_summary_op_label.text() != prev_summary

    # Prev/Next spot stepping syncs stage target inputs
    win._current_spots = [
        ScatterSpot(1, -100.0, 10.0, 10.0, 10.0, 2000.0, 1.5),
        ScatterSpot(2, 200.0, 12.0, 20.0, 10.0, 1800.0, 1.5),
    ]
    win.control_panel.update_spots(win._current_spots)
    win._step_selected_spot(1)
    assert win.control_panel.selected_spot_id() == 1
    assert win.control_panel.stage_jog_panel.target_x_spin.value() == pytest.approx(-100.0)
    win._step_selected_spot(1)
    assert win.control_panel.selected_spot_id() == 2
    assert win.control_panel.stage_jog_panel.target_x_spin.value() == pytest.approx(200.0)

    # Verify SC-210 manual Z panel & worker controls in simulation mode
    win._ensure_hardware(new_session=False)
    assert win.dispenser is not None
    assert "退避済み" in win.control_panel.dispenser_panel.interlock_label.text()
    win._start_dispenser_op("jog", value_um=50.0)
    assert win._disp_worker is not None
    assert win._disp_worker.wait(5000)
    qapp.processEvents()
    assert win.dispenser.get_position_um() == pytest.approx(50.0)
    assert win.dispenser.needle_retracted is False
    assert "未退避" in win.control_panel.dispenser_panel.interlock_label.text()

    win._start_dispenser_op("abs", value_um=0.0)
    assert win._disp_worker.wait(5000)
    qapp.processEvents()
    assert win.dispenser.get_position_um() == pytest.approx(0.0)
    assert win.dispenser.needle_retracted is True
    assert "退避済み" in win.control_panel.dispenser_panel.interlock_label.text()

    win.control_panel.disp_enabled_chk.setChecked(False)
    assert win.control_panel.dispenser_panel.z_up_btn.isEnabled() is False
    win.control_panel.disp_enabled_chk.setChecked(True)
    assert win.control_panel.dispenser_panel.z_up_btn.isEnabled() is True

    # Verify disconnect clears stale engine reference
    win._disconnect_hardware()
    assert win.engine is None

    # Verify COM refresh button click (passes bool checked) does not raise
    win.control_panel.refresh_ports_btn.click()

    # Verify selecting spot without g2_result clears previous g2 plot
    tau = np.linspace(-20.0, 20.0, 81)
    g2 = G2Result(tau, np.ones_like(tau), np.ones_like(tau), 0.14, 0.02, 3.0, True, "single_photon", 10.0, 1000, 20000, 20000, ExcitationMode.CW)
    win._current_spots = [
        ScatterSpot(1, 10.0, 10.0, 20.0, 20.0, 20000.0, 2.0, SpotStatus.SINGLE_PHOTON, g2_result=g2),
        ScatterSpot(2, 20.0, 20.0, 40.0, 40.0, 15000.0, 2.0, SpotStatus.DETECTED),
    ]
    win._on_spot_selected(1)
    assert "SINGLE PHOTON" in win.g2_canvas.ax.get_title()
    win._on_spot_selected(2)
    assert "Waiting" in win.g2_canvas.ax.get_title()

    win.close()


def test_gui_sim_toggle_and_startup_config(qapp: QApplication, tmp_path, monkeypatch) -> None:
    import gui as gui_entry

    cfg = AppConfig()
    cfg.stage.simulation = True
    cfg.camera.simulation = False
    cfg.picoharp.simulation = True
    cfg.dispenser.enabled = False
    cfg.dispenser.simulation = False
    cfg.output_root = str(tmp_path / "sessions")

    win = MainWindow(cfg)
    assert win.control_panel.sim_checkbox.isChecked() is False
    assert "実機" in win.stepper_bar.mode_badge.text()
    win.control_panel.cam_real_chk.setChecked(False)
    assert win.control_panel.sim_checkbox.isChecked() is True
    assert "シミュレーション" in win.stepper_bar.mode_badge.text()
    win.close()

    # gui.py rejects mutually exclusive flags and missing explicit --config
    with pytest.raises(SystemExit):
        gui_entry.main(["--sim", "--hardware"])
    assert gui_entry.main(["--config", str(tmp_path / "missing.json")]) != 0

    # gui.py auto-loads config.local.json when --config is omitted
    local_cfg = tmp_path / "config.local.json"
    save_cfg = AppConfig()
    save_cfg.stage.port = "COM99"
    save_cfg.save(local_cfg)
    monkeypatch.chdir(tmp_path)
    import argparse

    loaded = gui_entry._load_startup_config(argparse.Namespace(config=None))
    assert loaded.stage.port == "COM99"


def test_gui_partial_connect_target_preserve_darkfield_and_close_once(qapp: QApplication, tmp_path, monkeypatch) -> None:
    from unittest.mock import MagicMock

    sessions_dir = tmp_path / "sessions"
    cfg_path = tmp_path / "config.local.json"
    cfg = AppConfig()
    cfg.output_root = str(sessions_dir)
    cfg.stage.simulation = True
    cfg.camera.simulation = True
    cfg.dispenser.simulation = True
    cfg.picoharp.simulation = True
    cfg.save(cfg_path)

    win = MainWindow(cfg, config_path=cfg_path)

    # 1) Camera-only connect does NOT create empty session dir or connect stage/picoharp
    win._ensure_hardware(require={"camera"}, new_session=False)
    assert win.camera is not None and win.camera.is_connected
    assert win.stage is None
    assert win.picoharp is None
    assert win.session_store is None
    assert not sessions_dir.exists()

    # 2) Partial failure on picoharp must NOT disconnect already-connected camera (mocked, zero real HW access)
    from src.drivers.picoharp300 import PicoHarp300Driver

    def _fail_ph(self) -> None:
        raise RuntimeError("mock picoharp offline")

    monkeypatch.setattr(PicoHarp300Driver, "connect", _fail_ph)
    with pytest.raises(RuntimeError, match="mock picoharp offline"):
        win._ensure_hardware(require={"picoharp"}, new_session=False)
    assert win.camera is not None and win.camera.is_connected
    monkeypatch.undo()

    # 3) Clicked target (X, Y) is preserved across _ensure_hardware calls
    win.control_panel.stage_jog_panel.sync_target_inputs(123.45, -67.89)
    win._ensure_hardware(require={"stage", "dispenser"}, new_session=False)
    assert win.control_panel.stage_jog_panel.target_x_spin.value() == pytest.approx(123.45)
    assert win.control_panel.stage_jog_panel.target_y_spin.value() == pytest.approx(-67.89)

    # 4) Dispenser panel resets to 未接続 on disconnect
    assert "退避済み" in win.control_panel.dispenser_panel.interlock_label.text()
    win._disconnect_hardware()
    assert "未接続" in win.control_panel.dispenser_panel.interlock_label.text()

    # 5) Dark-field contrast bounds do NOT collapse to vmax=2.0 on sparse 8-bit panorama
    dark_sparse = np.ones((200, 1000), dtype=np.uint16)
    dark_sparse[100, 500] = 255
    vmin, vmax = MapCanvas._compute_image_limits(dark_sparse, bit_depth=8)
    assert vmax > 10.0

    # CameraPreviewPanel dark frame (max=3) does not blow noise up to white
    pure_dark = np.ones((64, 64), dtype=np.uint16)
    pure_dark[10, 10] = 3
    win.camera_preview.processed_chk.setChecked(False)
    win.camera_preview.autocontrast_chk.setChecked(True)
    win.camera_preview.update_frame(pure_dark, "pure dark", bit_depth=8)
    assert win.camera_preview._base_pixmap is not None
    # With min_span=16, 3-1=2 ADU maps to ~32/255, not 255/255
    img_arr = win.camera_preview._base_pixmap.toImage()
    assert img_arr.pixelColor(10, 10).red() < 80

    # 6) Wide saturated laser spot expands snap radius to find true center
    wide_laser = np.full((160, 160), 1, dtype=np.uint16)
    yy, xx = np.ogrid[:160, :160]
    wide_laser[(xx - 80) ** 2 + (yy - 80) ** 2 <= 20 ** 2] = 255
    win.camera_preview.update_frame(wide_laser, "wide laser", bit_depth=8)
    u_s, v_s = win.camera_preview._snap_peak_near(64.0, 80.0)
    assert u_s == pytest.approx(80.0, abs=2.0)
    assert v_s == pytest.approx(80.0, abs=2.0)

    # 7) Queued exposure applies on live frame ready
    win._ensure_hardware(require={"camera"}, new_session=False)
    win._pending_exposure_ms = 55.0
    win._live_active = True
    win._on_live_frame_ready(np.zeros((32, 32), dtype=np.uint16), "live", 8)
    assert win.camera.exposure_ms == pytest.approx(55.0)
    win._stop_live_preview()

    # 8) set_busy(False) does not overwrite status bar text
    win.status_label.setText("カスタム完了メッセージ")
    win.control_panel.set_busy(True)
    win.control_panel.set_busy(False)
    assert win.status_label.text() == "カスタム完了メッセージ"

    # 9) Auto-cal finish does not persist unapplied COM port edits into config.local.json
    from src.models import CalibrationModel
    from src.vision.auto_calibrator import AutoCalibrationResult

    prev_port = win.config.stage.port
    win.control_panel.stage_port_combo.setEditText("COM77")
    monkeypatch.setattr(QApplication, "beep", lambda: None)
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.Ok)
    res = AutoCalibrationResult(
        calibration=CalibrationModel(laser_center_px=(640.0, 512.0), pixel_to_stage_matrix=((0.5, 0.0), (0.0, 0.5)), image_width_px=1280, image_height_px=1024),
        shift_x_px=(-40.0, 0.0),
        shift_y_px=(0.0, -40.0),
        response_x=0.9,
        response_y=0.9,
        step_um=20.0,
        fov_x_um=640.0,
        fov_y_um=512.0,
    )
    win._on_auto_cal_finished(res)
    reloaded = AppConfig.load(cfg_path)
    assert reloaded.stage.port == prev_port
    assert reloaded.stage.port != "COM77"
    assert reloaded.camera.width_px == 1280
    assert reloaded.workflow.auto_calibrate_before_scan is False

    # 10) closeEvent triggers E-STOP only once when already latched
    estop_spy = MagicMock(wraps=win.trigger_estop)
    win.trigger_estop = estop_spy  # type: ignore[method-assign]
    win._estop_latched = True
    win.close()
    assert estop_spy.call_count == 0
