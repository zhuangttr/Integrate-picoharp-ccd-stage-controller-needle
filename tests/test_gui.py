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
    canvas.close()


def test_g2_canvas_calibration_and_main_window(qapp: QApplication) -> None:
    g2_canvas = G2Canvas()
    tau = np.linspace(-20.0, 20.0, 81)
    fit = 1.0 - 0.85 * np.exp(-np.abs(tau) / 3.0)
    g2_canvas.update_g2(G2Result(tau, fit, fit, 0.15, 0.03, 3.0, True, "single_photon", 10.0, 1200, 22000, 22000))
    g2_canvas.close()

    from src.models import CalibrationModel

    dlg = CalibrationDialog()
    model = dlg.compute_calibration()
    assert model.um_per_px() == pytest.approx(0.10, abs=1e-4)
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

    win = MainWindow(AppConfig())
    win.trigger_estop()
    assert "E-STOP" in win.status_label.text()
    assert win.control_panel.estop_reset_btn.isEnabled() is True
    win.reset_estop()
    assert win.control_panel.estop_reset_btn.isEnabled() is False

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

    # Verify raw & processed camera preview rendering
    win._capture_single_preview()
    assert win.camera_preview.image_label.pixmap() is not None
    win.camera_preview.processed_chk.setChecked(True)
    assert "処理画像" in win.camera_preview.info_label.text()
    win.close()
