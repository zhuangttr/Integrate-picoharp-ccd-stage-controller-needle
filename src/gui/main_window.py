from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.config import AppConfig
from src.core.workflow_engine import WorkflowEngine
from src.drivers.dispenser_sc210 import DispenserSC210
from src.drivers.picoharp300 import PicoHarp300Driver
from src.drivers.stage_fc401 import StageFC401
from src.drivers.thorcam import ThorCamDriver
from src.gui.calibration_dialog import CalibrationDialog
from src.gui.camera_preview_panel import CameraPreviewPanel
from src.gui.control_panels import ControlPanel
from src.gui.g2_canvas import G2Canvas
from src.gui.map_canvas import MapCanvas
from src.io.session_store import SessionStore
from src.models import (
    EmergencyStopError,
    G2Result,
    ScatterSpot,
    SpotStatus,
    StitchedMap,
    WorkflowPhase,
    WorkflowProgress,
)
from src.sim_world import VirtualSampleWorld
from src.vision.auto_calibrator import AutoCalibrationResult, AutoPixelCalibrator

_STEP_DEFS: tuple[tuple[str, str], ...] = (
    ("dispense", "① 自動塗布"),
    ("scatter", "② 赤色散乱スキャン"),
    ("align", "③ 50nm 自動調心"),
    ("g2", "④ g(2) 単一光子判定"),
)


class WorkflowStepperBar(QFrame):
    """Visual 4-step workflow progress banner with live telemetry cards."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            "WorkflowStepperBar { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(6)

        step_row = QHBoxLayout()
        step_row.setSpacing(6)
        self._step_labels: dict[str, QLabel] = {}
        for idx, (key, title) in enumerate(_STEP_DEFS):
            lbl = QLabel(title)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumHeight(28)
            step_row.addWidget(lbl, stretch=1)
            self._step_labels[key] = lbl
            if idx < len(_STEP_DEFS) - 1:
                arrow = QLabel("▶")
                arrow.setAlignment(Qt.AlignCenter)
                arrow.setStyleSheet("color: #6e7681; font-weight: bold;")
                step_row.addWidget(arrow)
        root.addLayout(step_row)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.mode_badge = self._make_kpi("モード: シミュレーション", "#1f6feb")
        self.stage_badge = self._make_kpi("ステージ: (0.00, 0.00) µm", "#30363d")
        self.rate_badge = self._make_kpi("SPCM: Ch0 0 / Ch1 0 cps", "#30363d")
        self.sp_badge = self._make_kpi("単一光子源: 0 個", "#30363d")
        for badge in (self.mode_badge, self.stage_badge, self.rate_badge, self.sp_badge):
            kpi_row.addWidget(badge, stretch=1)
        root.addLayout(kpi_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setStyleSheet(
            "QProgressBar { background-color: #0d1117; border: 1px solid #30363d; border-radius: 4px; }"
            "QProgressBar::chunk { background-color: #2ea043; border-radius: 3px; }"
        )
        root.addWidget(self.progress_bar)
        self.set_phase(WorkflowPhase.IDLE)

    @staticmethod
    def _make_kpi(text: str, border_color: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setMinimumHeight(24)
        lbl.setStyleSheet(
            f"QLabel {{ background-color: #0d1117; color: #e6edf3; font-size: 12px; font-weight: bold; "
            f"border: 1px solid {border_color}; border-radius: 4px; padding: 2px 6px; }}"
        )
        return lbl

    def set_mode_text(self, simulation: bool, acq_mode: str) -> None:
        mode_str = "シミュレーション" if simulation else "実機接続"
        acq_str = "TTTR T2" if acq_mode == "t2" else "Histogram"
        border = "#1f6feb" if simulation else "#d29922"
        self.mode_badge.setText(f"モード: {mode_str} ({acq_str})")
        self.mode_badge.setStyleSheet(
            f"QLabel {{ background-color: #0d1117; color: #e6edf3; font-size: 12px; font-weight: bold; "
            f"border: 1px solid {border}; border-radius: 4px; padding: 2px 6px; }}"
        )

    def update_telemetry(self, stage_x: float, stage_y: float, ch0: float, ch1: float, sp_count: int) -> None:
        self.stage_badge.setText(f"ステージ: ({stage_x:.2f}, {stage_y:.2f}) µm")
        self.rate_badge.setText(f"SPCM: Ch0 {ch0:.0f} / Ch1 {ch1:.0f} cps")
        self.sp_badge.setText(f"★ 単一光子源: {sp_count} 個")
        sp_bg = "#7f1d1d" if sp_count > 0 else "#0d1117"
        sp_border = "#ff3b3b" if sp_count > 0 else "#30363d"
        self.sp_badge.setStyleSheet(
            f"QLabel {{ background-color: {sp_bg}; color: #ffffff; font-size: 12px; font-weight: bold; "
            f"border: 1px solid {sp_border}; border-radius: 4px; padding: 2px 6px; }}"
        )

    def set_phase(self, phase: WorkflowPhase, current_index: int = 0, total_items: int = 0) -> None:
        order = ["dispense", "scatter", "align", "g2"]
        active_map: dict[WorkflowPhase, str] = {
            WorkflowPhase.DISPENSING: "dispense",
            WorkflowPhase.WAIT_RED_LASER: "scatter",
            WorkflowPhase.SCATTER_SCANNING: "scatter",
            WorkflowPhase.SPOT_DETECTION: "scatter",
            WorkflowPhase.WAIT_EXCITATION_LASER: "align",
            WorkflowPhase.ALIGNING: "align",
            WorkflowPhase.G2_SCREENING: "g2",
            WorkflowPhase.G2_DEEP_MEASURE: "g2",
        }
        active_key = active_map.get(phase)
        active_idx = order.index(active_key) if active_key in order else -1

        for idx, key in enumerate(order):
            lbl = self._step_labels[key]
            if phase == WorkflowPhase.COMPLETED:
                style = "background-color: #1b4332; color: #d8f3dc; border: 1px solid #3fb950;"
            elif phase in (WorkflowPhase.STOPPED, WorkflowPhase.ERROR):
                style = "background-color: #3d1418; color: #ffb4ab; border: 1px solid #f85149;"
            elif idx < active_idx:
                style = "background-color: #1b4332; color: #a7f3d0; border: 1px solid #2ea043;"
            elif idx == active_idx:
                style = "background-color: #1f6feb; color: #ffffff; border: 1px solid #58a6ff;"
            else:
                style = "background-color: #0d1117; color: #8b949e; border: 1px solid #30363d;"
            lbl.setStyleSheet(f"QLabel {{ {style} border-radius: 4px; font-size: 12px; font-weight: bold; padding: 2px 6px; }}")

        if phase == WorkflowPhase.COMPLETED:
            self.progress_bar.setValue(100)
        elif phase == WorkflowPhase.IDLE:
            self.progress_bar.setValue(0)
        elif total_items > 0:
            pct = max(2, min(99, int(round(100.0 * current_index / total_items))))
            self.progress_bar.setValue(pct)


class StageMoveWorker(QThread):
    """GUIスレッドやライブ映像・緊急停止をブロックせずに手動ステージ移動を実行するワーカー。"""

    finished_signal = Signal(float, float, str)
    error_signal = Signal(str)

    def __init__(
        self,
        stage: StageFC401,
        mode: str,
        x_um: float = 0.0,
        y_um: float = 0.0,
        dispenser: Optional[DispenserSC210] = None,
    ) -> None:
        super().__init__()
        self.stage = stage
        self.mode = mode  # "rel" | "abs" | "home" | "query"
        self.x_um = float(x_um)
        self.y_um = float(y_um)
        self.dispenser = dispenser
        self.stop_event = threading.Event()

    def run(self) -> None:
        try:
            if self.mode == "query":
                x, y = self.stage.get_position_um()
                self.finished_signal.emit(x, y, "現在座標を再読込しました")
                return
            if self.dispenser is not None and self.dispenser.is_connected and not self.dispenser.needle_retracted:
                self.dispenser.retract_needle(stop_event=self.stop_event)
            self.stage.reset_stop()
            if self.mode == "rel":
                x, y = self.stage.move_rel_um(self.x_um, self.y_um, wait=True, stop_event=self.stop_event)
                desc = f"手動ジョグ ({self.x_um:+.1f}, {self.y_um:+.1f}) µm 完了"
            elif self.mode == "abs":
                x, y = self.stage.move_abs_um(self.x_um, self.y_um, wait=True, stop_event=self.stop_event)
                desc = f"指定座標 ({x:.2f}, {y:.2f}) µm へ移動完了"
            elif self.mode == "home":
                x, y = self.stage.home(stop_event=self.stop_event)
                desc = "FC-401 機械原点復帰完了"
            else:
                raise ValueError(f"Unknown move mode: {self.mode}")
            self.finished_signal.emit(x, y, desc)
        except Exception as exc:
            self.error_signal.emit(str(exc))


class AutoCalibrateWorker(QThread):
    frame_captured_signal = Signal(object, str)
    finished_signal = Signal(object)
    error_signal = Signal(str)

    def __init__(
        self,
        stage: StageFC401,
        camera: ThorCamDriver,
        calibration,
        step_um: float,
    ) -> None:
        super().__init__()
        self.stage = stage
        self.camera = camera
        self.calibration = calibration
        self.step_um = float(step_um)
        self.stop_event = threading.Event()

    def run(self) -> None:
        try:
            res = AutoPixelCalibrator.calibrate_live(
                self.stage,
                self.camera,
                self.calibration,
                step_um=self.step_um,
                stop_event=self.stop_event,
                on_frame=lambda img, lbl: self.frame_captured_signal.emit(img, lbl),
            )
            self.finished_signal.emit(res)
        except Exception as exc:
            self.error_signal.emit(str(exc))


class WorkflowWorker(QThread):
    progress_signal = Signal(object)
    frame_captured_signal = Signal(object, str)
    map_updated_signal = Signal(object, object)
    g2_updated_signal = Signal(object, object)
    pause_requested_signal = Signal(object, str)
    finished_signal = Signal(object, object)
    error_signal = Signal(str)

    def __init__(
        self,
        engine: WorkflowEngine,
        action: str,
        spots: Optional[list[ScatterSpot]] = None,
        stitched_map: Optional[StitchedMap] = None,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.action = action
        self.spots = spots or []
        self.stitched_map = stitched_map
        self._resume_event = threading.Event()
        self._resume_ok = False

    def respond_to_pause(self, ok: bool) -> None:
        self._resume_ok = bool(ok)
        self._resume_event.set()

    def _wait_for_resume(self, phase: WorkflowPhase, message: str) -> bool:
        self._resume_event.clear()
        self.pause_requested_signal.emit(phase, message)
        self._resume_event.wait()
        return self._resume_ok

    def run(self) -> None:
        try:
            self.engine.on_progress = lambda p: self.progress_signal.emit(p)
            self.engine.on_frame_captured = lambda img, lbl: self.frame_captured_signal.emit(img, lbl)
            self.engine.on_map_updated = lambda m, s: self.map_updated_signal.emit(m, list(s))
            self.engine.on_g2_updated = lambda sp, g2: self.g2_updated_signal.emit(sp, g2)

            if self.action == "full":
                m, s = self.engine.run_full_pipeline(wait_for_resume=self._wait_for_resume)
                self.finished_signal.emit(m, s)
            elif self.action == "dispense":
                self.engine.reset_stop()
                self.engine.run_dispense_only()
                self.finished_signal.emit(self.stitched_map, self.spots)
            elif self.action == "scatter":
                self.engine.reset_stop()
                m, s = self.engine.run_scatter_scan_only()
                self.finished_signal.emit(m, s)
            elif self.action == "search":
                self.engine.reset_stop()
                s = self.engine.run_single_photon_search_only(self.spots, stitched_map=self.stitched_map)
                self.finished_signal.emit(self.stitched_map, s)
        except EmergencyStopError as exc:
            self.error_signal.emit(f"Stopped: {exc}")
        except Exception as exc:
            self.error_signal.emit(str(exc))


class MainWindow(QMainWindow):
    """Integrated PySide6 GUI for Automated QD Dispense -> Red Scatter Stitch -> Single-Photon Search."""

    def __init__(self, config: Optional[AppConfig] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("QD Single-Photon Finder — FC-401 × SC-210 × ThorCam × PicoHarp 300")
        self.resize(1340, 860)
        self.setStyleSheet(
            "QMainWindow, QWidget { background-color: #12161c; color: #d0d7de; font-family: 'Meiryo UI', 'Segoe UI', sans-serif; }"
            "QGroupBox { border: 1px solid #30363d; border-radius: 6px; margin-top: 10px; padding-top: 10px; font-weight: bold; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #e6edf3; }"
            "QPushButton { background-color: #21262d; border: 1px solid #30363d; padding: 6px 10px; border-radius: 5px; }"
            "QPushButton:hover { background-color: #30363d; }"
            "QPushButton:disabled { color: #6e7681; background-color: #161b22; }"
            "QTabWidget::pane { border: 1px solid #30363d; border-radius: 5px; }"
            "QTabBar::tab { background: #161b22; color: #8b949e; padding: 7px 12px; border: 1px solid #30363d; border-bottom: none; border-top-left-radius: 4px; border-top-right-radius: 4px; }"
            "QTabBar::tab:selected { background: #21262d; color: #ffffff; font-weight: bold; }"
            "QTableWidget { background-color: #0d1117; gridline-color: #21262d; }"
            "QHeaderView::section { background-color: #161b22; color: #c9d1d9; padding: 4px; border: 1px solid #21262d; }"
        )

        self.config = config or AppConfig()
        self.sim_world = VirtualSampleWorld(seed=42)
        self.sim_world.populate_default_sample()

        self.stage: Optional[StageFC401] = None
        self.dispenser: Optional[DispenserSC210] = None
        self.camera: Optional[ThorCamDriver] = None
        self.picoharp: Optional[PicoHarp300Driver] = None
        self.session_store: Optional[SessionStore] = None
        self.engine: Optional[WorkflowEngine] = None
        self.worker: Optional[WorkflowWorker] = None
        self._cal_worker: Optional[AutoCalibrateWorker] = None
        self._move_worker: Optional[StageMoveWorker] = None

        self._connected_signature: Optional[tuple] = None
        self._estop_latched: bool = False
        self._calibration_verified: bool = False
        self._calibrated_um_per_pulse: float = float(self.config.stage.um_per_pulse)
        self._current_map: Optional[StitchedMap] = None
        self._current_spots: list[ScatterSpot] = []

        # Layout: Top Stepper Bar + Main Horizontal Splitter
        central = QWidget()
        self.setCentralWidget(central)
        outer_layout = QVBoxLayout(central)
        outer_layout.setContentsMargins(8, 8, 8, 6)
        outer_layout.setSpacing(6)

        self.stepper_bar = WorkflowStepperBar()
        self.stepper_bar.set_mode_text(self.config.stage.simulation, self.config.picoharp.acquisition_mode)
        outer_layout.addWidget(self.stepper_bar)

        splitter = QSplitter(Qt.Horizontal)
        self.control_panel = ControlPanel(self.config)
        self.control_panel.setMinimumWidth(360)
        self.control_panel.setMaximumWidth(450)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        self.view_tabs = QTabWidget()
        map_tab = QWidget()
        map_tab_layout = QVBoxLayout(map_tab)
        map_tab_layout.setContentsMargins(2, 2, 2, 2)
        map_tab_layout.setSpacing(2)
        map_hint = QLabel("広域散乱マップ（赤丸＋十字 = 単一光子源 ／ マーカーをクリックして選択・移動可能）")
        map_hint.setStyleSheet("color: #8b949e; font-size: 11px; padding-left: 4px;")
        self.map_canvas = MapCanvas()
        map_tab_layout.addWidget(map_hint)
        map_tab_layout.addWidget(self.map_canvas, stretch=1)

        self.camera_preview = CameraPreviewPanel(initial_exposure_ms=self.config.camera.exposure_ms)
        self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
        self.view_tabs.addTab(map_tab, "🗺 広域散乱マップ")
        self.view_tabs.addTab(self.camera_preview, "📷 カメラ生画像 / 処理中")

        g2_hint = QLabel("リアルタイム二次相関関数 g(2)(τ)（赤破線より下で単一光子候補）")
        g2_hint.setStyleSheet("color: #8b949e; font-size: 11px; padding-left: 4px;")
        self.g2_canvas = G2Canvas(threshold=self.config.workflow.single_photon_threshold)

        right_layout.addWidget(self.view_tabs, stretch=3)
        right_layout.addWidget(g2_hint)
        right_layout.addWidget(self.g2_canvas, stretch=2)

        self._live_timer = QTimer(self)
        self._live_timer.setInterval(350)
        self._live_timer.timeout.connect(self._on_live_timer_tick)
        self._live_busy = False

        splitter.addWidget(self.control_panel)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(1, 1)
        outer_layout.addWidget(splitter, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        mode_text = "シミュレーションモード" if self.config.stage.simulation else "実機モード"
        self.status_label = QLabel(f"待機中 ({mode_text}) — 「全自動 4ステップ探索を実行」で開始できます")
        self.status_bar.addWidget(self.status_label, stretch=1)

        # Wire signals
        self.control_panel.run_full_clicked.connect(lambda: self._start_workflow("full"))
        self.control_panel.run_dispense_clicked.connect(lambda: self._start_workflow("dispense"))
        self.control_panel.run_scatter_clicked.connect(lambda: self._start_workflow("scatter"))
        self.control_panel.run_search_clicked.connect(lambda: self._start_workflow("search"))
        self.control_panel.calibrate_clicked.connect(self._open_calibration)
        self.control_panel.auto_calibrate_clicked.connect(self._run_auto_calibration)
        self.control_panel.set_corner_a_clicked.connect(lambda: self._register_current_corner("a"))
        self.control_panel.set_corner_b_clicked.connect(lambda: self._register_current_corner("b"))
        self.control_panel.jog_requested.connect(self._on_stage_jog)
        self.control_panel.move_abs_requested.connect(self._on_stage_move_abs)
        self.control_panel.home_requested.connect(self._on_stage_home)
        self.control_panel.refresh_pos_requested.connect(self._on_stage_refresh_pos)
        self.control_panel.estop_clicked.connect(self.trigger_estop)
        self.control_panel.estop_reset_clicked.connect(self.reset_estop)
        self.control_panel.reconnect_clicked.connect(self._reconnect_hardware_manual)
        self.control_panel.diagnose_clicked.connect(self._diagnose_hardware)
        self.control_panel.save_config_clicked.connect(self._save_config_dialog)
        self.control_panel.spot_row_selected.connect(self._on_spot_selected)
        self.control_panel.move_to_spot_clicked.connect(self._move_to_spot)
        self.map_canvas.spot_selected.connect(self._on_spot_selected)
        self.camera_preview.snapshot_requested.connect(self._capture_single_preview)
        self.camera_preview.live_toggled.connect(self._on_live_preview_toggled)
        self.camera_preview.exposure_changed.connect(self._on_preview_exposure_changed)

    def _current_hw_signature(self) -> tuple:
        return (
            bool(self.config.stage.simulation),
            bool(self.config.dispenser.simulation),
            bool(self.config.dispenser.enabled),
            bool(self.config.camera.simulation),
            bool(self.config.picoharp.simulation),
            self.config.stage.port,
            int(self.config.stage.baudrate),
            self.config.dispenser.port,
            int(self.config.dispenser.baudrate),
            int(self.config.picoharp.device_index),
        )

    def _stop_live_preview(self) -> None:
        if hasattr(self, "_live_timer") and self._live_timer.isActive():
            self._live_timer.stop()
        if hasattr(self, "camera_preview"):
            self.camera_preview.set_live_checked(False)

    def _on_preview_exposure_changed(self, exposure_ms: float) -> None:
        self.config.camera.exposure_ms = float(exposure_ms)
        self.control_panel.cam_exp_spin.blockSignals(True)
        self.control_panel.cam_exp_spin.setValue(float(exposure_ms))
        self.control_panel.cam_exp_spin.blockSignals(False)
        if self.camera is not None and self.camera.is_connected:
            try:
                self.camera.set_exposure_ms(float(exposure_ms))
            except Exception:
                pass

    def _capture_single_preview(self) -> None:
        if (self.worker is not None and self.worker.isRunning()) or (
            self._cal_worker is not None and self._cal_worker.isRunning()
        ):
            return
        try:
            self._ensure_hardware(new_session=False)
            assert self.camera is not None
            sx, sy = (
                self.stage.get_position_um()
                if (self.stage is not None and self.stage.is_connected)
                else (0.0, 0.0)
            )
            frame = self.camera.capture_frame(sx, sy)
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
            self.camera_preview.update_frame(frame.image, f"単発プレビュー ({sx:.1f}, {sy:.1f}) µm")
            self.view_tabs.setCurrentIndex(1)
            self.status_label.setText(
                f"カメラ1枚撮影完了 (max={float(frame.image.max()):.0f}, med={float(np.median(frame.image)):.1f})"
            )
        except Exception as exc:
            QMessageBox.warning(self, "カメラ撮影エラー", str(exc))

    def _on_live_preview_toggled(self, active: bool) -> None:
        if not active:
            self._stop_live_preview()
            return
        if (self.worker is not None and self.worker.isRunning()) or (
            self._cal_worker is not None and self._cal_worker.isRunning()
        ):
            self._stop_live_preview()
            return
        try:
            self._ensure_hardware(new_session=False)
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
            self.view_tabs.setCurrentIndex(1)
            self._live_timer.start()
            self._on_live_timer_tick()
        except Exception as exc:
            self._stop_live_preview()
            QMessageBox.warning(self, "ライブ表示エラー", str(exc))

    def _on_live_timer_tick(self) -> None:
        if self._live_busy:
            return
        if (self.worker is not None and self.worker.isRunning()) or (
            self._cal_worker is not None and self._cal_worker.isRunning()
        ):
            self._stop_live_preview()
            return
        if self.camera is None or not self.camera.is_connected:
            self._stop_live_preview()
            return
        self._live_busy = True
        try:
            # ライブ中は FC-401 への余計な q: 通信を避けキャッシュ座標のみ参照する
            sx = float(getattr(self.stage, "_x_um", 0.0)) if self.stage is not None else 0.0
            sy = float(getattr(self.stage, "_y_um", 0.0)) if self.stage is not None else 0.0
            frame = self.camera.capture_frame(sx, sy)
            self.camera_preview.update_frame(frame.image, f"ライブ表示 ({sx:.1f}, {sy:.1f}) µm")
        except Exception as exc:
            self._stop_live_preview()
            self.status_label.setText(f"ライブ表示停止: {exc}")
        finally:
            self._live_busy = False

    def _disconnect_hardware(self) -> None:
        self._stop_live_preview()
        for hw in (self.stage, self.dispenser, self.camera, self.picoharp):
            if hw is not None:
                try:
                    hw.disconnect()
                except Exception:
                    pass
        self.stage = None
        self.dispenser = None
        self.camera = None
        self.picoharp = None
        self._connected_signature = None

    def _ensure_hardware(self, *, new_session: bool = False, force_reconnect: bool = False) -> WorkflowEngine:
        self.control_panel.apply_to_config(self.config)
        if abs(float(self.config.stage.um_per_pulse) - self._calibrated_um_per_pulse) > 1e-9:
            self._calibration_verified = False
            self._calibrated_um_per_pulse = float(self.config.stage.um_per_pulse)
        self.g2_canvas.set_threshold(self.config.workflow.single_photon_threshold)
        all_sim = all(
            (
                self.config.stage.simulation,
                self.config.dispenser.simulation or (not self.config.dispenser.enabled),
                self.config.camera.simulation,
                self.config.picoharp.simulation,
            )
        )
        self.stepper_bar.set_mode_text(all_sim, self.config.picoharp.acquisition_mode)

        sig = self._current_hw_signature()
        need_reconnect = force_reconnect or self.stage is None or (self._connected_signature != sig)

        if need_reconnect:
            self._disconnect_hardware()
            self.stage = StageFC401(
                self.config.stage,
                sim_world=self.sim_world if self.config.stage.simulation else None,
                sim_time_scale=0.005,
            )
            self.dispenser = DispenserSC210(
                self.config.dispenser,
                sim_world=self.sim_world if self.config.dispenser.simulation else None,
                sim_time_scale=0.005,
            )
            self.camera = ThorCamDriver(
                self.config.camera,
                self.config.calibration,
                sim_world=self.sim_world if self.config.camera.simulation else None,
            )
            self.picoharp = PicoHarp300Driver(
                self.config.picoharp,
                sim_world=self.sim_world if self.config.picoharp.simulation else None,
                sim_time_scale=0.01,
            )
            hw_list: list[tuple[str, object]] = [("FC-401 ステージ", self.stage)]
            if self.config.dispenser.enabled:
                hw_list.append(("SC-210 ディスペンサー", self.dispenser))
            hw_list.extend([("ThorCam カメラ", self.camera), ("PicoHarp 300", self.picoharp)])

            failed_msgs: list[str] = []
            for label, hw in hw_list:
                try:
                    hw.connect()  # type: ignore[attr-defined]
                except Exception as exc:
                    failed_msgs.append(f"・{label}: {exc}")
            if failed_msgs:
                self._disconnect_hardware()
                detail = "\n".join(failed_msgs)
                self.control_panel.set_hardware_status_text(f"接続エラー:\n{detail}", connected=False)
                raise RuntimeError(f"実機接続に失敗しました:\n{detail}")

            if self.config.dispenser.enabled:
                self.stage.set_needle_interlock(lambda: self.dispenser.needle_retracted if self.dispenser else True)
            else:
                self.stage.set_needle_interlock(lambda: True)
            self._connected_signature = sig
        else:
            # 既存ドライバへ実行時設定変更（露出・取得モード・分解能・遅延）を反映
            if self.camera is not None:
                self.camera.set_exposure_ms(self.config.camera.exposure_ms)
                self.camera.calibration = self.config.calibration
            if self.picoharp is not None:
                self.picoharp.configure(
                    resolution_ps=self.config.picoharp.resolution_ps,
                    ch1_offset_ps=self.config.picoharp.ch1_offset_ps,
                    acquisition_mode=self.config.picoharp.acquisition_mode,
                )

        def _tag(is_sim: bool) -> str:
            return "仮想" if is_sim else "実機"

        disp_state = "無効" if not self.config.dispenser.enabled else f"{_tag(self.config.dispenser.simulation)} ({self.config.dispenser.port})"
        self.control_panel.set_hardware_status_text(
            f"FC-401: {_tag(self.config.stage.simulation)} ({self.config.stage.port})\n"
            f"SC-210: {disp_state}\n"
            f"ThorCam: {_tag(self.config.camera.simulation)}\n"
            f"PicoHarp: {_tag(self.config.picoharp.simulation)} (Dev#{self.config.picoharp.device_index}, {self.config.picoharp.acquisition_mode.upper()})",
            connected=True,
        )
        self.control_panel.refresh_tile_preview(self.config.calibration)

        if self.stage is not None and self.stage.is_connected:
            sx_cur = float(getattr(self.stage, "_x_um", 0.0))
            sy_cur = float(getattr(self.stage, "_y_um", 0.0))
            self.control_panel.stage_jog_panel.update_position(sx_cur, sy_cur, self.config.stage.um_per_pulse)
            self.control_panel.stage_jog_panel.sync_target_inputs(sx_cur, sy_cur)

        if self.camera is not None:
            self.camera_preview.set_exposure_value(self.config.camera.exposure_ms)
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)

        if new_session or self.session_store is None:
            if self.session_store is not None:
                try:
                    self.session_store.close()
                except Exception:
                    pass
            self.session_store = SessionStore(Path(self.config.output_root))

        self.engine = WorkflowEngine(
            self.config,
            self.stage,
            self.dispenser,
            self.camera,
            self.picoharp,
            session_store=self.session_store,
        )
        self.engine.calibration_verified = self._calibration_verified
        return self.engine

    def _diagnose_hardware(self) -> None:
        if self._is_motion_busy():
            return
        self._stop_live_preview()
        self.control_panel.apply_to_config(self.config)
        self._disconnect_hardware()
        lines: list[str] = []
        all_ok = True

        tests = [
            ("FC-401", StageFC401(self.config.stage, sim_world=self.sim_world if self.config.stage.simulation else None)),
            (
                "SC-210",
                None
                if not self.config.dispenser.enabled
                else DispenserSC210(self.config.dispenser, sim_world=self.sim_world if self.config.dispenser.simulation else None),
            ),
            (
                "ThorCam",
                ThorCamDriver(
                    self.config.camera,
                    self.config.calibration,
                    sim_world=self.sim_world if self.config.camera.simulation else None,
                ),
            ),
            (
                "PicoHarp 300",
                PicoHarp300Driver(
                    self.config.picoharp,
                    sim_world=self.sim_world if self.config.picoharp.simulation else None,
                ),
            ),
        ]
        for name, drv in tests:
            if drv is None:
                lines.append(f"[SKIP] {name}: 無効設定")
                continue
            try:
                drv.connect()
                drv.disconnect()
                mode_tag = "仮想" if drv.config.simulation else "実機"
                lines.append(f"[OK] {name} ({mode_tag})")
            except Exception as exc:
                all_ok = False
                lines.append(f"[NG] {name}: {exc}")

        report = "\n".join(lines)
        self.control_panel.set_hardware_status_text(report, connected=all_ok)
        self.status_label.setText("各機器の疎通診断が完了しました。")

    def _reconnect_hardware_manual(self) -> None:
        if self._is_motion_busy():
            return
        try:
            self._ensure_hardware(new_session=False, force_reconnect=True)
            self.reset_estop(silent=True)
            self.status_label.setText("機器への再接続と設定反映が完了しました。")
        except Exception as exc:
            QMessageBox.critical(self, "接続エラー", str(exc))

    def _save_config_dialog(self) -> None:
        self.control_panel.apply_to_config(self.config)
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "設定ファイルを保存",
            str(Path("config.json").resolve()),
            "JSON Files (*.json)",
        )
        if path_str:
            self.config.save(Path(path_str))
            self.status_label.setText(f"設定を保存しました: {path_str}")

    def _start_workflow(self, action: str) -> None:
        if self._is_motion_busy():
            return
        self._stop_live_preview()
        if self._estop_latched:
            QMessageBox.warning(
                self,
                "E-STOP 作動中",
                "緊急停止がラッチされています。装置周囲の安全を確認し、「停止解除」を押してから再実行してください。",
            )
            return
        if action == "search" and not self._current_spots:
            QMessageBox.information(self, "候補スポットなし", "先に「② 散乱スキャン」を実行して候補スポットを検出してください。")
            return

        try:
            new_session = action in ("full", "scatter")
            engine = self._ensure_hardware(new_session=new_session)
            engine.reset_stop()
        except Exception as exc:
            QMessageBox.critical(self, "機器接続エラー", str(exc))
            return

        self.control_panel.set_busy(True)
        self.camera_preview.set_controls_busy(True)
        self.worker = WorkflowWorker(engine, action, spots=self._current_spots, stitched_map=self._current_map)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.frame_captured_signal.connect(self._on_frame_captured)
        self.worker.map_updated_signal.connect(self._on_map_updated)
        self.worker.g2_updated_signal.connect(self._on_g2_updated)
        self.worker.pause_requested_signal.connect(self._on_pause_requested)
        self.worker.finished_signal.connect(self._on_workflow_finished)
        self.worker.error_signal.connect(self._on_workflow_error)
        self.worker.start()

    def trigger_estop(self) -> None:
        self._estop_latched = True
        self.control_panel.set_estop_latched(True)
        self.stepper_bar.set_phase(WorkflowPhase.STOPPED)
        if self.engine is not None:
            self.engine.request_stop(emergency=True)
        else:
            for hw in (self.stage, self.dispenser):
                if hw is not None:
                    try:
                        hw.stop(emergency=True)
                    except Exception:
                        pass
        if self.worker is not None and self.worker.isRunning():
            self.worker.respond_to_pause(False)
        if self._cal_worker is not None and self._cal_worker.isRunning():
            self._cal_worker.stop_event.set()
        if self._move_worker is not None and self._move_worker.isRunning():
            self._move_worker.stop_event.set()
        self.status_label.setText("E-STOP TRIGGERED — 緊急停止しました（安全確認後に「停止解除」を押してください）")

    def reset_estop(self, silent: bool = False) -> None:
        self._estop_latched = False
        self.control_panel.set_estop_latched(False)
        if self.engine is not None:
            self.engine.reset_stop()
        else:
            for hw in (self.stage, self.dispenser):
                if hw is not None and hasattr(hw, "reset_stop"):
                    hw.reset_stop()
        self.stepper_bar.set_phase(WorkflowPhase.IDLE)
        if not silent:
            self.status_label.setText("E-STOP 解除完了 — 再実行・ステージ移動が可能です。")

    def _on_progress(self, prog: WorkflowProgress) -> None:
        self.map_canvas.update_stage_position(prog.stage_x_um, prog.stage_y_um)
        self.control_panel.stage_jog_panel.update_position(
            prog.stage_x_um, prog.stage_y_um, self.config.stage.um_per_pulse
        )
        self.stepper_bar.set_phase(prog.phase, prog.current_index, prog.total_items)
        self.stepper_bar.update_telemetry(
            prog.stage_x_um, prog.stage_y_um, prog.ch0_cps, prog.ch1_cps, prog.single_photon_count
        )
        self.status_label.setText(f"[{prog.phase.value}] {prog.message}")

    def _on_frame_captured(self, image: object, label: str) -> None:
        try:
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
            self.camera_preview.update_frame(image, label)  # type: ignore[arg-type]
        except Exception:
            pass

    def _on_map_updated(self, stitched_map: Optional[StitchedMap], spots: list[ScatterSpot]) -> None:
        if stitched_map is not None:
            self._current_map = stitched_map
            self.view_tabs.setCurrentIndex(0)
        self._current_spots = list(spots)
        self.map_canvas.set_map(self._current_map, self._current_spots)
        self.control_panel.update_spots(self._current_spots)
        sp_cnt = sum(1 for s in self._current_spots if s.status == SpotStatus.SINGLE_PHOTON)
        sx, sy = self.stage.get_position_um() if (self.stage and self.stage.is_connected) else (0.0, 0.0)
        self.stepper_bar.update_telemetry(sx, sy, 0.0, 0.0, sp_cnt)

    def _on_g2_updated(self, _spot: ScatterSpot, g2: G2Result) -> None:
        self.g2_canvas.update_g2(g2)

    def _on_pause_requested(self, phase: WorkflowPhase, message: str) -> None:
        ans = QMessageBox.question(
            self,
            f"光学系切替の確認 ({phase.value})",
            message,
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if self.worker is not None:
            self.worker.respond_to_pause(ans == QMessageBox.Ok)

    def _on_workflow_finished(self, stitched_map: Optional[StitchedMap], spots: list[ScatterSpot]) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        if self.engine is not None and self.engine.calibration_verified:
            self._calibration_verified = True
        self.control_panel.refresh_tile_preview(self.config.calibration)
        self._on_map_updated(stitched_map, spots)
        self.stepper_bar.set_phase(WorkflowPhase.COMPLETED)
        if self.session_store is not None:
            try:
                self.session_store.flush(timeout=10.0)
                self.status_label.setText(f"完了 — 出力保存先: {self.session_store.session_dir}")
            except Exception:
                pass

    def _on_workflow_error(self, msg: str) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self.stepper_bar.set_phase(WorkflowPhase.ERROR)
        self.status_label.setText(f"停止 / エラー: {msg}")

    def _on_spot_selected(self, spot_id: int) -> None:
        self.map_canvas.set_selected_spot(spot_id)
        self.control_panel.select_spot_id(spot_id)
        for sp in self._current_spots:
            if sp.spot_id == spot_id and sp.g2_result is not None:
                self.g2_canvas.update_g2(sp.g2_result)
                break

    def _is_motion_busy(self) -> bool:
        return any(
            w is not None and w.isRunning()
            for w in (self.worker, self._cal_worker, self._move_worker)
        )

    def _start_manual_stage_move(self, mode: str, x_um: float = 0.0, y_um: float = 0.0) -> None:
        if self._is_motion_busy():
            return
        if mode != "query" and self._estop_latched:
            QMessageBox.warning(self, "E-STOP 作動中", "「停止解除」を押してからステージを操作してください。")
            return
        try:
            self._ensure_hardware(new_session=False)
            assert self.stage is not None
        except Exception as exc:
            QMessageBox.critical(self, "機器接続エラー", str(exc))
            return

        self.control_panel.set_busy(True)
        if mode == "rel":
            self.status_label.setText(f"ステージ移動中 (相対 {x_um:+.1f}, {y_um:+.1f} µm)...")
        elif mode == "abs":
            self.status_label.setText(f"ステージ移動中 (目標 {x_um:.2f}, {y_um:.2f} µm)...")
        elif mode == "home":
            self.status_label.setText("FC-401 機械原点復帰を実行中...")
        else:
            self.status_label.setText("FC-401 現在座標を読込中...")

        disp = self.dispenser if (self.config.dispenser.enabled and self.dispenser is not None) else None
        self._move_worker = StageMoveWorker(self.stage, mode, x_um=x_um, y_um=y_um, dispenser=disp)
        self._move_worker.finished_signal.connect(self._on_manual_stage_move_finished)
        self._move_worker.error_signal.connect(self._on_manual_stage_move_error)
        self._move_worker.start()

    def _on_manual_stage_move_finished(self, x_um: float, y_um: float, desc: str) -> None:
        self.control_panel.set_busy(False)
        self.map_canvas.update_stage_position(x_um, y_um)
        self.control_panel.stage_jog_panel.update_position(x_um, y_um, self.config.stage.um_per_pulse)
        self.control_panel.stage_jog_panel.sync_target_inputs(x_um, y_um)
        sp_cnt = sum(1 for s in self._current_spots if s.status == SpotStatus.SINGLE_PHOTON)
        self.stepper_bar.update_telemetry(x_um, y_um, 0.0, 0.0, sp_cnt)
        self.status_label.setText(f"{desc} — 現在位置: ({x_um:.2f}, {y_um:.2f}) µm")

    def _on_manual_stage_move_error(self, msg: str) -> None:
        self.control_panel.set_busy(False)
        self.status_label.setText(f"ステージ操作エラー: {msg}")
        QMessageBox.warning(self, "ステージ操作エラー", msg)

    def _on_stage_jog(self, dx_um: float, dy_um: float) -> None:
        self._start_manual_stage_move("rel", dx_um, dy_um)

    def _on_stage_move_abs(self, x_um: float, y_um: float) -> None:
        self._start_manual_stage_move("abs", x_um, y_um)

    def _on_stage_home(self) -> None:
        ans = QMessageBox.question(
            self,
            "機械原点復帰の確認",
            "FC-401 の機械原点復帰 (h:) を実行します。ファイバーや対物レンズとの干渉がないことを確認してください。",
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if ans == QMessageBox.Ok:
            self._start_manual_stage_move("home")

    def _on_stage_refresh_pos(self) -> None:
        self._start_manual_stage_move("query")

    def _move_to_spot(self, spot_id: int) -> None:
        for sp in self._current_spots:
            if sp.spot_id == spot_id:
                self._start_manual_stage_move("abs", sp.best_x_um, sp.best_y_um)
                break

    def _run_auto_calibration(self) -> None:
        if self._is_motion_busy():
            return
        if self._estop_latched:
            QMessageBox.warning(self, "E-STOP 作動中", "「停止解除」を押してから自動視野校正を実行してください。")
            return
        self._stop_live_preview()
        try:
            self._ensure_hardware(new_session=False)
            assert self.stage is not None and self.camera is not None
            self.stage.reset_stop()
        except Exception as exc:
            QMessageBox.critical(self, "機器接続エラー", str(exc))
            return

        step_um = float(self.control_panel.cal_step_spin.value())
        self.control_panel.set_busy(True)
        self.camera_preview.set_controls_busy(True)
        self.view_tabs.setCurrentIndex(1)
        self.status_label.setText(f"自動視野校正を実行中 (X/Y ±{step_um:.1f} µm テスト移動＋位相相関解析)...")
        self._cal_worker = AutoCalibrateWorker(self.stage, self.camera, self.config.calibration, step_um)
        self._cal_worker.frame_captured_signal.connect(self._on_frame_captured)
        self._cal_worker.finished_signal.connect(self._on_auto_cal_finished)
        self._cal_worker.error_signal.connect(self._on_auto_cal_error)
        self._cal_worker.start()

    def _on_auto_cal_finished(self, res: AutoCalibrationResult) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self.config.calibration = res.calibration
        self._calibration_verified = True
        if self.camera is not None:
            self.camera.calibration = res.calibration
        self.camera_preview.set_laser_center(res.calibration.laser_center_px)
        self.control_panel.refresh_tile_preview(res.calibration)
        m = res.calibration.pixel_to_stage_matrix
        summary = (
            f"自動視野校正 完了\n"
            f"・実視野サイズ: {res.fov_x_um:.1f} × {res.fov_y_um:.1f} µm ({res.calibration.image_width_px}×{res.calibration.image_height_px} px)\n"
            f"・スケール: {res.calibration.um_per_px():.4f} µm/px\n"
            f"・変換行列 M = [[{m[0][0]:.4f}, {m[0][1]:.4f}], [{m[1][0]:.4f}, {m[1][1]:.4f}]]\n"
            f"・検出シフト (+{res.step_um:.1f} µm移動): X=({res.shift_x_px[0]:.1f}, {res.shift_x_px[1]:.1f}) px, "
            f"Y=({res.shift_y_px[0]:.1f}, {res.shift_y_px[1]:.1f}) px"
        )
        self.status_label.setText(
            f"自動視野校正完了: 1視野 {res.fov_x_um:.1f}×{res.fov_y_um:.1f} µm ({res.calibration.um_per_px():.4f} µm/px)"
        )
        QMessageBox.information(self, "自動視野校正 完了", summary)

    def _on_auto_cal_error(self, msg: str) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self.view_tabs.setCurrentIndex(1)
        self.status_label.setText(f"自動視野校正エラー: {msg}")
        QMessageBox.warning(self, "自動視野校正エラー", msg)

    def _register_current_corner(self, which: str) -> None:
        if self._is_motion_busy():
            return
        try:
            self._ensure_hardware(new_session=False)
            assert self.stage is not None
            x_um, y_um = self.stage.get_position_um()
            self.control_panel.stage_jog_panel.update_position(x_um, y_um, self.config.stage.um_per_pulse)
            self.control_panel.register_scan_corner(which, x_um, y_um)
            label = "角A (始点)" if which == "a" else "角B (終点)"
            self.status_label.setText(f"スキャン範囲 {label} を現在位置 ({x_um:.2f}, {y_um:.2f}) µm に登録しました（座標範囲モードに切替済）。")
        except Exception as exc:
            QMessageBox.warning(self, "座標取得エラー", str(exc))

    def _open_calibration(self) -> None:
        dlg = CalibrationDialog(self.config.calibration, parent=self)
        if dlg.exec():
            self.config.calibration = dlg.calibration_model
            self._calibration_verified = True
            if self.camera is not None:
                self.camera.calibration = self.config.calibration
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
            self.control_panel.refresh_tile_preview(self.config.calibration)
            self.status_label.setText(
                f"キャリブレーション更新: レーザー中心={self.config.calibration.laser_center_px}, "
                f"スケール={self.config.calibration.um_per_px():.4f} µm/px"
            )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._stop_live_preview()
        self.trigger_estop()
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait(3000)
        if self._cal_worker is not None and self._cal_worker.isRunning():
            self._cal_worker.wait(3000)
        if self._move_worker is not None and self._move_worker.isRunning():
            self._move_worker.wait(3000)
        if self.session_store is not None:
            self.session_store.close()
        self._disconnect_hardware()
        super().closeEvent(event)
