from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal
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
from src.drivers.counter_c8855 import CounterC8855Driver
from src.drivers.dispenser_sc210 import DispenserSC210
from src.drivers.picoharp300 import LivePicoHarpSettings, PicoHarp300Driver
from src.drivers.stage_fc401 import StageFC401
from src.drivers.thorcam import ThorCamDriver
from src.gui.calibration_dialog import CalibrationDialog
from src.gui.camera_preview_panel import CameraPreviewPanel
from src.gui.control_panels import ControlPanel
from src.gui.counter_panel import CounterPanel
from src.gui.g2_canvas import G2Canvas
from src.gui.map_canvas import MapCanvas
from src.gui.mobile_panel import MobileRemotePanel
from src.gui.picoquant_panel import PicoQuantPanel
from src.io.session_store import SessionStore
from src.mobile.hub_controller import NativeMobileHubBridge
from src.mobile.points_store import RegisteredPointStore
from src.models import (
    CameraFrame,
    EmergencyStopError,
    G2Result,
    RegisteredPoint,
    ScatterSpot,
    SpotStatus,
    StitchedMap,
    WorkflowPhase,
    WorkflowProgress,
)
from src.sim_world import VirtualSampleWorld
from src.vision.auto_calibrator import AutoCalibrationResult, AutoPixelCalibrator
from src.vision.scatter_stitcher import ScatterStitcher

logger = logging.getLogger(__name__)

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


class LiveCaptureWorker(QThread):
    """Non-blocking single-frame ThorCam grabber using cached stage coordinates (no FC-401 q: I/O)."""

    frame_ready = Signal(object, str, object)
    error_signal = Signal(str)

    def __init__(self, camera: ThorCamDriver, stage_x_um: float, stage_y_um: float) -> None:
        super().__init__()
        self.camera = camera
        self.stage_x_um = float(stage_x_um)
        self.stage_y_um = float(stage_y_um)

    def run(self) -> None:
        try:
            frame = self.camera.capture_frame(self.stage_x_um, self.stage_y_um)
            self.frame_ready.emit(
                frame.image,
                f"ライブ表示 ({self.stage_x_um:.1f}, {self.stage_y_um:.1f}) µm",
                getattr(frame, "bit_depth", None),
            )
        except Exception as exc:
            self.error_signal.emit(str(exc))


class DiagnoseWorker(QThread):
    """Runs hardware connect/disconnect diagnostics off the GUI thread."""

    finished_signal = Signal(str, bool)

    def __init__(self, tests: list[tuple[str, Optional[object]]]) -> None:
        super().__init__()
        self.tests = tests
        self.stop_event = threading.Event()

    def run(self) -> None:
        lines: list[str] = []
        all_ok = True
        for name, drv in self.tests:
            if self.stop_event.is_set():
                lines.append(f"[ABORT] {name}: 中断されました")
                all_ok = False
                continue
            if drv is None:
                lines.append(f"[SKIP] {name}: 無効設定")
                continue
            try:
                drv.connect()  # type: ignore[attr-defined]
                drv.disconnect()  # type: ignore[attr-defined]
                mode_tag = "仮想" if getattr(getattr(drv, "config", None), "simulation", True) else "実機"
                lines.append(f"[OK] {name} ({mode_tag})")
            except Exception as exc:
                all_ok = False
                lines.append(f"[NG] {name}: {exc}")
        self.finished_signal.emit("\n".join(lines), all_ok)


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
            if self.stop_event.is_set():
                raise EmergencyStopError("Stage move aborted before start by emergency stop.")
            if self.dispenser is not None and self.dispenser.is_connected and not self.dispenser.needle_retracted:
                self.dispenser.retract_needle(stop_event=self.stop_event)
            if self.stop_event.is_set():
                raise EmergencyStopError("Stage move aborted by emergency stop.")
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


class DispenserWorker(QThread):
    """GUIスレッドやライブ映像・緊急停止をブロックせずに SC-210 Z 軸操作を実行するワーカー。"""

    finished_signal = Signal(dict, str)
    error_signal = Signal(str)

    def __init__(
        self,
        dispenser: DispenserSC210,
        mode: str,
        value_um: float = 0.0,
        dwell_ms: int = 100,
        drops: int = 1,
    ) -> None:
        super().__init__()
        self.dispenser = dispenser
        self.mode = mode  # "query" | "jog" | "abs" | "retract" | "set_zero" | "dispense"
        self.value_um = float(value_um)
        self.dwell_ms = int(dwell_ms)
        self.drops = int(drops)
        self.stop_event = threading.Event()

    def _cached_status_snapshot(self) -> dict:
        sensors = dict(getattr(self.dispenser, "_last_sensors", {}))
        return {
            "z_um": float(getattr(self.dispenser, "_z_um", 0.0)),
            "z_pulses": int(getattr(self.dispenser, "_z_pulses", 0)),
            "moving": bool(sensors.get("moving", False)),
            "norg": bool(sensors.get("norg", False)),
            "org": bool(sensors.get("org", False)),
            "cw_limit": bool(sensors.get("cw_limit", False)),
            "ccw_limit": bool(sensors.get("ccw_limit", False)),
            "sw_limit": bool(sensors.get("sw_limit", False)),
            "err_code": str(sensors.get("err_code", "0")),
            "raw_reply": str(getattr(self.dispenser, "_last_status_reply", "") or ""),
            "needle_retracted": bool(self.dispenser.needle_retracted),
            "um_per_pulse": float(getattr(self.dispenser, "_UM_PER_PULSE", 0.25)),
        }

    def run(self) -> None:
        try:
            if self.mode == "query":
                st = self.dispenser.get_status(stop_event=self.stop_event)
                self.finished_signal.emit(st, "SC-210 の現在状態を再読込しました")
                return
            if self.stop_event.is_set():
                raise EmergencyStopError("SC-210 operation aborted before start by emergency stop.")
            if self.mode == "jog":
                z_um = self.dispenser.move_rel_um(self.value_um, stop_event=self.stop_event)
                desc = f"SC-210 Z ジョグ ({self.value_um:+.1f} µm) 完了 — 現在 Z={z_um:+.2f} µm"
            elif self.mode == "abs":
                z_um = self.dispenser.move_abs_um(self.value_um, stop_event=self.stop_event)
                desc = f"SC-210 Z 絶対移動完了 — 現在 Z={z_um:+.2f} µm"
            elif self.mode == "retract":
                self.dispenser.retract_needle(stop_event=self.stop_event, force=True)
                desc = "SC-210 機械原点復帰 (ORG) 完了"
            elif self.mode == "set_zero":
                self.dispenser.set_zero_position(stop_event=self.stop_event)
                desc = "SC-210 現在位置を Z=0.00 µm（退避基準）に設定しました"
            elif self.mode == "dispense":
                self.dispenser.dispense_once(
                    drop_um=self.value_um,
                    dwell_ms=self.dwell_ms,
                    drops=self.drops,
                    stop_event=self.stop_event,
                )
                desc = f"SC-210 塗布テスト完了 ({self.value_um:.1f} µm / {self.dwell_ms} ms × {self.drops} 回)"
            else:
                raise ValueError(f"Unknown dispenser mode: {self.mode}")
            try:
                st = self.dispenser.get_status(stop_event=self.stop_event)
            except Exception as status_exc:
                logger.exception("Trailing SC-210 get_status failed after %s completed", self.mode)
                st = self._cached_status_snapshot()
                desc = f"{desc}（※完了後の状態再取得に失敗: {status_exc}）"
            self.finished_signal.emit(st, desc)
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


class _MobileSignalRelay(QObject):
    """Thread-safe Qt signal relay bridging StageBtHub stdout reader thread to MainWindow."""

    command_received = Signal(str, object)
    status_received = Signal(object)


class CounterSingleShotWorker(QThread):
    """Non-blocking single-gate measurement worker for Hamamatsu C8855-01."""

    finished_signal = Signal(object)
    error_signal = Signal(str)

    def __init__(self, counter: CounterC8855Driver, gate_time_code: int) -> None:
        super().__init__()
        self.counter = counter
        self.gate_time_code = int(gate_time_code)
        self.stop_event = threading.Event()

    def run(self) -> None:
        try:
            self.counter.measure_single(gate_time_code=self.gate_time_code, stop_event=self.stop_event)
            self.finished_signal.emit(self.counter.get_snapshot())
        except Exception as exc:
            self.error_signal.emit(str(exc))


class WorkflowWorker(QThread):
    progress_signal = Signal(object)
    frame_captured_signal = Signal(object, str)
    map_updated_signal = Signal(object, object)
    g2_updated_signal = Signal(object, object)
    pause_requested_signal = Signal(object, str)
    flush_warning_signal = Signal(str)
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
        if self.engine.stop_event.is_set():
            return False
        self._resume_event.clear()
        if self.engine.stop_event.is_set():
            return False
        self.pause_requested_signal.emit(phase, message)
        while not self._resume_event.wait(timeout=0.05):
            if self.engine.stop_event.is_set():
                return False
        if self.engine.stop_event.is_set():
            return False
        return self._resume_ok

    def run(self) -> None:
        try:
            self.engine.on_progress = lambda p: self.progress_signal.emit(p)
            self.engine.on_frame_captured = lambda img, lbl: self.frame_captured_signal.emit(img, lbl)
            self.engine.on_map_updated = lambda m, s: self.map_updated_signal.emit(m, list(s))
            self.engine.on_g2_updated = lambda sp, g2: self.g2_updated_signal.emit(sp, g2)

            if self.engine.stop_event.is_set():
                raise EmergencyStopError("Workflow aborted before start by emergency stop.")

            if self.action == "full":
                m, s = self.engine.run_full_pipeline(wait_for_resume=self._wait_for_resume)
            elif self.action == "dispense":
                self.engine.run_dispense_only()
                m, s = self.stitched_map, self.spots
            elif self.action == "scatter":
                m, s = self.engine.run_scatter_scan_only()
            elif self.action == "search":
                s = self.engine.run_single_photon_search_only(self.spots, stitched_map=self.stitched_map)
                m = self.stitched_map
            else:
                raise ValueError(f"Unknown workflow action: {self.action}")

            if self.engine.session_store is not None:
                try:
                    self.engine.session_store.flush(timeout=10.0)
                except Exception as flush_exc:
                    logger.exception("Failed flushing session store")
                    self.flush_warning_signal.emit(str(flush_exc))
            self.finished_signal.emit(m, s)
        except EmergencyStopError as exc:
            if self.engine.session_store is not None and hasattr(self.engine.session_store, "save_error_log"):
                try:
                    self.engine.session_store.save_error_log(str(exc), phase=WorkflowPhase.STOPPED)
                except Exception:
                    logger.exception("Failed saving stop error log")
            self.error_signal.emit(f"Stopped: {exc}")
        except Exception as exc:
            if self.engine.session_store is not None and hasattr(self.engine.session_store, "save_error_log"):
                try:
                    self.engine.session_store.save_error_log(str(exc), phase=WorkflowPhase.ERROR)
                except Exception:
                    logger.exception("Failed saving workflow error log")
            self.error_signal.emit(str(exc))


class MainWindow(QMainWindow):
    """Integrated PySide6 GUI for Automated QD Dispense -> Red Scatter Stitch -> Single-Photon Search."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        parent: Optional[QWidget] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        super().__init__(parent)
        self._config_path: Optional[Path] = Path(config_path) if config_path is not None else None
        self.setWindowTitle("QD Single-Photon Finder — FC-401 × SC-210 × ThorCam × PicoHarp 300 × C8855-01")
        self.resize(1360, 860)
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
        self.counter: Optional[CounterC8855Driver] = None
        self.session_store: Optional[SessionStore] = None
        self.engine: Optional[WorkflowEngine] = None
        self.worker: Optional[WorkflowWorker] = None
        self._cal_worker: Optional[AutoCalibrateWorker] = None
        self._move_worker: Optional[StageMoveWorker] = None
        self._disp_worker: Optional[DispenserWorker] = None
        self._live_worker: Optional[LiveCaptureWorker] = None
        self._diag_worker: Optional[DiagnoseWorker] = None
        self._counter_single_worker: Optional[CounterSingleShotWorker] = None
        self._retiring_store_threads: list[threading.Thread] = []

        self._connected_signature: Optional[tuple] = None
        self._device_signatures: dict[str, tuple] = {}
        self._applied_camera_exposure: Optional[float] = None
        self._applied_camera_cal_id: Optional[int] = None
        self._applied_picoharp_params: Optional[tuple[int, int, str]] = None
        self._pending_exposure_ms: Optional[float] = None
        self._spots_from_single_frame: bool = False
        self._estop_latched: bool = False
        self._closing: bool = False
        self._live_active: bool = False
        self._calibration_verified: bool = False
        self._calibrated_um_per_pulse: float = float(self.config.stage.um_per_pulse)
        self._current_map: Optional[StitchedMap] = None
        self._current_spots: list[ScatterSpot] = []
        self._last_ch0_cps: float = 0.0
        self._last_ch1_cps: float = 0.0
        self._last_flush_warning: Optional[str] = None

        # Mobile remote hub (Native x64 BLE GATT + WebSocket) & registered points store
        points_path: Optional[Path] = (
            (self._config_path.parent / self.config.mobile.points_file)
            if self._config_path is not None
            else None
        )
        self.point_store = RegisteredPointStore(points_path)
        self._mobile_relay = _MobileSignalRelay(self)
        self._mobile_relay.command_received.connect(self._on_mobile_command, Qt.QueuedConnection)
        self._mobile_relay.status_received.connect(self._on_mobile_status, Qt.QueuedConnection)
        self._mobile_hub: Optional[NativeMobileHubBridge] = None
        self._stage_trail: list[tuple[float, float]] = [(0.0, 0.0)]
        self._map_version: int = 0
        self._cam_version: int = 0
        self._last_mobile_cam_push: float = 0.0
        self._last_mobile_cps_push: float = 0.0

        # Layout: Top Stepper Bar + Main Horizontal Splitter
        central = QWidget()
        self.setCentralWidget(central)
        outer_layout = QVBoxLayout(central)
        outer_layout.setContentsMargins(8, 8, 8, 6)
        outer_layout.setSpacing(6)

        all_sim_init = ControlPanel.all_devices_sim(self.config)
        self.stepper_bar = WorkflowStepperBar()
        self.stepper_bar.set_mode_text(all_sim_init, self.config.picoharp.acquisition_mode)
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
        map_hint = QLabel("広域散乱マップ（輝点クリックで選択・任意点クリックで目標欄へ入力 ／ 「🎯 選択輝点へレーザー移動」で照射）")
        map_hint.setStyleSheet("color: #8b949e; font-size: 11px; padding-left: 4px;")
        self.map_canvas = MapCanvas()
        map_tab_layout.addWidget(map_hint)
        map_tab_layout.addWidget(self.map_canvas, stretch=1)

        self.camera_preview = CameraPreviewPanel(initial_exposure_ms=self.config.camera.exposure_ms)
        self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
        self.picoquant_panel = PicoQuantPanel(self.config.picoharp)
        self.counter_panel = CounterPanel(self.config.counter)
        self.mobile_panel = MobileRemotePanel(self.config.mobile)
        self.view_tabs.addTab(map_tab, "🗺 広域散乱マップ")
        self.view_tabs.addTab(self.camera_preview, "📷 カメラ生画像 / 処理中")
        self.view_tabs.addTab(self.picoquant_panel, "📊 PicoQuant 相関・寿命")
        self.view_tabs.addTab(self.counter_panel, "⚡ C8855-01 カウンタ")
        self.view_tabs.addTab(self.mobile_panel, "📱 スマホ操作")

        g2_hint = QLabel("リアルタイム二次相関関数 g(2)(τ)（赤破線より下で単一光子候補）")
        g2_hint.setStyleSheet("color: #8b949e; font-size: 11px; padding-left: 4px;")
        self.g2_canvas = G2Canvas(threshold=self.config.workflow.single_photon_threshold)

        right_layout.addWidget(self.view_tabs, stretch=3)
        right_layout.addWidget(g2_hint)
        right_layout.addWidget(self.g2_canvas, stretch=2)

        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(120)
        self._live_timer.timeout.connect(self._on_live_timer_tick)
        self._live_busy = False

        self._pq_live_timer = QTimer(self)
        self._pq_live_timer.setInterval(140)
        self._pq_live_timer.timeout.connect(self._on_pq_live_poll)

        self._counter_timer = QTimer(self)
        self._counter_timer.setInterval(120)
        self._counter_timer.timeout.connect(self._on_counter_poll)

        splitter.addWidget(self.control_panel)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(1, 1)
        outer_layout.addWidget(splitter, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        mode_text = "シミュレーションモード" if all_sim_init else "実機モード"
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
        self.control_panel.disp_refresh_requested.connect(self._on_disp_refresh)
        self.control_panel.disp_z_jog_requested.connect(self._on_disp_z_jog)
        self.control_panel.disp_z_abs_requested.connect(self._on_disp_z_abs)
        self.control_panel.disp_retract_org_requested.connect(self._on_disp_retract_org)
        self.control_panel.disp_set_zero_requested.connect(self._on_disp_set_zero)
        self.control_panel.disp_test_requested.connect(self._on_disp_test)
        self.control_panel.estop_clicked.connect(self.trigger_estop)
        self.control_panel.estop_reset_clicked.connect(self.reset_estop)
        self.control_panel.reconnect_clicked.connect(self._reconnect_hardware_manual)
        self.control_panel.diagnose_clicked.connect(self._diagnose_hardware)
        self.control_panel.save_config_clicked.connect(self._save_config_dialog)
        self.control_panel.mode_changed.connect(self._on_mode_changed)
        self.control_panel.exposure_setting_changed.connect(self._on_config_exposure_changed)
        self.control_panel.spot_row_selected.connect(self._on_spot_selected)
        self.control_panel.move_to_spot_clicked.connect(self._move_to_spot)
        self.control_panel.prev_spot_clicked.connect(lambda: self._step_selected_spot(-1))
        self.control_panel.next_spot_clicked.connect(lambda: self._step_selected_spot(1))
        self.control_panel.export_spots_clicked.connect(self._export_spots_csv_dialog)
        self.map_canvas.spot_selected.connect(self._on_spot_selected)
        self.map_canvas.coord_clicked.connect(self._on_map_coord_clicked)
        self.camera_preview.snapshot_requested.connect(self._capture_single_preview)
        self.camera_preview.live_toggled.connect(self._on_live_preview_toggled)
        self.camera_preview.exposure_changed.connect(self._on_preview_exposure_changed)
        self.camera_preview.detect_spots_requested.connect(self._detect_spots_from_current_frame)
        self.camera_preview.pixel_clicked.connect(self._on_camera_pixel_clicked)
        self.camera_preview.laser_center_picked.connect(self._on_laser_center_picked)
        self.picoquant_panel.start_requested.connect(self._on_pq_live_start)
        self.picoquant_panel.stop_requested.connect(self._on_pq_live_stop)
        self.picoquant_panel.clear_requested.connect(self._on_pq_live_clear)
        self.picoquant_panel.apply_settings_requested.connect(self._on_pq_live_apply_settings)
        self.counter_panel.start_requested.connect(self._on_counter_start)
        self.counter_panel.stop_requested.connect(self._on_counter_stop)
        self.counter_panel.single_shot_requested.connect(self._on_counter_single_shot)
        self.counter_panel.clear_requested.connect(self._on_counter_clear)
        self.counter_panel.pmt_power_toggled.connect(self._on_counter_pmt_toggled)
        self.counter_panel.dark_cps_changed.connect(self._on_counter_dark_changed)
        self.counter_panel.peak_reset_requested.connect(self._on_counter_peak_reset)
        self.mobile_panel.start_hub_requested.connect(self._start_mobile_hub)
        self.mobile_panel.stop_hub_requested.connect(self._stop_mobile_hub)
        self.mobile_panel.register_current_requested.connect(
            lambda lbl, note: self._register_point(None, None, lbl, note, source="pc")
        )
        self.mobile_panel.move_to_point_requested.connect(self._move_to_registered_point)
        self.mobile_panel.promote_point_requested.connect(self._promote_registered_point_to_spot)
        self.mobile_panel.delete_point_requested.connect(self._delete_registered_point)
        self.mobile_panel.export_points_csv_requested.connect(self._export_registered_points_csv)

        # Sync any loaded registered points to PC map & mobile panel immediately
        self._sync_registered_points_ui()
        if self.config.mobile.enabled and self.config.mobile.auto_start:
            QTimer.singleShot(300, lambda: self._start_mobile_hub(self.config.mobile.port, self.config.mobile.ble_enabled))

    def _device_hw_signature(self, name: str) -> tuple:
        if name == "stage":
            return (bool(self.config.stage.simulation), self.config.stage.port, int(self.config.stage.baudrate))
        if name == "dispenser":
            return (
                bool(self.config.dispenser.simulation),
                bool(self.config.dispenser.enabled),
                self.config.dispenser.port,
                int(self.config.dispenser.baudrate),
            )
        if name == "camera":
            return (bool(self.config.camera.simulation),)
        if name == "picoharp":
            return (bool(self.config.picoharp.simulation), int(self.config.picoharp.device_index))
        if name == "counter":
            return (
                bool(self.config.counter.simulation),
                bool(self.config.counter.enabled),
                int(self.config.counter.board_id),
            )
        return ()

    def _current_hw_signature(self) -> tuple:
        return tuple(self._device_hw_signature(n) for n in ("stage", "dispenser", "camera", "picoharp", "counter"))

    def _save_active_config_quietly(self, context: str) -> str:
        if self._config_path is None or not self._config_path.exists():
            return ""
        try:
            self.config.save(self._config_path)
            return f"（{self._config_path.name} へ保存済）"
        except Exception:
            logger.exception("Failed saving config (%s) to %s", context, self._config_path)
            return ""

    def _cached_stage_xy(self) -> tuple[float, float]:
        if self.stage is None:
            return (0.0, 0.0)
        return (float(getattr(self.stage, "_x_um", 0.0)), float(getattr(self.stage, "_y_um", 0.0)))

    def _is_live_grab_running(self) -> bool:
        return self._live_worker is not None and self._live_worker.isRunning()

    def _wait_live_worker(self, timeout_ms: int = 3000) -> bool:
        self._stop_live_preview()
        if self._live_worker is not None and self._live_worker.isRunning():
            return self._live_worker.wait(timeout_ms)
        return True

    def _on_mode_changed(self, all_sim: bool, acq_mode: str) -> None:
        self.stepper_bar.set_mode_text(all_sim, acq_mode)
        if not self._estop_latched and not self._is_motion_busy():
            mode_text = "シミュレーションモード" if all_sim else "実機モード"
            self.status_label.setText(f"待機中 ({mode_text}) — 変更は次回の接続 / 実行時に反映されます")

    def _stop_live_preview(self) -> None:
        self._live_active = False
        if hasattr(self, "_live_timer") and self._live_timer.isActive():
            self._live_timer.stop()
        if hasattr(self, "camera_preview"):
            self.camera_preview.set_live_checked(False)

    def _apply_exposure_to_camera(self, exposure_ms: float) -> None:
        val = float(exposure_ms)
        if self._is_motion_busy():
            self._pending_exposure_ms = val
            return
        if self._is_live_grab_running():
            self._pending_exposure_ms = val
            return
        if self.camera is not None and self.camera.is_connected:
            if self._applied_camera_exposure is not None and abs(self._applied_camera_exposure - val) <= 1e-6:
                self._pending_exposure_ms = None
                return
            try:
                self.camera.set_exposure_ms(val)
                actual = float(getattr(self.camera, "exposure_ms", val))
                self._applied_camera_exposure = actual
                self._pending_exposure_ms = None
            except Exception as exc:
                logger.exception("Failed updating camera exposure")
                self.status_label.setText(f"露光時間の反映に失敗しました: {exc}")

    def _on_preview_exposure_changed(self, exposure_ms: float) -> None:
        val = float(exposure_ms)
        self.config.camera.exposure_ms = val
        self.control_panel.cam_exp_spin.blockSignals(True)
        self.control_panel.cam_exp_spin.setValue(val)
        self.control_panel.cam_exp_spin.blockSignals(False)
        self._apply_exposure_to_camera(val)

    def _on_config_exposure_changed(self, exposure_ms: float) -> None:
        val = float(exposure_ms)
        self.config.camera.exposure_ms = val
        self.camera_preview.set_exposure_value(val)
        self._apply_exposure_to_camera(val)

    def _capture_single_preview(self) -> None:
        if (
            (self.worker is not None and self.worker.isRunning())
            or (self._cal_worker is not None and self._cal_worker.isRunning())
            or (self._diag_worker is not None and self._diag_worker.isRunning())
        ):
            self.status_label.setText("処理実行中のため単発撮影を実行できません。")
            return
        if self._live_active or self._is_live_grab_running():
            if not self._wait_live_worker(3000):
                self.status_label.setText("ライブ撮影スレッドが停止待機中のため、少し待って再試行してください。")
                return
        move_running = (self._move_worker is not None and self._move_worker.isRunning()) or (
            self._disp_worker is not None and self._disp_worker.isRunning()
        )
        try:
            if move_running:
                if self.camera is None or not self.camera.is_connected:
                    QMessageBox.information(self, "移動中", "ステージ移動中は接続済みカメラのみ単発撮影できます。")
                    return
                sx, sy = self._cached_stage_xy()
            else:
                self._ensure_hardware(require={"camera"}, new_session=False)
                assert self.camera is not None
                if self.stage is not None and self.stage.is_connected:
                    sx, sy = self.stage.get_position_um()
                else:
                    sx, sy = (0.0, 0.0)
            frame = self.camera.capture_frame(sx, sy)
            self.view_tabs.setCurrentIndex(1)
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
            self.camera_preview.update_frame(
                frame.image,
                f"単発プレビュー ({sx:.1f}, {sy:.1f}) µm",
                bit_depth=getattr(frame, "bit_depth", None),
                stage_xy=(sx, sy),
            )
            self._push_mobile_camera_frame(frame.image, getattr(frame, "bit_depth", None), force=True)
            self.status_label.setText(
                f"カメラ1枚撮影完了 (max={float(frame.image.max()):.0f}, med={float(np.median(frame.image[::4, ::4])):.1f})"
            )
        except Exception as exc:
            QMessageBox.warning(self, "カメラ撮影エラー", str(exc))

    def _detect_spots_from_current_frame(self) -> None:
        """現在表示中の1枚（未撮影なら1枚取得）から横ファイバー上の輝点座標を即抽出しテーブル＆マップへ反映する。"""
        if self._is_motion_busy():
            self.status_label.setText("処理実行中のため輝点検出を実行できません。")
            return
        if self._live_active or self._is_live_grab_running():
            if not self._wait_live_worker(3000):
                self.status_label.setText("ライブ撮影スレッド停止待機中です。少し待って再試行してください。")
                return
        try:
            self.control_panel.apply_to_config(self.config)
            if self.camera_preview.last_raw_frame is None:
                self._capture_single_preview()
            raw = self.camera_preview.last_raw_frame
            if raw is None or raw.size == 0:
                return
            sx, sy = self.camera_preview.last_stage_xy
            h, w = raw.shape[:2]
            cal = self.config.calibration
            if cal.image_width_px != w or cal.image_height_px != h:
                old_w = max(1, int(cal.image_width_px))
                old_h = max(1, int(cal.image_height_px))
                cu, cv = cal.laser_center_px
                cal.laser_center_px = (float(cu * (w / old_w)), float(cv * (h / old_h)))
                cal.image_width_px = int(w)
                cal.image_height_px = int(h)
                self._applied_camera_cal_id = None
                self.camera_preview.set_laser_center(cal.laser_center_px)
            default_bd = 8 if raw.dtype == np.uint8 else 16
            bit_depth = int(self.camera_preview._last_bit_depth or default_bd)
            frame = CameraFrame(
                image=raw,
                stage_x_um=sx,
                stage_y_um=sy,
                exposure_ms=float(self.config.camera.exposure_ms),
                timestamp=time.time(),
                bit_depth=bit_depth,
            )
            wf = self.config.workflow
            spots, band = ScatterStitcher.detect_spots_in_frame(
                frame,
                cal,
                sigma_threshold=wf.spot_sigma_threshold,
                min_separation_um=wf.min_spot_separation_um,
                max_spots=wf.max_candidates,
                fiber_band_only=bool(wf.fiber_band_only),
                fiber_band_half_px=int(wf.fiber_band_half_px),
            )
            self.camera_preview.set_detected_spots(spots, fiber_band_y=band)
            # Single-frame map so table selection & Step 3-4 work immediately without multi-tile scanning
            single_map = ScatterStitcher.stitch_frames([frame], cal)
            self._current_map = single_map
            self._current_spots = list(spots)
            self._spots_from_single_frame = True
            self.map_canvas.set_map(single_map, self._current_spots)
            self.control_panel.update_spots(self._current_spots, reset_selection=True)
            band_txt = f"Y=[{band[0]}..{band[1]}]px" if band is not None else "全面"
            self.status_label.setText(
                f"1枚輝点検出完了 ({band_txt}): {len(spots)} 個の輝点座標を取得しました（クリックで選択・移動可能）"
            )
        except Exception as exc:
            logger.exception("Single-frame spot detection failed")
            QMessageBox.warning(self, "輝点検出エラー", str(exc))

    def _on_camera_pixel_clicked(self, u: float, v: float) -> None:
        raw = self.camera_preview.last_raw_frame
        if raw is None or raw.size == 0:
            return
        sx0, sy0 = self.camera_preview.last_stage_xy
        cal = self.config.calibration
        # If user clicked near an overlaid detected spot, select it directly
        best_spot: Optional[ScatterSpot] = None
        best_d2 = 18.0 ** 2
        for sp in self.camera_preview._overlay_spots:
            d2 = (sp.map_px_x - u) ** 2 + (sp.map_px_y - v) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_spot = sp
        if best_spot is not None:
            self._on_spot_selected(best_spot.spot_id)
            self.control_panel.stage_jog_panel.sync_target_inputs(best_spot.best_x_um, best_spot.best_y_um)
            self.status_label.setText(
                f"輝点 #{best_spot.spot_id} を選択: 画素 ({best_spot.map_px_x:.1f}, {best_spot.map_px_y:.1f}) px "
                f"→ ステージ ({best_spot.best_x_um:.2f}, {best_spot.best_y_um:.2f}) µm"
            )
            return
        tx, ty = cal.pixel_to_stage_um(u, v, sx0, sy0)
        self.control_panel.stage_jog_panel.sync_target_inputs(tx, ty)
        self.status_label.setText(
            f"クリック座標: 画素 ({u:.1f}, {v:.1f}) px → FC-401 目標 ({tx:.2f}, {ty:.2f}) µm "
            f"（「手動ステージ → 指定座標へ移動」でそのまま移動できます）"
        )

    def _on_laser_center_picked(self, u: float, v: float) -> None:
        self.config.calibration.laser_center_px = (float(u), float(v))
        if self.camera is not None:
            self.camera.calibration = self.config.calibration
            self._applied_camera_cal_id = id(self.config.calibration)
        self.camera_preview.set_laser_center((float(u), float(v)))
        self.control_panel.refresh_tile_preview(self.config.calibration)
        saved = self._save_active_config_quietly("laser_center_px")
        self.status_label.setText(
            f"🎯 レーザー照射中心を ({u:.1f}, {v:.1f}) px に登録しました{saved} — 以後の輝点移動はこの点へ合わせます"
        )

    def _on_map_coord_clicked(self, x_um: float, y_um: float) -> None:
        self.control_panel.stage_jog_panel.sync_target_inputs(x_um, y_um)
        self.status_label.setText(
            f"マップ座標 ({x_um:.2f}, {y_um:.2f}) µm を目標欄にセットしました（「手動ステージ → 指定座標へ移動」でレーザー移動可能）"
        )

    def _step_selected_spot(self, delta: int) -> None:
        if not self._current_spots:
            return
        cur_id = self.control_panel.selected_spot_id()
        idx = 0
        if cur_id is not None:
            for i, sp in enumerate(self._current_spots):
                if sp.spot_id == cur_id:
                    idx = (i + delta) % len(self._current_spots)
                    break
        elif delta < 0:
            idx = len(self._current_spots) - 1
        sp = self._current_spots[idx]
        self._on_spot_selected(sp.spot_id)
        self.control_panel.stage_jog_panel.sync_target_inputs(sp.best_x_um, sp.best_y_um)
        self.status_label.setText(
            f"輝点 #{sp.spot_id} ({idx + 1}/{len(self._current_spots)}) を選択: "
            f"({sp.best_x_um:.2f}, {sp.best_y_um:.2f}) µm — 「🎯 選択輝点へレーザー移動」で移動できます"
        )

    def _export_spots_csv_dialog(self) -> None:
        if not self._current_spots:
            QMessageBox.information(self, "輝点なし", "保存できる検出輝点がまだありません。")
            return
        default_path = (
            str((self.session_store.session_dir / "all_spots.csv").resolve())
            if self.session_store is not None
            else str(Path("detected_spots.csv").resolve())
        )
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "検出輝点座標 CSV を保存",
            default_path,
            "CSV Files (*.csv)",
        )
        if not path_str:
            return
        try:
            import csv
            import io
            from src.io.session_store import SUMMARY_CSV_HEADER, _atomic_write_text, _spot_summary_row

            buf = io.StringIO(newline="")
            writer = csv.writer(buf)
            writer.writerow(SUMMARY_CSV_HEADER)
            for sp in self._current_spots:
                writer.writerow(_spot_summary_row(sp))
            _atomic_write_text(Path(path_str), buf.getvalue(), encoding="utf-8-sig")
            self.status_label.setText(f"輝点座標 ({len(self._current_spots)} 点) を保存しました: {path_str}")
        except Exception as exc:
            logger.exception("Failed exporting spots CSV")
            QMessageBox.critical(self, "CSV保存エラー", f"輝点座標を保存できませんでした:\n{exc}")

    def _on_live_preview_toggled(self, active: bool) -> None:
        if not active:
            self._stop_live_preview()
            return
        if (
            (self.worker is not None and self.worker.isRunning())
            or (self._cal_worker is not None and self._cal_worker.isRunning())
            or (self._diag_worker is not None and self._diag_worker.isRunning())
        ):
            self._stop_live_preview()
            return
        move_running = (self._move_worker is not None and self._move_worker.isRunning()) or (
            self._disp_worker is not None and self._disp_worker.isRunning()
        )
        try:
            if move_running:
                if self.camera is None or not self.camera.is_connected:
                    self._stop_live_preview()
                    QMessageBox.information(self, "移動中", "ステージ移動中は接続済みカメラのみライブ表示できます。")
                    return
            else:
                self._ensure_hardware(require={"camera"}, new_session=False)
            self._live_active = True
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
            self.view_tabs.setCurrentIndex(1)
            self._on_live_timer_tick()
        except Exception as exc:
            self._stop_live_preview()
            QMessageBox.warning(self, "ライブ表示エラー", str(exc))

    def _on_live_timer_tick(self) -> None:
        if not self._live_active or self._closing:
            self._stop_live_preview()
            return
        if self._live_busy or self._is_live_grab_running():
            return
        if (
            (self.worker is not None and self.worker.isRunning())
            or (self._cal_worker is not None and self._cal_worker.isRunning())
            or (self._diag_worker is not None and self._diag_worker.isRunning())
        ):
            self._stop_live_preview()
            return
        if self.camera is None or not self.camera.is_connected:
            self._stop_live_preview()
            return
        self._live_busy = True
        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.wait(100)
            if self._live_worker.isRunning():
                self._live_busy = False
                return
        # ライブ中は FC-401 への余計な q: 通信を避けキャッシュ座標のみ参照し、カメラ取得は別スレッドで実行する
        sx, sy = self._cached_stage_xy()
        self._live_worker = LiveCaptureWorker(self.camera, sx, sy)
        self._live_worker.frame_ready.connect(self._on_live_frame_ready)
        self._live_worker.error_signal.connect(self._on_live_frame_error)
        self._live_worker.start()

    def _on_live_frame_ready(self, image: object, label: str, bit_depth: object) -> None:
        self._live_busy = False
        if self._pending_exposure_ms is not None:
            pending = self._pending_exposure_ms
            self._pending_exposure_ms = None
            self._apply_exposure_to_camera(pending)
        if self._closing or not self._live_active:
            return
        try:
            self.camera_preview.update_frame(
                image,  # type: ignore[arg-type]
                label,
                bit_depth=bit_depth if isinstance(bit_depth, int) else None,
                stage_xy=self._cached_stage_xy(),
            )
            self._push_mobile_camera_frame(image, bit_depth if isinstance(bit_depth, int) else None, force=False)
        except Exception as exc:
            logger.exception("Live frame render failed")
            self.status_label.setText(f"ライブ描画エラー: {exc}")
        if self._live_active and not self._closing:
            self._live_timer.start(120)

    def _on_live_frame_error(self, msg: str) -> None:
        self._live_busy = False
        self._stop_live_preview()
        if not self._closing:
            self.status_label.setText(f"ライブ表示停止: {msg}")

    def _retire_session_store(self, store: SessionStore) -> None:
        def _close_store() -> None:
            try:
                store.close()
            except Exception:
                logger.exception("Failed closing retired SessionStore")

        t = threading.Thread(target=_close_store, name="session_close", daemon=True)
        self._retiring_store_threads = [th for th in self._retiring_store_threads if th.is_alive()]
        self._retiring_store_threads.append(t)
        t.start()

    def _disconnect_hardware(self) -> None:
        if not self._wait_live_worker(3000):
            raise RuntimeError("ライブカメラ撮影スレッドが停止中のため切断を延期しました。")
        self._stop_picoquant_live()
        self._stop_counter_stream()
        for hw in (self.stage, self.dispenser, self.camera, self.picoharp, self.counter):
            if hw is not None:
                try:
                    hw.disconnect()
                except Exception:
                    logger.exception("Failed disconnecting hardware %r", hw)
        self.stage = None
        self.dispenser = None
        self.camera = None
        self.picoharp = None
        self.counter = None
        self.engine = None
        self._connected_signature = None
        self._device_signatures.clear()
        self._applied_camera_exposure = None
        self._applied_camera_cal_id = None
        self._applied_picoharp_params = None
        if hasattr(self, "control_panel") and hasattr(self.control_panel, "dispenser_panel"):
            self.control_panel.dispenser_panel.set_disconnected()
        if hasattr(self, "picoquant_panel"):
            self.picoquant_panel.set_device_badge({})
        if hasattr(self, "counter_panel"):
            self.counter_panel.set_disconnected()

    def _disconnect_single_device(self, name: str) -> None:
        if name == "picoharp":
            self._stop_picoquant_live()
        elif name == "counter":
            self._stop_counter_stream()
        hw = getattr(self, name, None)
        if hw is not None:
            try:
                hw.disconnect()
            except Exception:
                logger.exception("Failed disconnecting %s", name)
        setattr(self, name, None)
        self._device_signatures.pop(name, None)
        if name == "camera":
            self._applied_camera_exposure = None
            self._applied_camera_cal_id = None
        elif name == "picoharp":
            self._applied_picoharp_params = None
            if hasattr(self, "picoquant_panel"):
                self.picoquant_panel.set_device_badge({})
        elif name == "counter" and hasattr(self, "counter_panel"):
            self.counter_panel.set_disconnected()
        elif name == "dispenser" and hasattr(self, "control_panel") and hasattr(self.control_panel, "dispenser_panel"):
            self.control_panel.dispenser_panel.set_disconnected()

    def _format_hw_status_summary(self, failed_map: Optional[dict[str, str]] = None) -> tuple[str, bool]:
        failed = failed_map or {}

        def _tag(is_sim: bool) -> str:
            return "仮想" if is_sim else "実機"

        def _line(key: str, label: str, extra: str, enabled: bool = True) -> str:
            if not enabled:
                return f"{label}: 無効"
            if key in failed:
                return f"{label}: エラー ({failed[key]})"
            drv = getattr(self, key, None)
            if drv is not None and getattr(drv, "is_connected", False):
                return f"{label}: 接続済 {extra}"
            return f"{label}: 未接続 {extra}"

        lines = [
            _line("stage", "FC-401", f"[{_tag(self.config.stage.simulation)} {self.config.stage.port}]"),
            _line(
                "dispenser",
                "SC-210",
                f"[{_tag(self.config.dispenser.simulation)} {self.config.dispenser.port}]",
                enabled=self.config.dispenser.enabled,
            ),
            _line("camera", "ThorCam", f"[{_tag(self.config.camera.simulation)}]"),
            _line(
                "picoharp",
                "PicoHarp",
                f"[{_tag(self.config.picoharp.simulation)} Dev#{self.config.picoharp.device_index}, {self.config.picoharp.acquisition_mode.upper()}]",
            ),
            _line(
                "counter",
                "C8855-01",
                f"[{_tag(self.config.counter.simulation)} WinUSB]",
                enabled=self.config.counter.enabled,
            ),
        ]
        return ("\n".join(lines), not failed)

    def _ensure_hardware(
        self,
        require: Optional[set[str]] = None,
        *,
        new_session: bool = False,
        force_reconnect: bool = False,
    ) -> WorkflowEngine:
        self.control_panel.apply_to_config(self.config)
        if abs(float(self.config.stage.um_per_pulse) - self._calibrated_um_per_pulse) > 1e-9:
            self._calibration_verified = False
            self._calibrated_um_per_pulse = float(self.config.stage.um_per_pulse)
        self.g2_canvas.set_threshold(self.config.workflow.single_photon_threshold)
        all_sim = ControlPanel.all_devices_sim(self.config)
        self.stepper_bar.set_mode_text(all_sim, self.config.picoharp.acquisition_mode)

        requested = (
            {"stage", "dispenser", "camera", "picoharp", "counter"}
            if require is None
            else set(require)
        )
        if not self.config.dispenser.enabled:
            requested.discard("dispenser")
            if self.dispenser is not None:
                self._disconnect_single_device("dispenser")
        if not self.config.counter.enabled:
            requested.discard("counter")
            if self.counter is not None:
                self._disconnect_single_device("counter")

        if force_reconnect and require is None:
            self._disconnect_hardware()

        labels = {
            "stage": "FC-401 ステージ",
            "dispenser": "SC-210 ディスペンサー",
            "camera": "ThorCam カメラ",
            "picoharp": "PicoHarp 300",
            "counter": "Hamamatsu C8855-01",
        }
        order = [k for k in ("stage", "dispenser", "camera", "picoharp", "counter") if k in requested]
        failed_map: dict[str, str] = {}

        for name in order:
            sig = self._device_hw_signature(name)
            drv = getattr(self, name, None)
            is_conn = drv is not None and bool(getattr(drv, "is_connected", False))
            if force_reconnect or (not is_conn) or (self._device_signatures.get(name) != sig):
                if name == "camera" and self._is_live_grab_running():
                    if not self._wait_live_worker(3000):
                        failed_map[name] = "ライブ撮影スレッド停止待機中"
                        continue
                self._disconnect_single_device(name)
                if name == "stage":
                    new_drv: object = StageFC401(
                        self.config.stage,
                        sim_world=self.sim_world if self.config.stage.simulation else None,
                        sim_time_scale=0.005,
                    )
                elif name == "dispenser":
                    new_drv = DispenserSC210(
                        self.config.dispenser,
                        sim_world=self.sim_world if self.config.dispenser.simulation else None,
                        sim_time_scale=0.005,
                    )
                elif name == "camera":
                    new_drv = ThorCamDriver(
                        self.config.camera,
                        self.config.calibration,
                        sim_world=self.sim_world if self.config.camera.simulation else None,
                    )
                elif name == "picoharp":
                    new_drv = PicoHarp300Driver(
                        self.config.picoharp,
                        sim_world=self.sim_world if self.config.picoharp.simulation else None,
                        sim_time_scale=0.01,
                    )
                else:
                    new_drv = CounterC8855Driver(
                        self.config.counter,
                        sim_world=self.sim_world if self.config.counter.simulation else None,
                        sim_time_scale=0.05,
                    )
                try:
                    new_drv.connect()  # type: ignore[attr-defined]
                    setattr(self, name, new_drv)
                    self._device_signatures[name] = sig
                    if name == "camera":
                        self._applied_camera_exposure = float(getattr(new_drv, "exposure_ms", self.config.camera.exposure_ms))
                        self._applied_camera_cal_id = id(self.config.calibration)
                    elif name == "picoharp":
                        self._applied_picoharp_params = (
                            int(self.config.picoharp.resolution_ps),
                            int(self.config.picoharp.ch1_offset_ps),
                            str(self.config.picoharp.acquisition_mode),
                        )
                        if hasattr(self, "picoquant_panel"):
                            self.picoquant_panel.set_device_badge(new_drv.get_device_info())  # type: ignore[attr-defined]
                    elif name == "counter":
                        if hasattr(self, "counter_panel"):
                            self.counter_panel.update_snapshot(new_drv.get_snapshot())  # type: ignore[attr-defined]
                except Exception as exc:
                    try:
                        new_drv.disconnect()  # type: ignore[attr-defined]
                    except Exception:
                        logger.exception("Failed cleanup after connect error for %s", name)
                    failed_map[name] = str(exc)

        # Keep needle interlock attached whenever stage is connected
        if self.stage is not None and self.stage.is_connected:
            if self.config.dispenser.enabled:
                self.stage.set_needle_interlock(
                    lambda: self.dispenser.needle_retracted
                    if (self.dispenser is not None and self.dispenser.is_connected)
                    else False
                )
            else:
                self.stage.set_needle_interlock(lambda: True)

        if failed_map:
            detail = "\n".join(f"・{labels[k]}: {v}" for k, v in failed_map.items())
            summary, _ = self._format_hw_status_summary(failed_map)
            self.control_panel.set_hardware_status_text(f"一部接続エラー:\n{summary}", connected=False)
            raise RuntimeError(f"実機接続に失敗しました:\n{detail}")

        # Apply runtime parameters ONLY when changed since last apply
        if self.camera is not None and self.camera.is_connected:
            want_exp = float(self.config.camera.exposure_ms)
            if self._applied_camera_exposure is None or abs(self._applied_camera_exposure - want_exp) > 1e-6:
                self.camera.set_exposure_ms(want_exp)
                self._applied_camera_exposure = float(getattr(self.camera, "exposure_ms", want_exp))
            if self._applied_camera_cal_id != id(self.config.calibration):
                self.camera.calibration = self.config.calibration
                self._applied_camera_cal_id = id(self.config.calibration)
        if self.picoharp is not None and self.picoharp.is_connected:
            ph_params = (
                int(self.config.picoharp.resolution_ps),
                int(self.config.picoharp.ch1_offset_ps),
                str(self.config.picoharp.acquisition_mode),
            )
            if self._applied_picoharp_params != ph_params:
                self.picoharp.configure(
                    resolution_ps=ph_params[0],
                    ch1_offset_ps=ph_params[1],
                    acquisition_mode=ph_params[2],
                )
                self._applied_picoharp_params = ph_params

        self._connected_signature = self._current_hw_signature()
        summary, ok = self._format_hw_status_summary()
        self.control_panel.set_hardware_status_text(summary, connected=ok)
        self.control_panel.refresh_tile_preview(self.config.calibration)

        if self.stage is not None and self.stage.is_connected:
            sx_cur, sy_cur = self._cached_stage_xy()
            self.control_panel.stage_jog_panel.update_position(sx_cur, sy_cur, self.config.stage.um_per_pulse)

        self._sync_dispenser_panel_from_cache()

        if self.camera is not None and self.camera.is_connected:
            self.camera_preview.set_exposure_value(self.config.camera.exposure_ms)
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)

        if new_session:
            if self.session_store is not None:
                self._retire_session_store(self.session_store)
            self.session_store = SessionStore(Path(self.config.output_root))

        self.engine = WorkflowEngine(
            self.config,
            self.stage,
            self.dispenser,
            self.camera,
            self.picoharp,
            session_store=self.session_store,
            counter=self.counter,
        )
        self.engine.calibration_verified = self._calibration_verified
        return self.engine

    def _diagnose_hardware(self) -> None:
        if self._is_motion_busy():
            return
        if not self._wait_live_worker(3000):
            QMessageBox.warning(self, "カメラ待機中", "ライブ撮影スレッドが停止するまで診断を開始できません。")
            return
        self.control_panel.apply_to_config(self.config)
        try:
            self._disconnect_hardware()
        except Exception as exc:
            QMessageBox.warning(self, "切断エラー", str(exc))
            return

        tests: list[tuple[str, Optional[object]]] = [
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
            (
                "C8855-01",
                None
                if not self.config.counter.enabled
                else CounterC8855Driver(
                    self.config.counter,
                    sim_world=self.sim_world if self.config.counter.simulation else None,
                ),
            ),
        ]
        self.control_panel.set_busy(True)
        self.camera_preview.set_controls_busy(True)
        self.status_label.setText("各機器の疎通診断を実行中...")
        self._diag_worker = DiagnoseWorker(tests)
        self._diag_worker.finished_signal.connect(self._on_diagnose_finished)
        self._diag_worker.start()

    def _on_diagnose_finished(self, report: str, all_ok: bool) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        all_sim = ControlPanel.all_devices_sim(self.config)
        self.stepper_bar.set_mode_text(all_sim, self.config.picoharp.acquisition_mode)
        self.control_panel.set_hardware_status_text(report, connected=all_ok)
        self.status_label.setText("各機器の疎通診断が完了しました（接続は解除状態です）。")

    def _reconnect_hardware_manual(self) -> None:
        if self._is_motion_busy():
            return
        if not self._wait_live_worker(3000):
            QMessageBox.warning(self, "カメラ待機中", "ライブ撮影スレッドが停止するまで再接続できません。")
            return
        try:
            self._ensure_hardware(require=None, new_session=False, force_reconnect=True)
            if self.stage is not None and self.stage.is_connected:
                sx_cur, sy_cur = self._cached_stage_xy()
                self.control_panel.stage_jog_panel.sync_target_inputs(sx_cur, sy_cur)
            if self._estop_latched:
                self.status_label.setText("再接続完了（E-STOP 作動中のため、安全確認後に「停止解除」を押してください）。")
            else:
                self.status_label.setText("機器への再接続と設定反映が完了しました。")
        except Exception as exc:
            QMessageBox.critical(self, "接続エラー", str(exc))

    def _save_config_dialog(self) -> None:
        self.control_panel.apply_to_config(self.config)
        default_save = str(self._config_path) if self._config_path is not None else str(Path("config.local.json").resolve())
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "設定ファイルを保存",
            default_save,
            "JSON Files (*.json)",
        )
        if path_str:
            target = Path(path_str).resolve()
            try:
                self.config.save(target)
                self._config_path = target
                self.status_label.setText(f"設定を保存しました: {target}")
            except Exception as exc:
                logger.exception("Failed saving config to %s", target)
                QMessageBox.critical(self, "設定保存エラー", f"設定ファイルを保存できませんでした:\n{exc}")

    def _start_workflow(self, action: str) -> None:
        if self._is_motion_busy():
            return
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
        if not self._wait_live_worker(3000):
            QMessageBox.warning(self, "カメラ待機中", "ライブ撮影スレッドが停止するまで開始できません。")
            return

        self.control_panel.apply_to_config(self.config)
        if (
            action in ("full", "scatter")
            and str(self.config.workflow.scan_mode).lower() == "auto_full_x"
            and not self.config.stage.simulation
        ):
            layout = ScatterStitcher.estimate_stage_limit_x_layout(
                self.config.stage.x_min_um,
                self.config.stage.x_max_um,
                self.config.calibration,
                overlap_ratio=self.config.camera.overlap_ratio,
            )
            step_a_note = (
                "・最初に輝点移動から 1視野幅 A を自動計測してから枚数を確定します。\n"
                if (self.config.workflow.auto_calibrate_before_scan and not self._calibration_verified)
                else ""
            )
            ans = QMessageBox.question(
                self,
                "自動フルスキャン (B/A) 開始確認",
                f"ステージ X 上下限の範囲で横 1 列の広域パノラマ撮影を開始します。\n"
                f"{step_a_note}"
                f"・現在の1視野幅 A: {layout['fov_x_um']:.1f} µm\n"
                f"・ステージX範囲 B: {self.config.stage.x_min_um:.0f} 〜 {self.config.stage.x_max_um:.0f} µm "
                f"(幅 {layout['span_x_um']:.0f} µm)\n"
                f"・推定撮影枚数: {layout['nx']} 枚 (Y は現在値固定)\n\n"
                "対物レンズ・ファイバーホルダー等への干渉がないことを確認して続行してください。",
                QMessageBox.Ok | QMessageBox.Cancel,
            )
            if ans != QMessageBox.Ok:
                return

        try:
            self._stop_picoquant_live()
            if action in ("full", "search") and self.config.counter.enabled and self.config.counter.use_for_alignment:
                self._stop_counter_stream()
            req_map: dict[str, Optional[set[str]]] = {
                "full": None,
                "dispense": {"stage", "dispenser"},
                "scatter": {"stage", "camera", "dispenser"},
                "search": (
                    {"stage", "picoharp", "dispenser", "counter"}
                    if (self.config.counter.enabled and self.config.counter.use_for_alignment)
                    else {"stage", "picoharp", "dispenser"}
                ),
            }
            req = req_map.get(action)
            new_session = action in ("full", "scatter") or (
                action == "search" and (self.session_store is None or self._spots_from_single_frame)
            )
            engine = self._ensure_hardware(require=req, new_session=new_session)
            engine.reset_stop()
        except Exception as exc:
            QMessageBox.critical(self, "機器接続エラー", str(exc))
            return

        self._last_flush_warning = None
        self._last_ch0_cps = 0.0
        self._last_ch1_cps = 0.0
        self.control_panel.set_busy(True)
        self.camera_preview.set_controls_busy(True)
        self.picoquant_panel.set_workflow_busy(True)
        self.worker = WorkflowWorker(engine, action, spots=self._current_spots, stitched_map=self._current_map)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.frame_captured_signal.connect(self._on_frame_captured)
        self.worker.map_updated_signal.connect(self._on_map_updated)
        self.worker.g2_updated_signal.connect(self._on_g2_updated)
        self.worker.pause_requested_signal.connect(self._on_pause_requested)
        self.worker.flush_warning_signal.connect(self._on_flush_warning)
        self.worker.finished_signal.connect(self._on_workflow_finished)
        self.worker.error_signal.connect(self._on_workflow_error)
        self.worker.start()

    def _on_flush_warning(self, msg: str) -> None:
        self._last_flush_warning = msg

    def trigger_estop(self) -> None:
        self._estop_latched = True
        self._stop_live_preview()
        self._stop_picoquant_live()
        self._stop_counter_stream()
        self.control_panel.set_estop_latched(True)
        self.stepper_bar.set_phase(WorkflowPhase.STOPPED)
        if self.engine is not None:
            self.engine.request_stop(emergency=True)
        # Ensure live stage/dispenser/counter references are stopped even if engine pointed elsewhere
        for hw in (self.stage, self.dispenser, self.counter):
            if hw is not None and (
                self.engine is None
                or (hw is not self.engine.stage and hw is not self.engine.dispenser and hw is not getattr(self.engine, "counter", None))
            ):
                try:
                    hw.stop(emergency=True)
                except Exception:
                    logger.exception("Failed emergency stop on %r", hw)
        if self.worker is not None and self.worker.isRunning():
            self.worker.respond_to_pause(False)
        if self._cal_worker is not None and self._cal_worker.isRunning():
            self._cal_worker.stop_event.set()
        if self._move_worker is not None and self._move_worker.isRunning():
            self._move_worker.stop_event.set()
        if self._disp_worker is not None and self._disp_worker.isRunning():
            self._disp_worker.stop_event.set()
        if self._diag_worker is not None and self._diag_worker.isRunning():
            self._diag_worker.stop_event.set()
        if self._counter_single_worker is not None and self._counter_single_worker.isRunning():
            self._counter_single_worker.stop_event.set()
        self.status_label.setText("E-STOP TRIGGERED — 緊急停止しました（安全確認後に「停止解除」を押してください）")
        self._push_mobile_state()

    def reset_estop(self, silent: bool = False) -> None:
        if self._is_motion_busy():
            if not silent:
                QMessageBox.warning(
                    self,
                    "停止処理中",
                    "バックグラウンドの動作が完全に停止するまで E-STOP を解除できません。数秒待ってから再試行してください。",
                )
            return
        self._estop_latched = False
        self.control_panel.set_estop_latched(False)
        if self.engine is not None:
            self.engine.reset_stop()
        for hw in (self.stage, self.dispenser):
            if hw is not None and hasattr(hw, "reset_stop"):
                try:
                    hw.reset_stop()
                except Exception:
                    logger.exception("Failed resetting stop on %r", hw)
        self.stepper_bar.set_phase(WorkflowPhase.IDLE)
        if not silent:
            self.status_label.setText("E-STOP 解除完了 — 再実行・ステージ移動が可能です。")
        self._push_mobile_state()

    def _on_progress(self, prog: WorkflowProgress) -> None:
        self._last_ch0_cps = prog.ch0_cps
        self._last_ch1_cps = prog.ch1_cps
        self.map_canvas.update_stage_position(prog.stage_x_um, prog.stage_y_um)
        self.control_panel.stage_jog_panel.update_position(
            prog.stage_x_um, prog.stage_y_um, self.config.stage.um_per_pulse
        )
        self.stepper_bar.set_phase(prog.phase, prog.current_index, prog.total_items)
        self.stepper_bar.update_telemetry(
            prog.stage_x_um, prog.stage_y_um, prog.ch0_cps, prog.ch1_cps, prog.single_photon_count
        )
        self.status_label.setText(f"[{prog.phase.value}] {prog.message}")
        self._record_trail_point(prog.stage_x_um, prog.stage_y_um)
        self._push_mobile_state()

    def _on_frame_captured(self, image: object, label: str) -> None:
        try:
            bit_depth = getattr(self.camera, "bit_depth", None) if self.camera is not None else None
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
            self.camera_preview.update_frame(image, label, bit_depth=bit_depth)  # type: ignore[arg-type]
        except Exception as exc:
            logger.exception("Failed rendering captured frame")
            self.status_label.setText(f"カメラ描画エラー: {exc}")

    def _on_map_updated(self, stitched_map: Optional[StitchedMap], spots: list[ScatterSpot]) -> None:
        is_new_map = (stitched_map is not None) and (stitched_map is not self._current_map)
        if is_new_map:
            self._current_map = stitched_map
            self._spots_from_single_frame = False
            self.view_tabs.setCurrentIndex(0)
        self._current_spots = list(spots)
        self.map_canvas.set_map(self._current_map, self._current_spots)
        self.control_panel.update_spots(self._current_spots, reset_selection=is_new_map)
        sp_cnt = sum(1 for s in self._current_spots if s.status == SpotStatus.SINGLE_PHOTON)
        # Never send synchronous q: from GUI slot; read cached stage position only
        sx, sy = self._cached_stage_xy()
        self.stepper_bar.update_telemetry(sx, sy, self._last_ch0_cps, self._last_ch1_cps, sp_cnt)
        if is_new_map and self._mobile_hub is not None and self._mobile_hub.is_running:
            if self._mobile_hub.update_map_image(self._current_map):
                self._map_version += 1
        self._push_mobile_state()

    def _on_g2_updated(self, _spot: ScatterSpot, g2: G2Result) -> None:
        self.g2_canvas.update_g2(g2)

    def _on_pause_requested(self, phase: WorkflowPhase, message: str) -> None:
        if self._closing or self._estop_latched:
            if self.worker is not None:
                self.worker.respond_to_pause(False)
            return
        ans = QMessageBox.question(
            self,
            f"光学系切替の確認 ({phase.value})",
            message,
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if self.worker is not None:
            self.worker.respond_to_pause(ans == QMessageBox.Ok and not self._estop_latched and not self._closing)

    def _on_workflow_finished(self, stitched_map: Optional[StitchedMap], spots: list[ScatterSpot]) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self.picoquant_panel.set_workflow_busy(False)
        if self.engine is not None and self.engine.calibration_verified:
            newly_verified = not self._calibration_verified
            self._calibration_verified = True
            if newly_verified:
                self.config.workflow.auto_calibrate_before_scan = False
                self.control_panel.auto_cal_before_scan_chk.blockSignals(True)
                self.control_panel.auto_cal_before_scan_chk.setChecked(False)
                self.control_panel.auto_cal_before_scan_chk.blockSignals(False)
                self._save_active_config_quietly("workflow_auto_cal")
        self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
        self.control_panel.refresh_tile_preview(self.config.calibration)
        self._sync_dispenser_panel_from_cache()
        self._on_map_updated(stitched_map, spots)
        self.stepper_bar.set_phase(WorkflowPhase.COMPLETED)
        if self._last_flush_warning:
            self.status_label.setText(f"完了（一部データ保存警告: {self._last_flush_warning}）")
            QMessageBox.warning(self, "保存警告", f"セッションデータの保存中にエラーが発生しました:\n{self._last_flush_warning}")
        elif self.session_store is not None:
            self.status_label.setText(
                f"完了 ({len(spots)} 輝点記録済) — 出力保存先: {self.session_store.session_dir}"
            )

    def _on_workflow_error(self, msg: str) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self.picoquant_panel.set_workflow_busy(False)
        if self._estop_latched:
            self.stepper_bar.set_phase(WorkflowPhase.STOPPED)
            self.status_label.setText(f"E-STOP 停止完了 ({msg}) — 安全確認後に「停止解除」を押してください")
        else:
            self.stepper_bar.set_phase(WorkflowPhase.ERROR)
            self.status_label.setText(f"停止 / エラー: {msg}")

    def _on_spot_selected(self, spot_id: int) -> None:
        self.map_canvas.set_selected_spot(spot_id)
        self.control_panel.select_spot_id(spot_id)
        for sp in self._current_spots:
            if sp.spot_id == spot_id:
                self.control_panel.stage_jog_panel.sync_target_inputs(sp.best_x_um, sp.best_y_um)
                if sp.g2_result is not None:
                    self.g2_canvas.update_g2(sp.g2_result)
                else:
                    self.g2_canvas.clear()
                return
        self.g2_canvas.clear()

    def _is_motion_busy(self) -> bool:
        return any(
            w is not None and w.isRunning()
            for w in (self.worker, self._cal_worker, self._move_worker, self._disp_worker, self._diag_worker)
        )

    def _sync_dispenser_panel_from_cache(self) -> None:
        if not hasattr(self.control_panel, "dispenser_panel"):
            return
        self.control_panel.dispenser_panel.set_dispenser_enabled(bool(self.config.dispenser.enabled))
        if self.dispenser is not None and self.dispenser.is_connected and self.config.dispenser.enabled:
            sensors = dict(getattr(self.dispenser, "_last_sensors", {}))
            z_um = float(getattr(self.dispenser, "_z_um", 0.0))
            status = {
                "z_um": z_um,
                "z_pulses": int(getattr(self.dispenser, "_z_pulses", 0)),
                "moving": bool(sensors.get("moving", False)),
                "norg": bool(sensors.get("norg", False)),
                "org": bool(sensors.get("org", False)),
                "cw_limit": bool(sensors.get("cw_limit", False)),
                "ccw_limit": bool(sensors.get("ccw_limit", False)),
                "sw_limit": bool(sensors.get("sw_limit", False)),
                "err_code": str(sensors.get("err_code", "0")),
                "raw_reply": str(getattr(self.dispenser, "_last_status_reply", "") or ""),
                "needle_retracted": bool(self.dispenser.needle_retracted),
                "um_per_pulse": float(getattr(self.dispenser, "_UM_PER_PULSE", 0.25)),
            }
            self.control_panel.dispenser_panel.update_status(status)
            self.control_panel.dispenser_panel.sync_target_z(z_um)
        else:
            self.control_panel.dispenser_panel.set_disconnected()

    def _start_manual_stage_move(self, mode: str, x_um: float = 0.0, y_um: float = 0.0) -> None:
        if self._is_motion_busy():
            return
        if mode != "query" and self._estop_latched:
            QMessageBox.warning(self, "E-STOP 作動中", "「停止解除」を押してからステージを操作してください。")
            return
        try:
            self._ensure_hardware(require={"stage", "dispenser"}, new_session=False)
            assert self.stage is not None
            disp = self.dispenser if (self.config.dispenser.enabled and self.dispenser is not None) else None
            if (
                mode != "query"
                and disp is not None
                and disp.is_connected
                and not disp.needle_retracted
                and not getattr(disp.config, "simulation", True)
            ):
                ans = QMessageBox.question(
                    self,
                    "ニードル退避 (ORG) の確認",
                    "SC-210 ニードルが退避済みとして確認されていません。\n"
                    "XY ステージを動かす前に SC-210 の原点復帰 (ORG) を実行して退避しますか？",
                    QMessageBox.Ok | QMessageBox.Cancel,
                )
                if ans != QMessageBox.Ok:
                    return
            if mode != "query":
                self.stage.reset_stop()
                if disp is not None and hasattr(disp, "reset_stop"):
                    disp.reset_stop()
        except Exception as exc:
            QMessageBox.critical(self, "機器接続エラー", str(exc))
            return

        self.control_panel.set_busy(True)
        self.camera_preview.set_controls_busy(True)
        if mode == "rel":
            self.status_label.setText(f"ステージ移動中 (相対 {x_um:+.1f}, {y_um:+.1f} µm)...")
        elif mode == "abs":
            self.status_label.setText(f"ステージ移動中 (目標 {x_um:.2f}, {y_um:.2f} µm)...")
        elif mode == "home":
            self.status_label.setText("FC-401 機械原点復帰を実行中...")
        else:
            self.status_label.setText("FC-401 現在座標を読込中...")

        self._move_worker = StageMoveWorker(self.stage, mode, x_um=x_um, y_um=y_um, dispenser=disp)
        self._move_worker.finished_signal.connect(self._on_manual_stage_move_finished)
        self._move_worker.error_signal.connect(self._on_manual_stage_move_error)
        self._move_worker.start()

    def _on_manual_stage_move_finished(self, x_um: float, y_um: float, desc: str) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self.map_canvas.update_stage_position(x_um, y_um)
        self.control_panel.stage_jog_panel.update_position(x_um, y_um, self.config.stage.um_per_pulse)
        self.control_panel.stage_jog_panel.sync_target_inputs(x_um, y_um)
        self._sync_dispenser_panel_from_cache()
        sp_cnt = sum(1 for s in self._current_spots if s.status == SpotStatus.SINGLE_PHOTON)
        self.stepper_bar.update_telemetry(x_um, y_um, self._last_ch0_cps, self._last_ch1_cps, sp_cnt)
        self.status_label.setText(f"{desc} — 現在位置: ({x_um:.2f}, {y_um:.2f}) µm")
        self._record_trail_point(x_um, y_um)
        self._push_mobile_state()

    def _on_manual_stage_move_error(self, msg: str) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        if self._estop_latched:
            self.stepper_bar.set_phase(WorkflowPhase.STOPPED)
            self.status_label.setText(f"E-STOP 停止完了 ({msg}) — 安全確認後に「停止解除」を押してください")
        else:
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

    def _start_dispenser_op(
        self,
        mode: str,
        value_um: float = 0.0,
        dwell_ms: int = 100,
        drops: int = 1,
    ) -> None:
        if self._is_motion_busy():
            return
        if mode != "query" and self._estop_latched:
            QMessageBox.warning(self, "E-STOP 作動中", "「停止解除」を押してから SC-210 を操作してください。")
            return
        try:
            if not self.config.dispenser.enabled:
                QMessageBox.information(
                    self,
                    "SC-210 無効",
                    "「機器接続」タブで「SC-210 ディスペンサーを有効化」を ON にしてから操作してください。",
                )
                return
            self._ensure_hardware(require={"dispenser"}, new_session=False)
            if self.dispenser is None:
                return
            if mode != "query" and hasattr(self.dispenser, "reset_stop"):
                self.dispenser.reset_stop()
        except Exception as exc:
            QMessageBox.critical(self, "機器接続エラー", str(exc))
            return

        self.control_panel.set_busy(True)
        self.camera_preview.set_controls_busy(True)
        if mode == "jog":
            self.status_label.setText(f"SC-210 Z 移動中 ({value_um:+.1f} µm)...")
        elif mode == "abs":
            self.status_label.setText(f"SC-210 Z 移動中 (目標 {value_um:+.2f} µm)...")
        elif mode == "retract":
            self.status_label.setText("SC-210 機械原点復帰 (ORG) を実行中...")
        elif mode == "set_zero":
            self.status_label.setText("SC-210 現在位置を Z=0 に設定中...")
        elif mode == "dispense":
            self.status_label.setText(f"SC-210 1 回塗布テストを実行中 ({value_um:.1f} µm)...")
        else:
            self.status_label.setText("SC-210 現在状態を読込中...")

        self._disp_worker = DispenserWorker(
            self.dispenser,
            mode,
            value_um=value_um,
            dwell_ms=dwell_ms,
            drops=drops,
        )
        self._disp_worker.finished_signal.connect(self._on_dispenser_op_finished)
        self._disp_worker.error_signal.connect(self._on_dispenser_op_error)
        self._disp_worker.start()

    def _on_dispenser_op_finished(self, status: dict, desc: str) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self.control_panel.dispenser_panel.update_status(status)
        self.control_panel.dispenser_panel.sync_target_z(float(status.get("z_um", 0.0)))
        self.status_label.setText(desc)

    def _on_dispenser_op_error(self, msg: str) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self._sync_dispenser_panel_from_cache()
        if self._estop_latched:
            self.stepper_bar.set_phase(WorkflowPhase.STOPPED)
            self.status_label.setText(f"E-STOP 停止完了 ({msg}) — 安全確認後に「停止解除」を押してください")
        else:
            self.status_label.setText(f"SC-210 操作エラー: {msg}")
            QMessageBox.warning(self, "SC-210 操作エラー", msg)

    def _on_disp_refresh(self) -> None:
        self._start_dispenser_op("query")

    def _on_disp_z_jog(self, dz_um: float) -> None:
        self._start_dispenser_op("jog", value_um=dz_um)

    def _on_disp_z_abs(self, z_um: float) -> None:
        self._start_dispenser_op("abs", value_um=z_um)

    def _on_disp_retract_org(self) -> None:
        ans = QMessageBox.question(
            self,
            "SC-210 原点復帰の確認",
            "SC-210 の機械原点復帰 (ORG1/1/0/9/8/0) を実行します。\n周辺への干渉がないことを確認してください。",
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if ans == QMessageBox.Ok:
            self._start_dispenser_op("retract")

    def _on_disp_set_zero(self) -> None:
        ans = QMessageBox.question(
            self,
            "Z=0（退避基準）設定の確認",
            "ステージを動かさず現在の Z 座標カウンタを 0.00 µm に設定します (WRP1/0)。\n"
            "ニードルが十分に上へ退避しており、XY ステージを動かしても安全な位置であることを確認してください。",
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if ans == QMessageBox.Ok:
            self._start_dispenser_op("set_zero")

    def _on_disp_test(self, drop_um: float, dwell_ms: int, drops: int) -> None:
        ans = QMessageBox.question(
            self,
            "1 回塗布テスト (OSC) の確認",
            f"SC-210 でニードル往復塗布を実行します。\n"
            f"・下降距離: {drop_um:.1f} µm\n"
            f"・滞在時間: {dwell_ms} ms\n"
            f"・回数: {drops} 回\n\n続行しますか？",
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if ans == QMessageBox.Ok:
            self._start_dispenser_op("dispense", value_um=drop_um, dwell_ms=dwell_ms, drops=drops)

    def _move_to_spot(self, spot_id: int) -> None:
        if not self._current_spots:
            self.status_label.setText("検出輝点がありません。先に「✨ 輝点座標取得」または「② パノラマ輝点認識」を実行してください。")
            return
        if spot_id < 0:
            sp = self._current_spots[0]
            self._on_spot_selected(sp.spot_id)
            self._start_manual_stage_move("abs", sp.best_x_um, sp.best_y_um)
            return
        for sp in self._current_spots:
            if sp.spot_id == spot_id:
                self._start_manual_stage_move("abs", sp.best_x_um, sp.best_y_um)
                return
        self.status_label.setText("指定した輝点 ID が見つかりません。テーブルから輝点を選択してください。")

    def _run_auto_calibration(self) -> None:
        if self._is_motion_busy():
            return
        if self._estop_latched:
            QMessageBox.warning(self, "E-STOP 作動中", "「停止解除」を押してから自動視野校正を実行してください。")
            return
        if not self._wait_live_worker(3000):
            QMessageBox.warning(self, "カメラ待機中", "ライブ撮影スレッドが停止するまで自動視野校正を開始できません。")
            return
        try:
            self._ensure_hardware(require={"stage", "camera", "dispenser"}, new_session=False)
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
        self.config.camera.width_px = int(res.calibration.image_width_px)
        self.config.camera.height_px = int(res.calibration.image_height_px)
        self._calibration_verified = True
        if self.camera is not None:
            self.camera.calibration = res.calibration
            self._applied_camera_cal_id = id(res.calibration)
        self.camera_preview.set_laser_center(res.calibration.laser_center_px)
        self.control_panel.refresh_tile_preview(res.calibration)
        # Auto-persist ONLY verified calibration & sensor size (do not pull unapplied UI edits into config file)
        saved_note = ""
        if self._config_path is not None and self._config_path.exists():
            self.config.workflow.auto_calibrate_before_scan = False
            self.control_panel.auto_cal_before_scan_chk.blockSignals(True)
            self.control_panel.auto_cal_before_scan_chk.setChecked(False)
            self.control_panel.auto_cal_before_scan_chk.blockSignals(False)
            saved_res = self._save_active_config_quietly("auto_cal")
            if saved_res:
                saved_note = f"\n・{self._config_path.name} へ自動保存しました（次回から再校正不要）"
        m = res.calibration.pixel_to_stage_matrix
        summary = (
            f"自動視野校正 完了\n"
            f"・実視野サイズ: {res.fov_x_um:.1f} × {res.fov_y_um:.1f} µm ({res.calibration.image_width_px}×{res.calibration.image_height_px} px)\n"
            f"・スケール: {res.calibration.um_per_px():.4f} µm/px\n"
            f"・変換行列 M = [[{m[0][0]:.4f}, {m[0][1]:.4f}], [{m[1][0]:.4f}, {m[1][1]:.4f}]]\n"
            f"・検出シフト (+{res.step_um:.1f} µm移動): X=({res.shift_x_px[0]:.1f}, {res.shift_x_px[1]:.1f}) px, "
            f"Y=({res.shift_y_px[0]:.1f}, {res.shift_y_px[1]:.1f}) px{saved_note}"
        )
        self.status_label.setText(
            f"自動視野校正完了: 1視野 {res.fov_x_um:.1f}×{res.fov_y_um:.1f} µm ({res.calibration.um_per_px():.4f} µm/px)"
        )
        QMessageBox.information(self, "自動視野校正 完了", summary)

    def _on_auto_cal_error(self, msg: str) -> None:
        self.control_panel.set_busy(False)
        self.camera_preview.set_controls_busy(False)
        self.view_tabs.setCurrentIndex(1)
        if self._estop_latched:
            self.stepper_bar.set_phase(WorkflowPhase.STOPPED)
            self.status_label.setText(f"E-STOP 停止完了 ({msg}) — 安全確認後に「停止解除」を押してください")
        else:
            self.status_label.setText(f"自動視野校正エラー: {msg}")
            QMessageBox.warning(self, "自動視野校正エラー", msg)

    def _register_current_corner(self, which: str) -> None:
        if self._is_motion_busy():
            return
        try:
            self._ensure_hardware(require={"stage"}, new_session=False)
            assert self.stage is not None
            x_um, y_um = self.stage.get_position_um()
            self.control_panel.stage_jog_panel.update_position(x_um, y_um, self.config.stage.um_per_pulse)
            self.control_panel.register_scan_corner(which, x_um, y_um)
            label = "角A (始点)" if which == "a" else "角B (終点)"
            self.status_label.setText(f"スキャン範囲 {label} を現在位置 ({x_um:.2f}, {y_um:.2f}) µm に登録しました（座標範囲モードに切替済）。")
        except Exception as exc:
            QMessageBox.warning(self, "座標取得エラー", str(exc))

    def _open_calibration(self) -> None:
        if self._is_motion_busy():
            return
        dlg = CalibrationDialog(self.config.calibration, parent=self)
        if dlg.exec():
            self.config.calibration = dlg.calibration_model
            self._calibration_verified = True
            if self.camera is not None:
                self.camera.calibration = self.config.calibration
                self._applied_camera_cal_id = id(self.config.calibration)
            self.camera_preview.set_laser_center(self.config.calibration.laser_center_px)
            self.control_panel.refresh_tile_preview(self.config.calibration)
            saved = self._save_active_config_quietly("manual_calibration")
            self.status_label.setText(
                f"キャリブレーション更新: レーザー中心={self.config.calibration.laser_center_px}, "
                f"スケール={self.config.calibration.um_per_px():.4f} µm/px{saved}"
            )

    @staticmethod
    def _disconnect_worker_signals(worker: Optional[QThread]) -> None:
        if worker is None:
            return
        for attr in (
            "progress_signal",
            "frame_captured_signal",
            "map_updated_signal",
            "g2_updated_signal",
            "pause_requested_signal",
            "flush_warning_signal",
            "finished_signal",
            "error_signal",
            "frame_ready",
        ):
            sig = getattr(worker, attr, None)
            if sig is not None and hasattr(sig, "disconnect"):
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass

    # ------------------------------------------------------------------
    # Integrated PicoQuant (g^(2) + Lifetime) & Hamamatsu C8855-01 handlers
    # ------------------------------------------------------------------
    def _stop_picoquant_live(self) -> None:
        if hasattr(self, "_pq_live_timer") and self._pq_live_timer.isActive():
            self._pq_live_timer.stop()
        if self.picoharp is not None and self.picoharp.is_live_running:
            try:
                self.picoharp.stop_live_session()
            except Exception:
                logger.exception("Failed stopping PicoHarp live session")

    def _on_pq_live_start(self, settings: object) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "実行中", "ワークフロー実行中は PicoQuant ライブ測定を開始できません。")
            return
        if self._estop_latched:
            QMessageBox.warning(self, "E-STOP 作動中", "「停止解除」を押してから測定を開始してください。")
            return
        try:
            self._ensure_hardware(require={"picoharp"}, new_session=False)
            assert self.picoharp is not None
            assert isinstance(settings, LivePicoHarpSettings)
            self.picoquant_panel.set_device_badge(self.picoharp.get_device_info())
            self.picoharp.start_live_session(settings)
            self._pq_live_timer.start()
            self._on_pq_live_poll()
            self.status_label.setText(f"PicoQuant ライブ測定開始 ({settings.live_mode})")
        except Exception as exc:
            logger.exception("Failed starting PicoQuant live session")
            QMessageBox.warning(self, "PicoQuant 測定開始エラー", str(exc))

    def _on_pq_live_stop(self) -> None:
        self._stop_picoquant_live()
        if self.picoharp is not None and self.picoharp.is_connected:
            try:
                snap = self.picoharp.poll_live_session(use_baseline=self.picoquant_panel.use_baseline_norm())
                self.picoquant_panel.update_live_snapshot(snap)
            except Exception:
                pass
        self.status_label.setText("PicoQuant ライブ測定を停止しました。")

    def _on_pq_live_clear(self) -> None:
        if self.picoharp is not None and self.picoharp.is_connected:
            self.picoharp.clear_live_session()

    def _on_pq_live_apply_settings(self, settings: object) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            self._ensure_hardware(require={"picoharp"}, new_session=False)
            assert self.picoharp is not None
            assert isinstance(settings, LivePicoHarpSettings)
            self.picoharp.apply_live_settings(settings)
            self.config.picoharp.ch0_cfd_level_mv = settings.cfd0_level_mv
            self.config.picoharp.ch0_cfd_zero_mv = settings.cfd0_zero_mv
            self.config.picoharp.ch1_cfd_level_mv = settings.cfd1_level_mv
            self.config.picoharp.ch1_cfd_zero_mv = settings.cfd1_zero_mv
            self.config.picoharp.hist_offset_ns = settings.hist_offset_ns
            self.config.picoharp.sync_offset_ps = settings.sync_offset_ps
            self.config.picoharp.lifetime_sync_divider = settings.sync_divider
            self.picoquant_panel.set_device_badge(self.picoharp.get_device_info())
            self.status_label.setText("PicoHarp 300 ハードウェア設定を適用しました。")
        except Exception as exc:
            QMessageBox.warning(self, "PicoQuant 設定適用エラー", str(exc))

    def _on_pq_live_poll(self) -> None:
        if self._closing or self.picoharp is None or not self.picoharp.is_connected:
            self._pq_live_timer.stop()
            return
        try:
            snap = self.picoharp.poll_live_session(use_baseline=self.picoquant_panel.use_baseline_norm())
            self.picoquant_panel.update_live_snapshot(snap)
            self._last_ch0_cps = float(snap.ch0_rate_hz)
            self._last_ch1_cps = float(snap.ch1_rate_hz)
            sx, sy = self._cached_stage_xy()
            sp_cnt = sum(1 for s in self._current_spots if s.status == SpotStatus.SINGLE_PHOTON)
            self.stepper_bar.update_telemetry(sx, sy, self._last_ch0_cps, self._last_ch1_cps, sp_cnt)
            if not snap.running:
                self._pq_live_timer.stop()
        except Exception as exc:
            logger.exception("PicoQuant live poll error")
            self._pq_live_timer.stop()
            self.status_label.setText(f"PicoQuant ポーリングエラー: {exc}")

    def _stop_counter_stream(self) -> None:
        if hasattr(self, "_counter_timer") and self._counter_timer.isActive():
            self._counter_timer.stop()
        if self.counter is not None and self.counter.is_running:
            try:
                self.counter.stop_continuous()
            except Exception:
                logger.exception("Failed stopping C8855-01 stream")

    def _on_counter_start(self, opts: dict) -> None:
        if self._estop_latched:
            QMessageBox.warning(self, "E-STOP 作動中", "「停止解除」を押してから C8855-01 を計測開始してください。")
            return
        if self._counter_single_worker is not None and self._counter_single_worker.isRunning():
            return
        try:
            self.control_panel.apply_to_config(self.config)
            if not self.config.counter.enabled:
                QMessageBox.information(
                    self,
                    "C8855-01 無効",
                    "「機器接続」タブで「C8855-01 カウンタを有効化」を ON にしてから操作してください。",
                )
                return
            self._ensure_hardware(require={"counter"}, new_session=False)
            assert self.counter is not None
            self.counter.start_continuous(
                max_points=int(opts.get("max_points", 0)),
                gate_time_code=int(opts.get("gate_time_code", 12)),
                transfer_mode=int(opts.get("transfer_mode", 1)),
                trigger_mode=int(opts.get("trigger_mode", 0)),
            )
            self._counter_timer.start()
            self._on_counter_poll()
            self.status_label.setText("Hamamatsu C8855-01 計測開始（XY手動ジョグと同時使用可能）")
        except Exception as exc:
            logger.exception("Failed starting C8855-01")
            QMessageBox.warning(self, "C8855-01 開始エラー", str(exc))

    def _on_counter_stop(self) -> None:
        self._stop_counter_stream()
        if self.counter is not None and self.counter.is_connected:
            self.counter_panel.update_snapshot(
                self.counter.get_snapshot(max_points=self.counter_panel.max_display_points())
            )
        self.status_label.setText("Hamamatsu C8855-01 計測を停止しました。")

    def _on_counter_single_shot(self, gate_time_code: int) -> None:
        if self._estop_latched:
            return
        if self._counter_single_worker is not None and self._counter_single_worker.isRunning():
            return
        try:
            self.control_panel.apply_to_config(self.config)
            if not self.config.counter.enabled:
                QMessageBox.information(
                    self,
                    "C8855-01 無効",
                    "「機器接続」タブで「C8855-01 カウンタを有効化」を ON にしてから操作してください。",
                )
                return
            self._ensure_hardware(require={"counter"}, new_session=False)
            assert self.counter is not None
            if self.counter.is_running:
                return
        except Exception as exc:
            QMessageBox.warning(self, "C8855-01 接続エラー", str(exc))
            return

        self.counter_panel.btn_single.setEnabled(False)
        self._counter_single_worker = CounterSingleShotWorker(self.counter, gate_time_code)
        self._counter_single_worker.finished_signal.connect(self._on_counter_single_finished)
        self._counter_single_worker.error_signal.connect(self._on_counter_single_error)
        self._counter_single_worker.start()

    def _on_counter_single_finished(self, snap: object) -> None:
        self.counter_panel.btn_single.setEnabled(True)
        self.counter_panel.update_snapshot(snap)  # type: ignore[arg-type]
        self.status_label.setText(f"C8855-01 1回計測完了: {getattr(snap, 'latest_net_cps', 0.0):.1f} cps")

    def _on_counter_single_error(self, msg: str) -> None:
        self.counter_panel.btn_single.setEnabled(True)
        QMessageBox.warning(self, "C8855-01 計測エラー", msg)

    def _on_counter_clear(self) -> None:
        if self.counter is not None:
            self.counter.clear_history()

    def _on_counter_pmt_toggled(self, enabled: bool) -> None:
        if self.counter is None or not self.counter.is_connected:
            try:
                self._ensure_hardware(require={"counter"}, new_session=False)
            except Exception as exc:
                QMessageBox.warning(self, "C8855-01 PMT電源エラー", str(exc))
                return
        if self.counter is not None and self.counter.is_connected:
            try:
                self.counter.set_pmt_power(enabled)
                self.status_label.setText(f"C8855-01 PMT 電源を {'ON' if enabled else 'OFF'} にしました。")
            except Exception as exc:
                QMessageBox.warning(self, "C8855-01 PMT電源エラー", str(exc))

    def _on_counter_dark_changed(self, dark_cps: float) -> None:
        self.config.counter.dark_cps = max(0.0, float(dark_cps))
        if self.counter is not None:
            self.counter.set_dark_cps(dark_cps)
            self.counter_panel.update_snapshot(
                self.counter.get_snapshot(max_points=self.counter_panel.max_display_points())
            )

    def _on_counter_peak_reset(self) -> None:
        if self.counter is not None:
            self.counter.reset_peak_hold()
            self.counter_panel.update_snapshot(
                self.counter.get_snapshot(max_points=self.counter_panel.max_display_points())
            )

    def _on_counter_poll(self) -> None:
        if self._closing or self.counter is None or not self.counter.is_connected:
            self._counter_timer.stop()
            return
        snap = self.counter.get_snapshot(max_points=self.counter_panel.max_display_points())
        self.counter_panel.update_snapshot(snap)
        if snap.total_samples > 0 and not (self.picoharp is not None and self.picoharp.is_live_running):
            sx, sy = self._cached_stage_xy()
            sp_cnt = sum(1 for s in self._current_spots if s.status == SpotStatus.SINGLE_PHOTON)
            self.stepper_bar.update_telemetry(sx, sy, snap.latest_net_cps, 0.0, sp_cnt)
            now = time.monotonic()
            if (now - self._last_mobile_cps_push) >= 0.2:
                self._last_mobile_cps_push = now
                self._push_mobile_state()
        if not snap.running:
            self._counter_timer.stop()

    # ------------------------------------------------------------------
    # Native Mobile Remote Hub (BLE GATT + WebSocket) & Registered Points
    # ------------------------------------------------------------------
    def _project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    def _start_mobile_hub(self, port: int, ble_enabled: bool) -> None:
        try:
            if self._mobile_hub is not None and self._mobile_hub.is_running:
                return
            self.config.mobile.port = int(port)
            self.config.mobile.ble_enabled = bool(ble_enabled)
            self._mobile_hub = NativeMobileHubBridge(
                project_root=self._project_root(),
                on_command=lambda src, payload: self._mobile_relay.command_received.emit(src, payload),
                on_status=lambda st: self._mobile_relay.status_received.emit(st),
            )
            st = self._mobile_hub.start(
                port=int(port),
                token=self.config.mobile.token,
                ble_enabled=bool(ble_enabled),
            )
            self.mobile_panel.update_hub_status(st)
            if self._current_map is not None and self._mobile_hub.update_map_image(self._current_map):
                self._map_version += 1
            if self.camera_preview.last_raw_frame is not None:
                self._push_mobile_camera_frame(
                    self.camera_preview.last_raw_frame,
                    self.camera_preview._last_bit_depth,
                    force=True,
                )
            self._push_mobile_state()
            self.status_label.setText(
                f"📱 スマホ操作ハブ起動完了 (Native x64 Port {st['port']} / BLE: {st['ble_state']})"
            )
        except Exception as exc:
            logger.exception("Failed starting mobile hub")
            QMessageBox.warning(self, "スマホ操作ハブ起動エラー", str(exc))

    def _stop_mobile_hub(self) -> None:
        if self._mobile_hub is not None:
            try:
                self._mobile_hub.stop()
            except Exception:
                logger.exception("Failed stopping mobile hub")
            self.mobile_panel.update_hub_status(self._mobile_hub.status_dict())
            self.status_label.setText("📱 スマホ操作ハブを停止しました。")

    def _on_mobile_status(self, st: object) -> None:
        if isinstance(st, dict) and hasattr(self, "mobile_panel"):
            self.mobile_panel.update_hub_status(st)

    def _record_trail_point(self, x_um: float, y_um: float) -> None:
        pt = (round(float(x_um), 3), round(float(y_um), 3))
        if not self._stage_trail or (
            abs(self._stage_trail[-1][0] - pt[0]) > 1e-4 or abs(self._stage_trail[-1][1] - pt[1]) > 1e-4
        ):
            self._stage_trail.append(pt)
            if len(self._stage_trail) > 500:
                self._stage_trail = self._stage_trail[-500:]

    def _push_mobile_camera_frame(self, raw_image: object, bit_depth: Optional[int], force: bool = False) -> None:
        if self._mobile_hub is None or not self._mobile_hub.is_running:
            return
        now = time.monotonic()
        if not force and (now - self._last_mobile_cam_push) < 0.5:
            return
        self._last_mobile_cam_push = now
        if self._mobile_hub.update_camera_frame(raw_image, bit_depth=bit_depth):  # type: ignore[arg-type]
            self._cam_version += 1
            self._push_mobile_state()

    def _build_mobile_state_snapshot(self) -> dict:
        sx, sy = self._cached_stage_xy()
        st_connected = bool(self.stage is not None and self.stage.is_connected)
        needle_retracted = True
        if self.config.dispenser.enabled and self.dispenser is not None and self.dispenser.is_connected:
            needle_retracted = bool(self.dispenser.needle_retracted)
        has_map = bool(self._current_map is not None and self._current_map.image.size > 0)
        map_info = {
            "has_image": has_map,
            "version": self._map_version,
            "x_min": float(self._current_map.x_min_um) if has_map else -500.0,
            "x_max": float(self._current_map.x_max_um) if has_map else 500.0,
            "y_min": float(self._current_map.y_min_um) if has_map else -500.0,
            "y_max": float(self._current_map.y_max_um) if has_map else 500.0,
        }
        spots_list = [
            {
                "spot_id": int(s.spot_id),
                "x_um": round(float(s.best_x_um), 3),
                "y_um": round(float(s.best_y_um), 3),
                "status": s.status.value,
                "g2_zero": (round(float(s.g2_result.g2_zero), 3) if s.g2_result is not None else None),
            }
            for s in self._current_spots
        ]
        counter_cps = 0.0
        counter_conn = False
        counter_run = False
        if self.counter is not None and self.counter.is_connected:
            csnap = self.counter.get_snapshot(max_points=1)
            counter_cps = float(csnap.latest_net_cps)
            counter_conn = True
            counter_run = bool(csnap.running)
        elif self._last_ch0_cps > 0.0 or self._last_ch1_cps > 0.0:
            counter_cps = float(self._last_ch0_cps + self._last_ch1_cps)

        return {
            "stage": {
                "x_um": round(float(sx), 3),
                "y_um": round(float(sy), 3),
                "connected": st_connected,
                "simulation": bool(self.config.stage.simulation),
                "limits": {
                    "x_min": float(self.config.stage.x_min_um),
                    "x_max": float(self.config.stage.x_max_um),
                    "y_min": float(self.config.stage.y_min_um),
                    "y_max": float(self.config.stage.y_max_um),
                },
            },
            "busy": bool(self._is_motion_busy()),
            "estop_latched": bool(self._estop_latched),
            "needle_retracted": needle_retracted,
            "status_text": self.status_label.text() if hasattr(self, "status_label") else "",
            "trail": [[p[0], p[1]] for p in self._stage_trail],
            "map": map_info,
            "spots": spots_list,
            "points": [p.to_dict() for p in self.point_store.list_points()],
            "camera": {
                "has_frame": bool(self.camera_preview.last_raw_frame is not None),
                "version": self._cam_version,
            },
            "counter": {
                "connected": counter_conn,
                "running": counter_run,
                "net_cps": round(counter_cps, 1),
            },
        }

    def _push_mobile_state(self) -> None:
        if self._mobile_hub is not None and self._mobile_hub.is_running:
            try:
                self._mobile_hub.push_state(self._build_mobile_state_snapshot())
            except Exception:
                logger.exception("Failed pushing mobile state")

    def _sync_registered_points_ui(self) -> None:
        pts = self.point_store.list_points()
        if hasattr(self, "mobile_panel"):
            self.mobile_panel.update_points(pts)
        if hasattr(self, "map_canvas"):
            self.map_canvas.set_registered_points(pts)
        self._push_mobile_state()

    def _register_point(
        self,
        x_um: Optional[float],
        y_um: Optional[float],
        label: str = "",
        note: str = "",
        source: str = "mobile",
    ) -> RegisteredPoint:
        if x_um is None or y_um is None:
            sx, sy = self._cached_stage_xy()
            rx, ry = sx, sy
        else:
            rx, ry = float(x_um), float(y_um)
        pt = self.point_store.add(rx, ry, label=label, note=note, source=source)
        self._sync_registered_points_ui()
        src_lbl = "スマホ" if source == "mobile" else "PC"
        self.status_label.setText(
            f"📍 地点登録 ({src_lbl}): {pt.label} ({pt.x_um:.2f}, {pt.y_um:.2f}) µm"
        )
        return pt

    def _move_to_registered_point(self, point_id: int, from_mobile: bool = False) -> None:
        pt = self.point_store.get(point_id)
        if pt is None:
            return
        self.control_panel.stage_jog_panel.sync_target_inputs(pt.x_um, pt.y_um)
        if from_mobile:
            self._start_mobile_stage_move("abs", pt.x_um, pt.y_um)
        else:
            self._start_manual_stage_move("abs", pt.x_um, pt.y_um)

    def _delete_registered_point(self, point_id: int) -> None:
        if self.point_store.delete(point_id):
            self._sync_registered_points_ui()
            self.status_label.setText(f"登録地点 #{point_id} を削除しました。")

    def _promote_registered_point_to_spot(self, point_id: int) -> None:
        pt = self.point_store.get(point_id)
        if pt is None:
            return
        next_sid = max((s.spot_id for s in self._current_spots), default=0) + 1
        px_x, px_y = (0.0, 0.0)
        if self._current_map is not None:
            try:
                px_x, px_y = self._current_map.stage_to_map_px(pt.x_um, pt.y_um)
            except Exception:
                px_x, px_y = (0.0, 0.0)
        sp = ScatterSpot(
            spot_id=next_sid,
            stage_x_um=pt.x_um,
            stage_y_um=pt.y_um,
            map_px_x=px_x,
            map_px_y=px_y,
            scatter_intensity=100.0,
            fwhm_um=0.8,
            notes=f"登録地点 {pt.label}: {pt.note}".strip(": "),
        )
        self._current_spots.append(sp)
        self.map_canvas.set_spots(self._current_spots)
        self.control_panel.update_spots(self._current_spots, reset_selection=False)
        self._push_mobile_state()
        self.status_label.setText(f"⭐ 登録地点「{pt.label}」を輝点測定候補 #{sp.spot_id} に追加しました。")

    def _export_registered_points_csv(self) -> None:
        pts = self.point_store.list_points()
        if not pts:
            QMessageBox.information(self, "登録地点なし", "保存できる登録地点がありません。")
            return
        path_str, _ = QFileDialog.getSaveFileName(self, "登録地点 CSV を保存", "registered_points.csv", "CSV (*.csv)")
        if path_str:
            self.point_store.export_csv(Path(path_str))
            self.status_label.setText(f"登録地点 ({len(pts)} 件) を保存しました: {path_str}")

    def _start_mobile_stage_move(self, mode: str, x_um: float = 0.0, y_um: float = 0.0) -> None:
        """Non-blocking stage move invoked from smartphone (no blocking PC modals)."""
        if self._is_motion_busy():
            return
        if mode != "query" and self._estop_latched:
            self.status_label.setText("スマホ操作拒否: E-STOP ラッチ中のため移動できません。")
            self._push_mobile_state()
            return
        try:
            self._ensure_hardware(require={"stage", "dispenser"}, new_session=False)
            assert self.stage is not None
            disp = self.dispenser if (self.config.dispenser.enabled and self.dispenser is not None) else None
            if (
                mode != "query"
                and disp is not None
                and disp.is_connected
                and not disp.needle_retracted
                and not getattr(disp.config, "simulation", True)
            ):
                self.status_label.setText(
                    "スマホ移動ブロック: SC-210 ニードルが退避されていません。PC 側で ORG 退避してください。"
                )
                self._push_mobile_state()
                return
            if mode != "query":
                self.stage.reset_stop()
                if disp is not None and hasattr(disp, "reset_stop"):
                    disp.reset_stop()
        except Exception as exc:
            logger.warning("Mobile stage connect failed: %s", exc)
            self.status_label.setText(f"スマホ操作エラー: {exc}")
            self._push_mobile_state()
            return

        self.control_panel.set_busy(True)
        self.camera_preview.set_controls_busy(True)
        self._move_worker = StageMoveWorker(self.stage, mode, x_um=x_um, y_um=y_um, dispenser=disp)
        self._move_worker.finished_signal.connect(self._on_manual_stage_move_finished)
        self._move_worker.error_signal.connect(self._on_manual_stage_move_error)
        self._move_worker.start()
        self._push_mobile_state()

    def _on_mobile_command(self, source: str, payload: object) -> None:
        if self._closing or not isinstance(payload, dict):
            return
        op = str(payload.get("op", "") or "").strip().lower()
        if op == "estop":
            self.trigger_estop()
            return
        if op == "estop_reset":
            self.reset_estop(silent=True)
            return
        if op == "jog":
            dx = float(payload.get("dx_um", 0.0))
            dy = float(payload.get("dy_um", 0.0))
            if np.isfinite(dx) and np.isfinite(dy) and (abs(dx) > 0.0 or abs(dy) > 0.0):
                self._start_mobile_stage_move("rel", dx, dy)
        elif op == "move_abs":
            tx = float(payload.get("x_um", 0.0))
            ty = float(payload.get("y_um", 0.0))
            if np.isfinite(tx) and np.isfinite(ty):
                self._start_mobile_stage_move("abs", tx, ty)
        elif op == "refresh":
            self._start_mobile_stage_move("query")
        elif op == "add_point":
            use_cur = bool(payload.get("use_current", False))
            lbl = str(payload.get("label", "") or "")
            note = str(payload.get("note", "") or "")
            if use_cur:
                self._register_point(None, None, lbl, note, source="mobile")
            else:
                px = float(payload.get("x_um", 0.0))
                py = float(payload.get("y_um", 0.0))
                if np.isfinite(px) and np.isfinite(py):
                    self._register_point(px, py, lbl, note, source="mobile")
        elif op == "update_point":
            pid = int(payload.get("point_id", 0))
            self.point_store.update(
                pid,
                label=payload.get("label"),
                note=payload.get("note"),
            )
            self._sync_registered_points_ui()
        elif op == "delete_point":
            self._delete_registered_point(int(payload.get("point_id", 0)))
        elif op == "move_point":
            self._move_to_registered_point(int(payload.get("point_id", 0)), from_mobile=True)
        elif op == "point_to_spot":
            self._promote_registered_point_to_spot(int(payload.get("point_id", 0)))
        elif op == "snap_camera":
            self._capture_single_preview()
        elif op == "clear_trail":
            sx, sy = self._cached_stage_xy()
            self._stage_trail = [(round(sx, 3), round(sy, 3))]
            self._push_mobile_state()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._closing = True
        self._stop_live_preview()
        self._stop_picoquant_live()
        self._stop_counter_stream()
        self._stop_mobile_hub()
        if not self._estop_latched:
            self.trigger_estop()

        workers = (
            self.worker,
            self._cal_worker,
            self._move_worker,
            self._disp_worker,
            self._live_worker,
            self._diag_worker,
            self._counter_single_worker,
        )
        for w in workers:
            self._disconnect_worker_signals(w)

        still_running = False
        for w in workers:
            if w is not None and w.isRunning():
                if not w.wait(5000):
                    still_running = True

        if still_running:
            self.status_label.setText("バックグラウンド処理の停止待機中です。終了を自動的に再試行します...")
            event.ignore()
            QTimer.singleShot(250, self.close)
            return

        for th in self._retiring_store_threads:
            th.join(timeout=5.0)
        self._retiring_store_threads.clear()

        if self.session_store is not None:
            try:
                self.session_store.close()
            except Exception:
                logger.exception("Failed closing session store on exit")
        try:
            self._disconnect_hardware()
        except Exception:
            logger.exception("Failed disconnecting hardware on exit")
        super().closeEvent(event)
