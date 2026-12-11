from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.vision.auto_calibrator import AutoPixelCalibrator


class CameraPreviewPanel(QWidget):
    """ThorCam の生画像および背景除去後の処理画像をリアルタイム表示するパネル。"""

    snapshot_requested = Signal()
    live_toggled = Signal(bool)
    exposure_changed = Signal(float)

    def __init__(self, initial_exposure_ms: float = 30.0, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._last_raw: Optional[np.ndarray] = None
        self._last_label: str = "未撮影（「1枚撮影」または「ライブ表示」を押してください）"
        self._laser_center_px: Optional[tuple[float, float]] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # 上部操作バー
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.snap_btn = QPushButton("📷 1枚撮影")
        self.snap_btn.setToolTip("現在の ThorCam 映像を1フレーム取得して表示します。")
        self.snap_btn.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.snap_btn.clicked.connect(self.snapshot_requested.emit)

        self.live_btn = QPushButton("▶ ライブ表示")
        self.live_btn.setCheckable(True)
        self.live_btn.setToolTip("ThorCam の映像を連続表示します（スキャン・校正開始時は自動で一時停止します）。")
        self.live_btn.toggled.connect(self._on_live_button_toggled)

        self.processed_chk = QCheckBox("処理画像（背景除去後）")
        self.processed_chk.setToolTip("チェックONで、自動校正・輝点相関に使用される背景除去＆ノイズ抑圧後の画像を表示します。")
        self.processed_chk.toggled.connect(lambda _c: self._render_current())

        self.autocontrast_chk = QCheckBox("オートコントラスト")
        self.autocontrast_chk.setChecked(True)
        self.autocontrast_chk.setToolTip("暗い輝点でも視認しやすいようにコントラストを自動伸張します。")
        self.autocontrast_chk.toggled.connect(lambda _c: self._render_current())

        exp_lbl = QLabel("露光:")
        exp_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.exposure_spin = QDoubleSpinBox()
        self.exposure_spin.setRange(0.1, 5000.0)
        self.exposure_spin.setDecimals(1)
        self.exposure_spin.setSingleStep(10.0)
        self.exposure_spin.setSuffix(" ms")
        self.exposure_spin.setValue(float(initial_exposure_ms))
        self.exposure_spin.valueChanged.connect(lambda v: self.exposure_changed.emit(float(v)))

        bar.addWidget(self.snap_btn)
        bar.addWidget(self.live_btn)
        bar.addWidget(self.processed_chk)
        bar.addWidget(self.autocontrast_chk)
        bar.addStretch(1)
        bar.addWidget(exp_lbl)
        bar.addWidget(self.exposure_spin)
        layout.addLayout(bar)

        # 情報ラベル（輝度統計・ソース表示）
        self.info_label = QLabel(self._last_label)
        self.info_label.setStyleSheet("color: #79c0ff; font-size: 11px; padding: 2px 4px;")
        layout.addWidget(self.info_label)

        # 画像表示エリア
        self.image_label = QLabel("カメラ画像待機中 — 「📷 1枚撮影」または「▶ ライブ表示」を押してください")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(240)
        self.image_label.setStyleSheet(
            "QLabel { background-color: #0d1117; color: #8b949e; border: 1px solid #30363d; border-radius: 4px; }"
        )
        layout.addWidget(self.image_label, stretch=1)

    @property
    def is_live(self) -> bool:
        return self.live_btn.isChecked()

    def set_live_checked(self, active: bool) -> None:
        self.live_btn.blockSignals(True)
        self.live_btn.setChecked(bool(active))
        self._style_live_btn(bool(active))
        self.live_btn.blockSignals(False)

    def set_exposure_value(self, exposure_ms: float) -> None:
        self.exposure_spin.blockSignals(True)
        self.exposure_spin.setValue(float(exposure_ms))
        self.exposure_spin.blockSignals(False)

    def set_laser_center(self, center_px: Optional[tuple[float, float]]) -> None:
        self._laser_center_px = center_px
        self._render_current()

    def set_controls_busy(self, busy: bool) -> None:
        self.snap_btn.setEnabled(not busy)
        self.live_btn.setEnabled(not busy)

    def _style_live_btn(self, checked: bool) -> None:
        if checked:
            self.live_btn.setText("■ ライブ停止")
            self.live_btn.setStyleSheet(
                "QPushButton { background-color: #b91c1c; color: #ffffff; font-weight: bold; }"
                "QPushButton:hover { background-color: #dc2626; }"
            )
        else:
            self.live_btn.setText("▶ ライブ表示")
            self.live_btn.setStyleSheet("")

    def _on_live_button_toggled(self, checked: bool) -> None:
        self._style_live_btn(checked)
        self.live_toggled.emit(bool(checked))

    def update_frame(self, image: np.ndarray, label: str = "") -> None:
        arr = np.asarray(image)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        self._last_raw = np.array(arr, copy=True)
        if label:
            self._last_label = label
        self._render_current()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._last_raw is not None:
            self._render_current()

    def _render_current(self) -> None:
        if self._last_raw is None or self._last_raw.size == 0:
            return

        raw = self._last_raw
        h, w = raw.shape[:2]
        raw_min = float(np.min(raw))
        raw_med = float(np.median(raw))
        raw_max = float(np.max(raw))
        sat_thresh = 250.0 if raw.dtype == np.uint8 else (65000.0 if raw_max > 255.0 else 250.0)
        sat_cnt = int(np.count_nonzero(raw >= sat_thresh))

        show_proc = self.processed_chk.isChecked()
        if show_proc:
            disp = AutoPixelCalibrator.preprocess_for_correlation(raw)
            mode_tag = "処理画像(背景除去)"
        else:
            disp = raw.astype(np.float64, copy=False)
            mode_tag = "生画像"

        if self.autocontrast_chk.isChecked():
            lo = float(np.percentile(disp, 1.0))
            hi = float(np.max(disp))
            if hi <= lo + 1e-6:
                hi = lo + 1.0
        else:
            lo = 0.0
            hi = 255.0 if (not show_proc and raw_max <= 255.0) else max(float(np.max(disp)), 1.0)

        norm = np.clip((disp - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        u8 = np.ascontiguousarray((norm * 255.0).astype(np.uint8))

        qimg = QImage(u8.data, w, h, w, QImage.Format_Grayscale8).copy()
        pix = QPixmap.fromImage(qimg)

        # 励起レーザー中心（または画像中心）の十字ガイドを描画
        painter = QPainter(pix)
        cx, cy = self._laser_center_px if self._laser_center_px is not None else (0.5 * w, 0.5 * h)
        pen = QPen(QColor("#22c55e" if self._laser_center_px is None else "#f59e0b"))
        pen.setWidth(2)
        painter.setPen(pen)
        arm = max(14, int(min(w, h) * 0.03))
        ix, iy = int(round(cx)), int(round(cy))
        painter.drawLine(ix - arm, iy, ix + arm, iy)
        painter.drawLine(ix, iy - arm, ix, iy + arm)
        painter.end()

        target_sz = self.image_label.size()
        if target_sz.width() > 20 and target_sz.height() > 20:
            pix = pix.scaled(target_sz, Qt.KeepAspectRatio, Qt.FastTransformation)
        self.image_label.setPixmap(pix)
        self.info_label.setText(
            f"{self._last_label} ｜ [{mode_tag}] {w}×{h}px ｜ "
            f"輝度 min={raw_min:.0f} / med={raw_med:.1f} / max={raw_max:.0f} (飽和={sat_cnt}px)"
        )
