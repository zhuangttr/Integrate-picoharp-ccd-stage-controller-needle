from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PySide6.QtCore import Qt, Signal

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.models import ScatterSpot
from src.vision.auto_calibrator import AutoPixelCalibrator


class _ClickableImageLabel(QLabel):
    clicked_pos = Signal(float, float)
    resized = Signal()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.LeftButton:
            pos = event.position()
            self.clicked_pos.emit(float(pos.x()), float(pos.y()))
        super().mousePressEvent(event)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.resized.emit()


class CameraPreviewPanel(QWidget):
    """ThorCam の生画像および背景除去後の処理画像をリアルタイム表示し、1クリックで輝点座標抽出できるパネル。"""

    snapshot_requested = Signal()
    live_toggled = Signal(bool)
    exposure_changed = Signal(float)
    detect_spots_requested = Signal()
    pixel_clicked = Signal(float, float)
    laser_center_picked = Signal(float, float)

    def __init__(self, initial_exposure_ms: float = 30.0, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._last_raw: Optional[np.ndarray] = None
        self._last_processed: Optional[np.ndarray] = None
        self._last_bit_depth: Optional[int] = None
        self._last_stage_xy: tuple[float, float] = (0.0, 0.0)
        self._last_stats: Optional[tuple[float, float, float, int]] = None
        self._base_pixmap: Optional[QPixmap] = None
        self._base_key: Optional[tuple[bool, bool, Optional[int]]] = None
        self._last_label: str = "未撮影（「1枚撮影」または「ライブ表示」を押してください）"
        self._laser_center_px: Optional[tuple[float, float]] = None
        self._overlay_spots: list[ScatterSpot] = []
        self._fiber_band_y: Optional[tuple[int, int]] = None
        self._last_display_geom: Optional[tuple[float, float, float, float, int, int]] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # 上部操作バー（2段構成で1340×860でも見切れないようにする）
        bar_top = QHBoxLayout()
        bar_top.setSpacing(6)
        bar_bot = QHBoxLayout()
        bar_bot.setSpacing(6)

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

        self.detect_spots_btn = QPushButton("✨ 輝点座標取得")
        self.detect_spots_btn.setToolTip(
            "現在表示中の1枚から横ファイバー上の輝点座標を即検出します（ステージ移動なし・高速）。"
        )
        self.detect_spots_btn.setStyleSheet(
            "QPushButton { background-color: #238636; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #2ea043; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.detect_spots_btn.clicked.connect(self.detect_spots_requested.emit)

        self.laser_pick_btn = QPushButton("🎯 レーザー位置登録")
        self.laser_pick_btn.setCheckable(True)
        self.laser_pick_btn.setToolTip(
            "ON にして映像上の励起レーザー照射スポットをクリックすると、レーザー中心 (u, v) を登録・保存します。"
        )
        self.laser_pick_btn.toggled.connect(self._on_laser_pick_toggled)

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

        bar_top.addWidget(self.snap_btn)
        bar_top.addWidget(self.live_btn)
        bar_top.addWidget(self.detect_spots_btn)
        bar_top.addWidget(self.laser_pick_btn)
        bar_top.addStretch(1)

        bar_bot.addWidget(self.processed_chk)
        bar_bot.addWidget(self.autocontrast_chk)
        bar_bot.addStretch(1)
        bar_bot.addWidget(exp_lbl)
        bar_bot.addWidget(self.exposure_spin)

        layout.addLayout(bar_top)
        layout.addLayout(bar_bot)

        # 情報ラベル（輝度統計・ソース表示）
        self.info_label = QLabel(self._last_label)
        self.info_label.setStyleSheet("color: #79c0ff; font-size: 11px; padding: 2px 4px;")
        layout.addWidget(self.info_label)

        # 画像表示エリア（クリックでピクセル座標→ステージ座標を即取得可能）
        self.image_label = _ClickableImageLabel("カメラ画像待機中 — 「📷 1枚撮影」または「▶ ライブ表示」を押してください")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(160, 120)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setCursor(Qt.CrossCursor)
        self.image_label.setStyleSheet(
            "QLabel { background-color: #0d1117; color: #8b949e; border: 1px solid #30363d; border-radius: 4px; }"
        )
        self.image_label.clicked_pos.connect(self._on_label_clicked)
        self.image_label.resized.connect(self._on_label_resized)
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
        if center_px == self._laser_center_px:
            return
        self._laser_center_px = center_px
        self._render_current()

    def set_controls_busy(self, busy: bool) -> None:
        if busy and self.laser_pick_btn.isChecked():
            self.laser_pick_btn.setChecked(False)
        self.snap_btn.setEnabled(not busy)
        self.live_btn.setEnabled(not busy)
        self.detect_spots_btn.setEnabled(not busy)
        self.laser_pick_btn.setEnabled(not busy)
        self.exposure_spin.setEnabled(not busy)

    def _on_laser_pick_toggled(self, active: bool) -> None:
        if active:
            self.laser_pick_btn.setStyleSheet(
                "QPushButton { background-color: #d97706; color: #ffffff; font-weight: bold; }"
            )
            self.info_label.setText("🎯 レーザー位置登録モード: カメラ画像上のレーザー光スポットをクリックしてください")
        else:
            self.laser_pick_btn.setStyleSheet("")
            self._render_current()

    def set_detected_spots(
        self,
        spots: Sequence[ScatterSpot],
        fiber_band_y: Optional[tuple[int, int]] = None,
    ) -> None:
        self._overlay_spots = list(spots)
        self._fiber_band_y = fiber_band_y
        self._render_current()

    @property
    def last_raw_frame(self) -> Optional[np.ndarray]:
        return self._last_raw

    @property
    def last_stage_xy(self) -> tuple[float, float]:
        return self._last_stage_xy

    def _on_label_clicked(self, lx: float, ly: float) -> None:
        if self._last_display_geom is None:
            return
        ox, oy, disp_w, disp_h, img_w, img_h = self._last_display_geom
        if disp_w <= 0.0 or disp_h <= 0.0:
            return
        if ox <= lx <= ox + disp_w and oy <= ly <= oy + disp_h:
            u = (lx - ox) * (img_w / disp_w)
            v = (ly - oy) * (img_h / disp_h)
            if self.laser_pick_btn.isChecked():
                u_snap, v_snap = self._snap_peak_near(u, v)
                self.laser_pick_btn.setChecked(False)
                self.laser_center_picked.emit(float(u_snap), float(v_snap))
                return
            self.pixel_clicked.emit(float(u), float(v))

    def _snap_peak_near(
        self,
        u: float,
        v: float,
        radius_px: int = 12,
        max_radius_px: int = 48,
    ) -> tuple[float, float]:
        """Refine clicked laser spot to sub-pixel local peak; expands window if saturated spot hits edge."""
        raw = self._last_raw
        if raw is None or raw.size == 0:
            return (u, v)
        h, w = raw.shape[:2]
        if self._last_bit_depth is not None and 1 <= self._last_bit_depth <= 16:
            sat_thresh = float((1 << self._last_bit_depth) - 1) * 0.98
        elif raw.dtype == np.uint8:
            sat_thresh = 250.0
        else:
            sat_thresh = 65000.0

        r = int(radius_px)
        cx_cur, cy_cur = float(u), float(v)
        while True:
            x0 = max(0, int(round(cx_cur)) - r)
            x1 = min(w, int(round(cx_cur)) + r + 1)
            y0 = max(0, int(round(cy_cur)) - r)
            y1 = min(h, int(round(cy_cur)) + r + 1)
            patch = raw[y0:y1, x0:x1].astype(np.float32, copy=False)
            if patch.size < 9:
                return (cx_cur, cy_cur)
            # Check boundary saturation BEFORE median/amp exit so clicks deep inside a wide plateau expand!
            sat_mask = patch >= sat_thresh
            touches_edge = False
            if np.any(sat_mask):
                if (x0 > 0 and np.any(sat_mask[:, 0])) or (x1 < w and np.any(sat_mask[:, -1])):
                    touches_edge = True
                if (y0 > 0 and np.any(sat_mask[0, :])) or (y1 < h and np.any(sat_mask[-1, :])):
                    touches_edge = True
            if touches_edge and r < max_radius_px:
                ys_s, xs_s = np.nonzero(sat_mask)
                cx_cur = float(np.mean(xs_s) + x0)
                cy_cur = float(np.mean(ys_s) + y0)
                r = min(max_radius_px, r + 12)
                continue
            bg = float(np.median(patch))
            sub = np.maximum(patch - bg, 0.0)
            amp = float(sub.max())
            sigma = 1.4826 * float(np.median(np.abs(patch - bg)))
            if amp < max(5.0 * sigma, 10.0):
                return (cx_cur, cy_cur)
            mask = sub >= 0.4 * amp
            ys_m, xs_m = np.nonzero(mask)
            wt = sub[ys_m, xs_m].astype(np.float64, copy=False)
            wsum = float(wt.sum())
            if wsum <= 0.0:
                return (cx_cur, cy_cur)
            return (float(np.dot(xs_m + x0, wt) / wsum), float(np.dot(ys_m + y0, wt) / wsum))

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

    def update_frame(
        self,
        image: np.ndarray,
        label: str = "",
        bit_depth: Optional[int] = None,
        stage_xy: Optional[tuple[float, float]] = None,
    ) -> None:
        arr = np.asarray(image)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        self._last_raw = np.array(arr, copy=True)
        self._last_processed = None
        self._last_stats = None
        self._base_pixmap = None
        self._base_key = None
        self._overlay_spots = []
        self._fiber_band_y = None
        self._last_bit_depth = int(bit_depth) if bit_depth is not None else None
        if stage_xy is not None:
            self._last_stage_xy = (float(stage_xy[0]), float(stage_xy[1]))
        if label:
            self._last_label = label
        self._render_current()

    @staticmethod
    def _preprocess_display_fast(raw: np.ndarray) -> np.ndarray:
        """Fast display-only background subtraction using 4x-downsampled OpenCV C++ GaussianBlur."""
        h, w = raw.shape[:2]
        if cv2 is None or h < 16 or w < 16:
            return AutoPixelCalibrator.preprocess_for_correlation(raw)
        if np.issubdtype(raw.dtype, np.integer):
            arr = raw.astype(np.float32, copy=False)
        else:
            arr = np.nan_to_num(raw.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        smooth = cv2.GaussianBlur(arr, (0, 0), 1.2, borderType=cv2.BORDER_REFLECT)
        dw = max(4, w // 4)
        dh = max(4, h // 4)
        small = cv2.resize(arr, (dw, dh), interpolation=cv2.INTER_AREA)
        bg_small = cv2.GaussianBlur(small, (0, 0), 8.75, borderType=cv2.BORDER_REFLECT)
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        hp = smooth - bg
        sample = hp[::4, ::4]
        med = float(np.median(sample))
        hp -= med
        sample = hp[::4, ::4]
        mad_sigma = 1.4826 * float(np.median(np.abs(sample)))
        peak_pos = float(np.max(hp))
        noise_floor = max(3.5 * mad_sigma, 2.0)
        if peak_pos > max(6.0 * mad_sigma, 5.0):
            sparse = np.where(hp > noise_floor, hp - noise_floor, 0.0).astype(np.float32, copy=False)
            if float(np.max(sparse)) > 1e-6:
                return sparse
        return hp

    def _compute_raw_stats(self, raw: np.ndarray) -> tuple[float, float, float, int]:
        h, w = raw.shape[:2]
        if self._last_bit_depth is not None and 1 <= self._last_bit_depth <= 16:
            full_scale = float((1 << self._last_bit_depth) - 1)
            sat_thresh = full_scale * 0.98
        elif raw.dtype == np.uint8:
            sat_thresh = 250.0
        else:
            sat_thresh = 65000.0

        if np.issubdtype(raw.dtype, np.integer):
            raw_min = float(np.min(raw))
            raw_max = float(np.max(raw))
            sat_cnt = int(np.count_nonzero(raw >= sat_thresh))
            med_src = raw[::4, ::4] if (h >= 16 and w >= 16) else raw
            raw_med = float(np.median(med_src))
            return (raw_min, raw_med, raw_max, sat_cnt)

        raw_f = raw.astype(np.float32, copy=False)
        finite_mask = np.isfinite(raw_f)
        if not np.any(finite_mask):
            return (0.0, 0.0, 0.0, 0)
        if np.all(finite_mask):
            raw_min = float(np.min(raw_f))
            raw_max = float(np.max(raw_f))
            sat_cnt = int(np.count_nonzero(raw_f >= sat_thresh))
            med_src = raw_f[::4, ::4] if (h >= 16 and w >= 16) else raw_f
            raw_med = float(np.median(med_src))
        else:
            vals = raw_f[finite_mask]
            raw_min = float(np.min(vals))
            raw_max = float(np.max(vals))
            sat_cnt = int(np.count_nonzero(vals >= sat_thresh))
            raw_med = float(np.median(vals[::4] if vals.size >= 4096 else vals))
        return (raw_min, raw_med, raw_max, sat_cnt)

    def _build_base_pixmap(self, raw: np.ndarray, show_proc: bool, autocontrast: bool) -> QPixmap:
        h, w = raw.shape[:2]
        if show_proc:
            if self._last_processed is None:
                self._last_processed = self._preprocess_display_fast(raw)
            disp = self._last_processed
        else:
            disp = raw

        is_int = np.issubdtype(disp.dtype, np.integer)
        if not is_int and disp.dtype != np.float32:
            disp = np.nan_to_num(disp.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        elif not is_int and not np.all(np.isfinite(disp)):
            disp = np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)

        if autocontrast:
            pct_src = disp[::4, ::4] if (h >= 16 and w >= 16) else disp
            lo = float(np.percentile(pct_src, 1.0))
            hi = float(np.max(disp))
            if not show_proc:
                is_8bit = self._last_bit_depth == 8 or raw.dtype == np.uint8
                min_span = 16.0 if (is_8bit or hi <= 255.0) else 64.0
                if hi - lo < min_span:
                    hi = lo + min_span
            elif hi <= lo + 1e-6:
                hi = lo + 1.0
        else:
            lo = 0.0
            if not show_proc and self._last_bit_depth is not None and 1 <= self._last_bit_depth <= 16:
                hi = float((1 << self._last_bit_depth) - 1)
            elif not show_proc and raw.dtype == np.uint8:
                hi = 255.0
            else:
                hi = max(float(np.max(disp)), 1.0)

        scale = 255.0 / max(hi - lo, 1e-9)
        if cv2 is not None and lo == 0.0 and is_int:
            u8 = np.ascontiguousarray(cv2.convertScaleAbs(disp, alpha=scale))
        else:
            disp_f32 = disp if disp.dtype == np.float32 else disp.astype(np.float32)
            norm = (disp_f32 - np.float32(lo)) * np.float32(scale)
            np.clip(norm, 0.0, 255.0, out=norm)
            u8 = np.ascontiguousarray(norm.astype(np.uint8))

        qimg = QImage(u8.data, w, h, w, QImage.Format_Grayscale8).copy()
        return QPixmap.fromImage(qimg)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._last_raw is not None:
            self._render_current()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self._last_raw is not None:
            self._render_current()

    def _on_label_resized(self) -> None:
        if self._last_raw is not None:
            self._render_current()

    def _render_current(self) -> None:
        if self._last_raw is None or self._last_raw.size == 0:
            return

        raw = self._last_raw
        h, w = raw.shape[:2]
        if h <= 0 or w <= 0:
            return

        if self._last_stats is None:
            self._last_stats = self._compute_raw_stats(raw)
        raw_min, raw_med, raw_max, sat_cnt = self._last_stats

        show_proc = self.processed_chk.isChecked()
        autocontrast = self.autocontrast_chk.isChecked()
        mode_tag = "処理画像(背景除去)" if show_proc else "生画像"
        key = (show_proc, autocontrast, self._last_bit_depth)
        if self._base_pixmap is None or self._base_key != key:
            self._base_pixmap = self._build_base_pixmap(raw, show_proc, autocontrast)
            self._base_key = key

        pix = self._base_pixmap
        dpr = max(1.0, float(self.devicePixelRatioF()))
        target_sz = self.image_label.contentsRect().size()
        if target_sz.width() > 20 and target_sz.height() > 20:
            phys_w = max(1, int(round(target_sz.width() * dpr)))
            phys_h = max(1, int(round(target_sz.height() * dpr)))
            pix = pix.scaled(phys_w, phys_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        else:
            pix = pix.copy()
        pix.setDevicePixelRatio(dpr)

        pw, ph = pix.width(), pix.height()
        disp_w = pw / dpr
        disp_h = ph / dpr
        lbl_sz = self.image_label.size()
        ox = 0.5 * (float(lbl_sz.width()) - disp_w)
        oy = 0.5 * (float(lbl_sz.height()) - disp_h)
        self._last_display_geom = (ox, oy, disp_w, disp_h, w, h)
        sx = disp_w / float(w)
        sy = disp_h / float(h)

        # Draw overlays AFTER scaling so downsampling never aliases them away
        painter = QPainter(pix)
        # 1) Horizontal fiber ROI band guides
        if self._fiber_band_y is not None:
            y0_b, y1_b = self._fiber_band_y
            band_pen = QPen(QColor(56, 189, 248, 170))
            band_pen.setStyle(Qt.DashLine)
            band_pen.setWidthF(1.2)
            painter.setPen(band_pen)
            painter.drawLine(0, int(round(y0_b * sy)), int(round(disp_w)), int(round(y0_b * sy)))
            painter.drawLine(0, int(round(y1_b * sy)), int(round(disp_w)), int(round(y1_b * sy)))

        # 2) Detected scatter spot markers right on the camera frame
        if self._overlay_spots:
            font = QFont()
            font.setPointSize(8)
            font.setBold(True)
            painter.setFont(font)
            spot_pen = QPen(QColor("#22d3ee"))
            spot_pen.setWidthF(1.8)
            painter.setPen(spot_pen)
            rad = max(7, int(round(min(disp_w, disp_h) * 0.018)))
            for sp in self._overlay_spots:
                px_x = int(round(sp.map_px_x * sx))
                px_y = int(round(sp.map_px_y * sy))
                painter.drawEllipse(px_x - rad, px_y - rad, rad * 2, rad * 2)
                painter.drawText(px_x + rad + 2, px_y - 2, f"#{sp.spot_id}")

        # 3) Laser center crosshair
        cx, cy = self._laser_center_px if self._laser_center_px is not None else (0.5 * w, 0.5 * h)
        pen = QPen(QColor("#22c55e" if self._laser_center_px is None else "#f59e0b"))
        pen.setWidthF(max(1.5, 2.0 / dpr))
        painter.setPen(pen)
        arm = max(8.0, min(disp_w, disp_h) * 0.03)
        ix = cx * sx
        iy = cy * sy
        painter.drawLine(int(round(ix - arm)), int(round(iy)), int(round(ix + arm)), int(round(iy)))
        painter.drawLine(int(round(ix)), int(round(iy - arm)), int(round(ix)), int(round(iy + arm)))
        painter.end()

        self.image_label.setPixmap(pix)
        depth_tag = f"{self._last_bit_depth}bit " if self._last_bit_depth is not None else ""
        self.info_label.setText(
            f"{self._last_label} ｜ [{mode_tag}] {depth_tag}{w}×{h}px ｜ "
            f"輝度 min={raw_min:.0f} / med={raw_med:.1f} / max={raw_max:.0f} (飽和={sat_cnt}px)"
        )
