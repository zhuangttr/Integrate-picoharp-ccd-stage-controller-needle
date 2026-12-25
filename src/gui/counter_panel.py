"""Integrated Hamamatsu C8855-01 Photon Counting Unit GUI Panel (PySide6 + Matplotlib).

Provides real-time large count-rate display, optical alignment meter with peak hold,
gate-time / transfer / trigger / PMT power controls, dark subtraction, live time-series
graph, and CSV export. Can run concurrently with manual FC-401 XY jogging for alignment.
"""

from __future__ import annotations

import csv
from typing import Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.config import CounterConfig
from src.drivers.counter_c8855 import (
    GATE_PRESETS,
    TRANSFER_BLOCK,
    TRANSFER_SINGLE,
    TRIGGER_EXTERNAL,
    TRIGGER_SOFTWARE,
    CounterSnapshot,
)


def _format_cps(cps: float) -> str:
    val = float(cps)
    if val >= 1_000_000.0:
        return f"{val / 1_000_000.0:.3f} Mcps"
    if val >= 1_000.0:
        return f"{val / 1_000.0:.2f} kcps"
    return f"{val:.1f} cps"


class CounterPanel(QWidget):
    """Hamamatsu C8855-01 live photon counter & optical alignment panel."""

    start_requested = Signal(dict)  # {gate_time_code, transfer_mode, trigger_mode, max_points}
    stop_requested = Signal()
    single_shot_requested = Signal(int)  # gate_time_code
    clear_requested = Signal()
    pmt_power_toggled = Signal(bool)
    dark_cps_changed = Signal(float)
    peak_reset_requested = Signal()

    BG_FIG = "#12161c"
    BG_AX = "#0d1117"
    FG_TEXT = "#d0d7de"
    GRID_COLOR = "#262c36"

    def __init__(self, config: CounterConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._config = config
        self._running: bool = False
        self._last_snapshot: Optional[CounterSnapshot] = None
        self._build_ui()
        self._load_config(config)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)

        # Action toolbar
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.btn_start = QPushButton("▶ 計測開始")
        self.btn_start.setStyleSheet(
            "QPushButton { background-color: #238636; color: #ffffff; font-weight: bold; padding: 5px 12px; }"
            "QPushButton:hover { background-color: #2ea043; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.btn_start.clicked.connect(self._on_start_clicked)

        self.btn_stop = QPushButton("■ 停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet(
            "QPushButton { background-color: #b62324; color: #ffffff; font-weight: bold; padding: 5px 10px; }"
            "QPushButton:hover { background-color: #da3633; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.btn_stop.clicked.connect(self.stop_requested.emit)

        self.btn_single = QPushButton("1回計測")
        self.btn_single.clicked.connect(
            lambda: self.single_shot_requested.emit(int(self.gate_combo.currentData()))
        )

        self.btn_clear = QPushButton("↺ クリア")
        self.btn_clear.clicked.connect(self._on_clear_clicked)

        self.btn_csv = QPushButton("💾 CSV保存")
        self.btn_csv.clicked.connect(self._export_csv_dialog)

        self.lbl_device = QLabel("● C8855-01 未接続")
        self.lbl_device.setStyleSheet(
            "color: #8b949e; background-color: #161b22; border: 1px solid #30363d; "
            "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
        )

        for w in (self.btn_start, self.btn_stop, self.btn_single, self.btn_clear, self.btn_csv):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.lbl_device)
        root.addLayout(bar)

        # Hero readout + Optical Alignment Bar
        hero = QFrame()
        hero.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        h_lay = QVBoxLayout(hero)
        h_lay.setContentsMargins(10, 8, 10, 8)
        h_lay.setSpacing(6)

        top_row = QHBoxLayout()
        self.lbl_rate_big = QLabel("0.0 cps")
        self.lbl_rate_big.setStyleSheet(
            "color: #38bdf8; font-family: 'Consolas', 'Courier New', monospace; "
            "font-size: 26px; font-weight: bold; border: none;"
        )
        top_row.addWidget(self.lbl_rate_big)

        detail_col = QVBoxLayout()
        detail_col.setSpacing(1)
        self.lbl_raw_gate = QLabel("ゲートカウント: 0  (Gate: 100 ms)")
        self.lbl_raw_gate.setStyleSheet("color: #c9d1d9; font-size: 12px; border: none;")
        self.lbl_dark_badge = QLabel("ダーク減算: OFF (0.0 cps)")
        self.lbl_dark_badge.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        detail_col.addWidget(self.lbl_raw_gate)
        detail_col.addWidget(self.lbl_dark_badge)
        top_row.addLayout(detail_col)
        top_row.addStretch(1)

        self.lbl_overflow = QLabel("")
        self.lbl_overflow.setStyleSheet("color: #f85149; font-weight: bold; font-size: 12px; border: none;")
        top_row.addWidget(self.lbl_overflow)
        h_lay.addLayout(top_row)

        # Optical alignment bar with peak hold
        align_row = QHBoxLayout()
        align_lbl = QLabel("アライメント:")
        align_lbl.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        self.align_bar = QProgressBar()
        self.align_bar.setRange(0, 1000)
        self.align_bar.setValue(0)
        self.align_bar.setTextVisible(False)
        self.align_bar.setFixedHeight(14)
        self.align_bar.setStyleSheet(
            "QProgressBar { background-color: #0d1117; border: 1px solid #30363d; border-radius: 4px; }"
            "QProgressBar::chunk { background-color: #2ea043; border-radius: 3px; }"
        )
        self.lbl_peak = QLabel("Peak: 0.0 cps")
        self.lbl_peak.setStyleSheet("color: #f0b72f; font-weight: bold; font-size: 12px; border: none;")
        self.btn_peak_reset = QPushButton("ピークリセット")
        self.btn_peak_reset.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        self.btn_peak_reset.clicked.connect(self.peak_reset_requested.emit)
        align_row.addWidget(align_lbl)
        align_row.addWidget(self.align_bar, stretch=1)
        align_row.addWidget(self.lbl_peak)
        align_row.addWidget(self.btn_peak_reset)
        h_lay.addLayout(align_row)

        # Stats summary line
        self.lbl_stats = QLabel("平均: —  ｜  σ: —  ｜  SNR: —  ｜  最小/最大: —  ｜  積算: 0  ｜  点数: 0")
        self.lbl_stats.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        h_lay.addWidget(self.lbl_stats)
        root.addWidget(hero)

        # Split body: Left settings | Right live plot
        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self._build_settings_panel(), stretch=0)
        body.addWidget(self._build_plot_widget(), stretch=1)
        root.addLayout(body, stretch=1)

    def _build_settings_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(265)

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(6)

        card = QFrame()
        card.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        form = QFormLayout(card)
        form.setContentsMargins(8, 6, 8, 6)
        form.setSpacing(5)

        self.gate_combo = QComboBox()
        for preset in GATE_PRESETS:
            self.gate_combo.addItem(str(preset["label"]), int(preset["code"]))
        form.addRow("ゲート時間:", self.gate_combo)

        self.acq_mode_combo = QComboBox()
        self.acq_mode_combo.addItem("連続計測", "continuous")
        self.acq_mode_combo.addItem("回数指定 (N点)", "finite")
        self.acq_mode_combo.currentIndexChanged.connect(self._update_finite_enabled)
        form.addRow("計測モード:", self.acq_mode_combo)

        self.n_points_spin = QSpinBox()
        self.n_points_spin.setRange(1, 5000)
        self.n_points_spin.setValue(100)
        self.n_points_spin.setEnabled(False)
        form.addRow("計測点数 N:", self.n_points_spin)

        self.transfer_combo = QComboBox()
        self.transfer_combo.addItem("Single (1点ずつ)", TRANSFER_SINGLE)
        self.transfer_combo.addItem("Block (一括転送)", TRANSFER_BLOCK)
        form.addRow("転送方式:", self.transfer_combo)

        self.trigger_combo = QComboBox()
        self.trigger_combo.addItem("内部トリガ", TRIGGER_SOFTWARE)
        self.trigger_combo.addItem("外部トリガ", TRIGGER_EXTERNAL)
        form.addRow("トリガ:", self.trigger_combo)

        self.pmt_chk = QCheckBox("PMT 電源 ON (SetPmtPower)")
        self.pmt_chk.toggled.connect(self.pmt_power_toggled.emit)
        form.addRow(self.pmt_chk)

        dark_row = QHBoxLayout()
        self.btn_set_dark = QPushButton("現在平均をダーク設定")
        self.btn_set_dark.setStyleSheet("padding: 3px 6px; font-size: 11px;")
        self.btn_set_dark.clicked.connect(self._on_set_dark_from_mean)
        self.btn_clr_dark = QPushButton("解除")
        self.btn_clr_dark.setStyleSheet("padding: 3px 6px; font-size: 11px;")
        self.btn_clr_dark.clicked.connect(lambda: self.dark_cps_changed.emit(0.0))
        dark_row.addWidget(self.btn_set_dark, stretch=2)
        dark_row.addWidget(self.btn_clr_dark, stretch=1)
        form.addRow("ダーク:", dark_row)
        lay.addWidget(card)

        # Plot controls
        pcard = QFrame()
        pcard.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        pform = QFormLayout(pcard)
        pform.setContentsMargins(8, 6, 8, 6)
        pform.setSpacing(5)

        self.window_pts_combo = QComboBox()
        for label, val in (("100 点", 100), ("300 点", 300), ("1000 点", 1000), ("すべて", 0)):
            self.window_pts_combo.addItem(label, val)
        self.window_pts_combo.setCurrentIndex(1)
        self.window_pts_combo.currentIndexChanged.connect(self._rerender_last)
        pform.addRow("表示点数:", self.window_pts_combo)

        self.log_y_chk = QCheckBox("対数 Y 軸 (Log)")
        self.log_y_chk.toggled.connect(self._rerender_last)
        pform.addRow(self.log_y_chk)

        self.auto_y_chk = QCheckBox("自動 Y スケール")
        self.auto_y_chk.setChecked(True)
        self.auto_y_chk.toggled.connect(self._on_auto_y_toggled)
        pform.addRow(self.auto_y_chk)

        self.manual_ymax_spin = QDoubleSpinBox()
        self.manual_ymax_spin.setRange(10.0, 1e8)
        self.manual_ymax_spin.setDecimals(0)
        self.manual_ymax_spin.setSuffix(" cps")
        self.manual_ymax_spin.setValue(100000.0)
        self.manual_ymax_spin.setEnabled(False)
        self.manual_ymax_spin.valueChanged.connect(self._rerender_last)
        pform.addRow("Y上限:", self.manual_ymax_spin)

        self.target_line_spin = QDoubleSpinBox()
        self.target_line_spin.setRange(0.0, 1e8)
        self.target_line_spin.setDecimals(0)
        self.target_line_spin.setSuffix(" cps")
        self.target_line_spin.setValue(0.0)
        self.target_line_spin.valueChanged.connect(self._rerender_last)
        pform.addRow("目標ライン:", self.target_line_spin)

        lay.addWidget(pcard)
        lay.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _build_plot_widget(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self.figure = Figure(figsize=(6.5, 3.6), dpi=100, facecolor=self.BG_FIG)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        ax = self.ax
        ax.set_facecolor(self.BG_AX)
        ax.tick_params(colors=self.FG_TEXT, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.grid(True, color=self.GRID_COLOR, linestyle=":", linewidth=0.7, alpha=0.75)
        ax.set_xlabel("Time (s)", color=self.FG_TEXT, fontsize=10)
        ax.set_ylabel("Count Rate (cps)", color=self.FG_TEXT, fontsize=10)
        (self._trace_line,) = ax.plot([], [], color="#38bdf8", linewidth=1.6, marker=".", markersize=3.5, zorder=3)
        self._target_line = ax.axhline(0.0, color="#f59e0b", linestyle="--", linewidth=1.2, zorder=2)
        self._target_line.set_visible(False)
        self.figure.tight_layout()

        lay.addWidget(self.canvas, stretch=1)
        return panel

    def _load_config(self, cfg: CounterConfig) -> None:
        g_idx = self.gate_combo.findData(int(cfg.gate_time_code))
        if g_idx >= 0:
            self.gate_combo.setCurrentIndex(g_idx)
        t_idx = self.transfer_combo.findData(int(cfg.transfer_mode))
        if t_idx >= 0:
            self.transfer_combo.setCurrentIndex(t_idx)
        tr_idx = self.trigger_combo.findData(int(cfg.trigger_mode))
        if tr_idx >= 0:
            self.trigger_combo.setCurrentIndex(tr_idx)

    def _update_finite_enabled(self) -> None:
        self.n_points_spin.setEnabled(str(self.acq_mode_combo.currentData()) == "finite")

    def _on_auto_y_toggled(self, checked: bool) -> None:
        self.manual_ymax_spin.setEnabled(not checked)
        self._rerender_last()

    def _on_start_clicked(self) -> None:
        max_pts = int(self.n_points_spin.value()) if str(self.acq_mode_combo.currentData()) == "finite" else 0
        self.start_requested.emit(
            {
                "gate_time_code": int(self.gate_combo.currentData()),
                "transfer_mode": int(self.transfer_combo.currentData()),
                "trigger_mode": int(self.trigger_combo.currentData()),
                "max_points": max_pts,
            }
        )

    def _on_clear_clicked(self) -> None:
        self._last_snapshot = None
        self.lbl_rate_big.setText("0.0 cps")
        self.lbl_peak.setText("Peak: 0.0 cps")
        self.align_bar.setValue(0)
        self._trace_line.set_data([], [])
        self.canvas.draw_idle()
        self.clear_requested.emit()

    def _on_set_dark_from_mean(self) -> None:
        if self._last_snapshot is not None and self._last_snapshot.total_samples > 0:
            raw_mean = self._last_snapshot.mean_cps + self._last_snapshot.dark_cps
            self.dark_cps_changed.emit(max(0.0, raw_mean))

    def max_display_points(self) -> int:
        return int(self.window_pts_combo.currentData() or 0)

    def set_disconnected(self) -> None:
        self._running = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_device.setText("● C8855-01 未接続")
        self.lbl_device.setStyleSheet(
            "color: #8b949e; background-color: #161b22; border: 1px solid #30363d; "
            "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
        )

    def update_snapshot(self, snap: CounterSnapshot) -> None:
        self._last_snapshot = snap
        self._running = bool(snap.running)
        self.btn_start.setEnabled(not snap.running)
        self.btn_stop.setEnabled(snap.running)
        self.btn_single.setEnabled(not snap.running)
        self.gate_combo.setEnabled(not snap.running)
        self.transfer_combo.setEnabled(not snap.running)
        self.trigger_combo.setEnabled(not snap.running)

        if not snap.connected:
            self.set_disconnected()
        elif snap.simulation:
            self.lbl_device.setText("● C8855-01 (仮想)")
            self.lbl_device.setStyleSheet(
                "color: #79c0ff; background-color: #0c2d6b; border: 1px solid #1f6feb; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
            )
        else:
            self.lbl_device.setText(f"● C8855-01 WinUSB (ID={snap.board_id})")
            self.lbl_device.setStyleSheet(
                "color: #7ee787; background-color: #0d3a1f; border: 1px solid #2ea043; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
            )

        self.pmt_chk.blockSignals(True)
        self.pmt_chk.setChecked(bool(snap.pmt_power))
        self.pmt_chk.blockSignals(False)

        self.lbl_rate_big.setText(_format_cps(snap.latest_net_cps))
        self.lbl_raw_gate.setText(f"ゲートカウント: {snap.latest_raw_count:,}  (Gate: {snap.gate_label})")
        if snap.dark_cps > 0.0:
            self.lbl_dark_badge.setText(f"ダーク減算: ON (-{_format_cps(snap.dark_cps)})")
            self.lbl_dark_badge.setStyleSheet("color: #f0b72f; font-size: 11px; border: none;")
        else:
            self.lbl_dark_badge.setText("ダーク減算: OFF")
            self.lbl_dark_badge.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")

        if snap.overflow:
            self.lbl_overflow.setText("⚠ OVERFLOW (0xFFFFFFFF)")
        elif snap.last_error:
            self.lbl_overflow.setText(f"⚠ {snap.last_error}")
        else:
            self.lbl_overflow.setText("")

        peak = max(snap.peak_cps, 1.0)
        frac = min(1.0, max(0.0, snap.latest_net_cps / peak))
        self.align_bar.setValue(int(round(frac * 1000.0)))
        self.lbl_peak.setText(f"Peak: {_format_cps(snap.peak_cps)}")

        if snap.total_samples > 0:
            self.lbl_stats.setText(
                f"平均: {_format_cps(snap.mean_cps)}  ｜  σ: {_format_cps(snap.std_cps)}  ｜  "
                f"SNR: {snap.snr:.1f}  ｜  最小/最大: {_format_cps(snap.min_cps)} / {_format_cps(snap.max_cps)}  ｜  "
                f"積算: {snap.sum_counts:,}  ｜  点数: {snap.total_samples}"
            )
        else:
            self.lbl_stats.setText("平均: —  ｜  σ: —  ｜  SNR: —  ｜  最小/最大: —  ｜  積算: 0  ｜  点数: 0")

        self._render_plot(snap)

    def _rerender_last(self) -> None:
        if self._last_snapshot is not None:
            self._render_plot(self._last_snapshot)

    def _render_plot(self, snap: CounterSnapshot) -> None:
        ax = self.ax
        t = snap.times_s
        y = snap.cps_values
        max_pts = self.max_display_points()
        if max_pts > 0 and t.size > max_pts:
            t = t[-max_pts:]
            y = y[-max_pts:]

        use_log = self.log_y_chk.isChecked()
        y_draw = np.where(y > 0.0, y, np.nan) if use_log else y
        self._trace_line.set_data(t, y_draw)

        tgt = float(self.target_line_spin.value())
        if tgt > 0.0:
            self._target_line.set_ydata([tgt, tgt])
            self._target_line.set_visible(True)
        else:
            self._target_line.set_visible(False)

        ax.set_yscale("log" if use_log else "linear")
        if t.size >= 2:
            x0, x1 = float(t[0]), float(t[-1])
            if x1 <= x0:
                x1 = x0 + 1.0
            ax.set_xlim(x0, x1)
        elif t.size == 1:
            ax.set_xlim(max(0.0, float(t[0]) - 0.5), float(t[0]) + 1.0)

        if self.auto_y_chk.isChecked():
            finite = y[np.isfinite(y)]
            if use_log:
                pos = finite[finite > 0.0]
                if pos.size > 0:
                    ax.set_ylim(max(0.5, float(np.min(pos)) * 0.6), max(float(np.max(pos)), tgt) * 1.6)
            else:
                hi = max(100.0, float(np.max(finite)) * 1.15 if finite.size > 0 else 100.0, tgt * 1.1)
                ax.set_ylim(0.0, hi)
        else:
            ymax = max(10.0, float(self.manual_ymax_spin.value()))
            ax.set_ylim(1.0 if use_log else 0.0, ymax)

        self.canvas.draw_idle()

    def _export_csv_dialog(self) -> None:
        snap = self._last_snapshot
        if snap is None or snap.times_s.size == 0:
            QMessageBox.information(self, "CSV保存", "保存するカウントデータがありません。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "C8855-01 計測データを CSV 保存", "c8855_counts.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            f.write(f"# device: {snap.device_name}\n")
            f.write(f"# gate_time: {snap.gate_label} ({snap.gate_s} s)\n")
            f.write(f"# dark_cps: {snap.dark_cps:.3f}\n")
            writer = csv.writer(f)
            writer.writerow(["time_s", "raw_count", "net_cps"])
            for t, rc, nc in zip(snap.times_s, snap.raw_counts, snap.cps_values):
                writer.writerow([f"{float(t):.4f}", f"{int(rc)}", f"{float(nc):.3f}"])
