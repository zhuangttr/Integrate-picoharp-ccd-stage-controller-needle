"""Integrated PicoQuant PicoHarp 300 Live Correlation g^(2)(tau) & TCSPC Lifetime (tau / FWHM) Panel.

Combines the capabilities of PicoHarpG2Viewer and PicoHarpEasyUI in PySide6 + Matplotlib,
sharing the single PicoHarp300Driver device handle with the main QD Single-Photon Finder app.
"""

from __future__ import annotations

from pathlib import Path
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
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.analysis.pq_file_io import (
    correlate_ptu_t2,
    export_g2_csv,
    export_histogram_csv,
    load_phu,
    load_ptu_t2,
)
from src.analysis.tcspc_analysis import (
    AntibunchingFitResult,
    LifetimeStats,
    analyze_lifetime_histogram,
    fit_antibunching,
    normalize_by_baseline,
    rebin_histogram,
)
from src.config import PicoHarpConfig
from src.drivers.picoharp300 import LivePicoHarpSettings, LivePicoHarpSnapshot


def _format_rate(hz: int | float) -> str:
    val = float(hz)
    if val >= 1_000_000.0:
        return f"{val / 1_000_000.0:.3f} Mcps"
    if val >= 1_000.0:
        return f"{val / 1_000.0:.2f} kcps"
    return f"{int(round(val)):,} cps"


class _MetricCard(QFrame):
    def __init__(self, title: str, initial: str = "—", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            "QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(1)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("color: #8b949e; font-size: 10px; border: none;")
        self.lbl_value = QLabel(initial)
        self.lbl_value.setStyleSheet("color: #f0f6fc; font-size: 13px; font-weight: bold; border: none;")
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_value)

    def set_metric(self, title: str, value: str, color: str = "#f0f6fc") -> None:
        self.lbl_title.setText(title)
        self.lbl_value.setText(value)
        self.lbl_value.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: bold; border: none;")


class PicoQuantPanel(QWidget):
    """Unified PicoHarp 300 live g^(2)(tau) & fluorescence lifetime panel + offline .ptu/.phu viewer."""

    start_requested = Signal(object)  # LivePicoHarpSettings
    stop_requested = Signal()
    clear_requested = Signal()
    apply_settings_requested = Signal(object)  # LivePicoHarpSettings

    BG_FIG = "#12161c"
    BG_AX = "#0d1117"
    FG_TEXT = "#d0d7de"
    GRID_COLOR = "#262c36"

    def __init__(self, ph_config: PicoHarpConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._ph_config = ph_config
        self._running: bool = False
        self._offline_snapshot: Optional[LivePicoHarpSnapshot] = None
        self._offline_source_name: str = ""
        self._last_snapshot: Optional[LivePicoHarpSnapshot] = None
        self._last_g2_fit: Optional[AntibunchingFitResult] = None
        self._last_lt_stats: Optional[LifetimeStats] = None
        self._last_plot_x = np.empty(0, dtype=np.float64)
        self._last_plot_counts = np.empty(0, dtype=np.float64)
        self._last_plot_g2 = np.empty(0, dtype=np.float64)
        self._render_tick: int = 0
        self._manual_xlim: Optional[tuple[float, float]] = None

        self._build_ui()
        self._load_initial_config(ph_config)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)

        # Action toolbar
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.btn_start = QPushButton("▶ 測定開始")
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

        self.btn_clear = QPushButton("↺ クリア")
        self.btn_clear.clicked.connect(self._on_clear_clicked)

        self.btn_open = QPushButton("📂 .ptu / .phu 開く")
        self.btn_open.clicked.connect(self._open_file_dialog)

        self.btn_csv = QPushButton("💾 CSV")
        self.btn_csv.clicked.connect(self._export_csv_dialog)

        self.btn_png = QPushButton("🖼 PNG")
        self.btn_png.clicked.connect(self._export_png_dialog)

        self.lbl_progress = QLabel("経過: 0.0 / 30.0 s")
        self.lbl_progress.setStyleSheet("color: #c9d1d9; font-weight: bold; font-size: 11px;")

        self.lbl_device = QLabel("● 未接続")
        self.lbl_device.setStyleSheet(
            "color: #8b949e; background-color: #161b22; border: 1px solid #30363d; "
            "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
        )

        for w in (self.btn_start, self.btn_stop, self.btn_clear, self.btn_open, self.btn_csv, self.btn_png):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.lbl_progress)
        bar.addWidget(self.lbl_device)
        root.addLayout(bar)

        # Info/warning banner
        self.banner_lbl = QLabel("")
        self.banner_lbl.setWordWrap(True)
        self.banner_lbl.setVisible(False)
        self.banner_lbl.setStyleSheet(
            "background-color: #2d1b06; color: #f0b72f; border: 1px solid #9e6a03; "
            "border-radius: 4px; padding: 4px 8px; font-size: 11px;"
        )
        root.addWidget(self.banner_lbl)

        # Main horizontal body: Left controls | Right plot + metrics
        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self._build_controls_scroll(), stretch=0)
        body.addWidget(self._build_plot_area(), stretch=1)
        root.addLayout(body, stretch=1)

    def _build_controls_scroll(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(295)

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(6)

        # Signal monitor card
        mon_frame = QFrame()
        mon_frame.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        mg = QGridLayout(mon_frame)
        mg.setContentsMargins(8, 6, 8, 6)
        mg.setSpacing(4)
        hdr = QLabel("入力信号モニター (Ch0 / Ch1)")
        hdr.setStyleSheet("color: #58a6ff; font-weight: bold; font-size: 11px; border: none;")
        mg.addWidget(hdr, 0, 0, 1, 2)

        l0 = QLabel("Ch0 (Sync/Det0):")
        l0.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        self.lbl_ch0 = QLabel("0 cps")
        self.lbl_ch0.setStyleSheet("color: #38bdf8; font-weight: bold; font-size: 13px; border: none;")
        mg.addWidget(l0, 1, 0)
        mg.addWidget(self.lbl_ch0, 1, 1)

        l1 = QLabel("Ch1 (Det1):")
        l1.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        self.lbl_ch1 = QLabel("0 cps")
        self.lbl_ch1.setStyleSheet("color: #3fb950; font-weight: bold; font-size: 13px; border: none;")
        mg.addWidget(l1, 2, 0)
        mg.addWidget(self.lbl_ch1, 2, 1)

        lp = QLabel("状態 / パイルアップ:")
        lp.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        self.lbl_pileup = QLabel("待機中")
        self.lbl_pileup.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        mg.addWidget(lp, 3, 0)
        mg.addWidget(self.lbl_pileup, 3, 1)
        lay.addWidget(mon_frame)

        # Mode & parameters
        f_frame = QFrame()
        f_frame.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        form = QFormLayout(f_frame)
        form.setContentsMargins(8, 6, 8, 6)
        form.setSpacing(5)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("相関 g(2) — T2 両側 ±τ (推奨)", "g2_t2")
        self.mode_combo.addItem("相関 g(2) — Hist (Ch0→Ch1)", "g2_hist")
        self.mode_combo.addItem("蛍光寿命 TCSPC (τ / FWHM)", "lifetime")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("測定モード:", self.mode_combo)

        # Quick lifetime presets (PicoHarpEasyUI)
        preset_row = QHBoxLayout()
        preset_row.setSpacing(3)
        self.btn_preset_std = QPushButton("標準 4ps")
        self.btn_preset_fast = QPushButton("高速 8ps")
        self.btn_preset_long = QPushButton("長寿命 32ps")
        for b, b_idx, sec in (
            (self.btn_preset_std, 0, 30.0),
            (self.btn_preset_fast, 1, 10.0),
            (self.btn_preset_long, 3, 60.0),
        ):
            b.setStyleSheet("padding: 3px 5px; font-size: 10px;")
            b.clicked.connect(lambda _c=False, bi=b_idx, s=sec: self._apply_lifetime_preset(bi, s))
            preset_row.addWidget(b)
        self.preset_container = QWidget()
        self.preset_container.setLayout(preset_row)
        form.addRow("寿命プリセット:", self.preset_container)

        self.acq_time_spin = QDoubleSpinBox()
        self.acq_time_spin.setRange(0.5, 36000.0)
        self.acq_time_spin.setDecimals(1)
        self.acq_time_spin.setSuffix(" s")
        self.acq_time_spin.setValue(30.0)
        form.addRow("測定時間:", self.acq_time_spin)

        self.window_spin = QDoubleSpinBox()
        self.window_spin.setRange(20.0, 20000.0)
        self.window_spin.setDecimals(0)
        self.window_spin.setSuffix(" ns")
        self.window_spin.setValue(200.0)
        form.addRow("T2 相関窓 ±:", self.window_spin)

        self.t2_bin_combo = QComboBox()
        for ps_val, lbl in (
            (100.0, "100 ps"),
            (250.0, "250 ps"),
            (500.0, "500 ps"),
            (1000.0, "1.0 ns"),
            (2000.0, "2.0 ns"),
            (4000.0, "4.0 ns"),
            (10000.0, "10.0 ns"),
        ):
            self.t2_bin_combo.addItem(lbl, ps_val)
        self.t2_bin_combo.setCurrentIndex(3)
        form.addRow("T2 ビン幅:", self.t2_bin_combo)

        self.hist_bin_combo = QComboBox()
        for b in range(8):
            self.hist_bin_combo.addItem(f"Bin {b} ({4 * (2 ** b)} ps)", b)
        self.hist_bin_combo.setCurrentIndex(4)
        form.addRow("Hist 分解能:", self.hist_bin_combo)

        self.hist_offset_spin = QSpinBox()
        self.hist_offset_spin.setRange(0, 100_000_000)
        self.hist_offset_spin.setSuffix(" ns")
        form.addRow("Hist Offset:", self.hist_offset_spin)

        self.hist_tau0_spin = QDoubleSpinBox()
        self.hist_tau0_spin.setRange(-10000.0, 100000.0)
        self.hist_tau0_spin.setDecimals(2)
        self.hist_tau0_spin.setSuffix(" ns")
        self.hist_tau0_spin.setValue(50.0)
        form.addRow("Hist τ₀シフト:", self.hist_tau0_spin)

        self.rebin_combo = QComboBox()
        for r in (1, 2, 4, 8, 16, 32):
            self.rebin_combo.addItem(f"{r}×", r)
        self.rebin_combo.currentIndexChanged.connect(self._rerender_current)
        form.addRow("表示リビン:", self.rebin_combo)
        lay.addWidget(f_frame)

        # CFD & Sync settings
        c_frame = QFrame()
        c_frame.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        cform = QFormLayout(c_frame)
        cform.setContentsMargins(8, 6, 8, 6)
        cform.setSpacing(5)

        self.cfd0_lvl_spin = QSpinBox()
        self.cfd0_lvl_spin.setRange(0, 800)
        self.cfd0_lvl_spin.setSuffix(" mV")
        self.cfd0_zx_spin = QSpinBox()
        self.cfd0_zx_spin.setRange(0, 20)
        self.cfd0_zx_spin.setSuffix(" mV")
        r0 = QHBoxLayout()
        r0.addWidget(self.cfd0_lvl_spin)
        r0.addWidget(QLabel("ZX:"))
        r0.addWidget(self.cfd0_zx_spin)
        cform.addRow("Ch0 CFD:", r0)

        self.cfd1_lvl_spin = QSpinBox()
        self.cfd1_lvl_spin.setRange(0, 800)
        self.cfd1_lvl_spin.setSuffix(" mV")
        self.cfd1_zx_spin = QSpinBox()
        self.cfd1_zx_spin.setRange(0, 20)
        self.cfd1_zx_spin.setSuffix(" mV")
        r1 = QHBoxLayout()
        r1.addWidget(self.cfd1_lvl_spin)
        r1.addWidget(QLabel("ZX:"))
        r1.addWidget(self.cfd1_zx_spin)
        cform.addRow("Ch1 CFD:", r1)

        self.sync_div_combo = QComboBox()
        for d in (1, 2, 4, 8):
            self.sync_div_combo.addItem(f"÷{d}", d)
        cform.addRow("Sync Div:", self.sync_div_combo)

        self.sync_off_spin = QSpinBox()
        self.sync_off_spin.setRange(-99999, 99999)
        self.sync_off_spin.setSingleStep(100)
        self.sync_off_spin.setSuffix(" ps")
        cform.addRow("Sync Offset:", self.sync_off_spin)

        self.btn_apply_hw = QPushButton("ハードウェア設定を適用")
        self.btn_apply_hw.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.btn_apply_hw.clicked.connect(lambda: self.apply_settings_requested.emit(self.read_settings()))
        cform.addRow(self.btn_apply_hw)
        lay.addWidget(c_frame)

        # Display & fitting
        d_frame = QFrame()
        d_frame.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        dform = QFormLayout(d_frame)
        dform.setContentsMargins(8, 6, 8, 6)
        dform.setSpacing(5)

        self.yaxis_combo = QComboBox()
        self.yaxis_combo.addItem("正規化 g(2)(τ)", "g2")
        self.yaxis_combo.addItem("生カウント数 (Counts)", "counts")
        self.yaxis_combo.currentIndexChanged.connect(self._rerender_current)
        dform.addRow("Y軸表示:", self.yaxis_combo)

        self.norm_combo = QComboBox()
        self.norm_combo.addItem("理論式 R₀·R₁·Δt·T", "theory")
        self.norm_combo.addItem("遠方ベースライン", "baseline")
        self.norm_combo.currentIndexChanged.connect(self._rerender_current)
        dform.addRow("正規化:", self.norm_combo)

        self.log_y_chk = QCheckBox("対数 Y 軸 (Log)")
        self.log_y_chk.toggled.connect(self._rerender_current)
        dform.addRow(self.log_y_chk)

        self.fit_chk = QCheckBox("自動フィッティング (g(2) / τ)")
        self.fit_chk.setChecked(True)
        self.fit_chk.toggled.connect(self._rerender_current)
        dform.addRow(self.fit_chk)

        self.fit_span_spin = QDoubleSpinBox()
        self.fit_span_spin.setRange(0.0, 20000.0)
        self.fit_span_spin.setDecimals(0)
        self.fit_span_spin.setSuffix(" ns (0=全域)")
        self.fit_span_spin.setValue(0.0)
        self.fit_span_spin.valueChanged.connect(self._rerender_current)
        dform.addRow("フィット範囲:", self.fit_span_spin)
        lay.addWidget(d_frame)

        lay.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _build_plot_area(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        tb = QHBoxLayout()
        self.lbl_plot_title = QLabel("光子相関 g(2)(τ) / 蛍光寿命ヒストグラム")
        self.lbl_plot_title.setStyleSheet("color: #58a6ff; font-weight: bold; font-size: 12px;")
        tb.addWidget(self.lbl_plot_title)
        tb.addStretch(1)

        self.lbl_cursor = QLabel("カーソル: —")
        self.lbl_cursor.setStyleSheet("color: #8b949e; font-size: 11px;")
        tb.addWidget(self.lbl_cursor)

        for label, span in (("全体", None), ("±50 ns", 50.0), ("±200 ns", 200.0), ("±1 µs", 1000.0)):
            b = QPushButton(label)
            b.setStyleSheet("padding: 3px 7px; font-size: 10px;")
            b.clicked.connect(lambda _c=False, s=span: self._set_zoom_span(s))
            tb.addWidget(b)
        lay.addLayout(tb)

        self.figure = Figure(figsize=(6.5, 3.8), dpi=100, facecolor=self.BG_FIG)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        self._init_axes()
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        lay.addWidget(self.canvas, stretch=1)

        # Bottom 6 metric tiles
        m_row = QHBoxLayout()
        m_row.setSpacing(6)
        self.tiles = [_MetricCard(t) for t in ("g(2)(0)", "相関時間 τ_c", "中心遅延 τ₀", "フィット R²", "総カウント", "実効Δt")]
        for tile in self.tiles:
            m_row.addWidget(tile, stretch=1)
        lay.addLayout(m_row)

        return panel

    def _init_axes(self) -> None:
        ax = self.ax
        ax.set_facecolor(self.BG_AX)
        ax.tick_params(colors=self.FG_TEXT, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.grid(True, color=self.GRID_COLOR, linestyle=":", linewidth=0.7, alpha=0.75)
        ax.set_xlabel("Delay τ (ns)", color=self.FG_TEXT, fontsize=10)
        ax.set_ylabel("g(2)(τ)", color=self.FG_TEXT, fontsize=10)
        self._line_g1 = ax.axhline(1.0, color="#6e7681", linestyle="--", linewidth=1.0, zorder=1)
        self._line_t0 = ax.axvline(0.0, color="#484f58", linestyle=":", linewidth=0.9, zorder=1)
        (self._data_line,) = ax.plot([], [], color="#38bdf8", linewidth=1.5, label="実測データ", zorder=3)
        (self._fit_line,) = ax.plot([], [], color="#f59e0b", linewidth=2.0, linestyle="--", label="フィット", zorder=4)
        self._fit_line.set_visible(False)
        self.figure.tight_layout()

    def _load_initial_config(self, cfg: PicoHarpConfig) -> None:
        mode = "g2_t2" if str(cfg.acquisition_mode).lower() == "t2" else "g2_hist"
        idx = self.mode_combo.findData(mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.window_spin.setValue(min(20000.0, max(20.0, float(cfg.t2_window_ns))))
        self.cfd0_lvl_spin.setValue(int(cfg.ch0_cfd_level_mv))
        self.cfd0_zx_spin.setValue(int(cfg.ch0_cfd_zero_mv))
        self.cfd1_lvl_spin.setValue(int(cfg.ch1_cfd_level_mv))
        self.cfd1_zx_spin.setValue(int(cfg.ch1_cfd_zero_mv))
        self.hist_offset_spin.setValue(int(getattr(cfg, "hist_offset_ns", 0)))
        self.hist_tau0_spin.setValue(float(cfg.ch1_offset_ps) / 1000.0)
        self.sync_off_spin.setValue(int(getattr(cfg, "sync_offset_ps", 0)))
        sdiv_idx = self.sync_div_combo.findData(int(getattr(cfg, "lifetime_sync_divider", 1)))
        if sdiv_idx >= 0:
            self.sync_div_combo.setCurrentIndex(sdiv_idx)
        self._on_mode_changed()

    def _apply_lifetime_preset(self, binning: int, acq_s: float) -> None:
        lt_idx = self.mode_combo.findData("lifetime")
        if lt_idx >= 0:
            self.mode_combo.setCurrentIndex(lt_idx)
        self.hist_bin_combo.setCurrentIndex(max(0, min(7, binning)))
        self.acq_time_spin.setValue(acq_s)
        self.log_y_chk.setChecked(True)

    def _on_mode_changed(self) -> None:
        mode = str(self.mode_combo.currentData())
        is_t2 = mode == "g2_t2"
        is_lt = mode == "lifetime"
        self.preset_container.setEnabled(is_lt)
        self.window_spin.setEnabled(is_t2)
        self.t2_bin_combo.setEnabled(is_t2)
        self.hist_bin_combo.setEnabled(not is_t2)
        self.hist_offset_spin.setEnabled(not is_t2)
        self.hist_tau0_spin.setEnabled(mode == "g2_hist")
        self.sync_div_combo.setEnabled(is_lt)
        if not is_lt:
            self.sync_div_combo.setCurrentIndex(0)
        self.yaxis_combo.setEnabled(not is_lt)
        self.norm_combo.setEnabled(not is_lt)
        if is_lt:
            self.log_y_chk.blockSignals(True)
            self.log_y_chk.setChecked(True)
            self.log_y_chk.blockSignals(False)
        else:
            self.log_y_chk.blockSignals(True)
            self.log_y_chk.setChecked(False)
            self.log_y_chk.blockSignals(False)
        self._manual_xlim = None
        self._rerender_current()

    def read_settings(self) -> LivePicoHarpSettings:
        return LivePicoHarpSettings(
            live_mode=str(self.mode_combo.currentData()),
            acq_time_ms=int(round(self.acq_time_spin.value() * 1000.0)),
            binning=int(self.hist_bin_combo.currentData()),
            hist_offset_ns=int(self.hist_offset_spin.value()),
            hist_tau0_ns=float(self.hist_tau0_spin.value()),
            sync_divider=int(self.sync_div_combo.currentData()),
            sync_offset_ps=int(self.sync_off_spin.value()),
            cfd0_level_mv=int(self.cfd0_lvl_spin.value()),
            cfd0_zero_mv=int(self.cfd0_zx_spin.value()),
            cfd1_level_mv=int(self.cfd1_lvl_spin.value()),
            cfd1_zero_mv=int(self.cfd1_zx_spin.value()),
            corr_window_ns=float(self.window_spin.value()),
            corr_bin_ps=float(self.t2_bin_combo.currentData()),
        ).clamped()

    def use_baseline_norm(self) -> bool:
        return str(self.norm_combo.currentData()) == "baseline"

    def set_device_badge(self, info: dict) -> None:
        if not info or not info.get("connected"):
            self.lbl_device.setText("● 未接続")
            self.lbl_device.setStyleSheet(
                "color: #8b949e; background-color: #161b22; border: 1px solid #30363d; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
            )
            return
        if info.get("simulation"):
            self.lbl_device.setText("● PicoHarp 300 (仮想)")
            self.lbl_device.setStyleSheet(
                "color: #79c0ff; background-color: #0c2d6b; border: 1px solid #1f6feb; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
            )
        else:
            sn = info.get("serial") or "?"
            self.lbl_device.setText(f"● 実機 PH300 (S/N {sn})")
            self.lbl_device.setStyleSheet(
                "color: #7ee787; background-color: #0d3a1f; border: 1px solid #2ea043; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold;"
            )

    def set_workflow_busy(self, busy: bool) -> None:
        self.btn_start.setEnabled((not busy) and (not self._running))
        self.btn_apply_hw.setEnabled((not busy) and (not self._running))
        self.mode_combo.setEnabled((not busy) and (not self._running))

    def _on_start_clicked(self) -> None:
        self._offline_snapshot = None
        self._offline_source_name = ""
        self.banner_lbl.setVisible(False)
        self._manual_xlim = None
        self.start_requested.emit(self.read_settings())

    def _on_clear_clicked(self) -> None:
        self._offline_snapshot = None
        self._offline_source_name = ""
        self._last_snapshot = None
        self._last_g2_fit = None
        self._last_lt_stats = None
        self._last_plot_x = np.empty(0, dtype=np.float64)
        self._last_plot_counts = np.empty(0, dtype=np.float64)
        self._last_plot_g2 = np.empty(0, dtype=np.float64)
        self.banner_lbl.setVisible(False)
        self._data_line.set_data([], [])
        self._fit_line.set_data([], [])
        self._fit_line.set_visible(False)
        for tile in self.tiles:
            tile.lbl_value.setText("—")
        self.canvas.draw_idle()
        self.clear_requested.emit()

    def update_live_snapshot(self, snap: LivePicoHarpSnapshot) -> None:
        if self._offline_snapshot is not None and not snap.running:
            return
        self._last_snapshot = snap
        self._running = bool(snap.running)
        self.btn_start.setEnabled(not snap.running)
        self.btn_stop.setEnabled(snap.running)
        self.mode_combo.setEnabled(not snap.running)
        self.btn_apply_hw.setEnabled(not snap.running)

        self.lbl_ch0.setText(_format_rate(snap.ch0_rate_hz))
        self.lbl_ch1.setText(_format_rate(snap.ch1_rate_hz))
        self.lbl_progress.setText(f"経過: {snap.elapsed_s:.1f} / {snap.target_s:.1f} s")

        if snap.fifo_full:
            self.lbl_pileup.setText("⚠ FIFO フル!")
            self.lbl_pileup.setStyleSheet("color: #f85149; font-weight: bold; font-size: 11px; border: none;")
        elif snap.live_mode == "lifetime" and snap.ch0_rate_hz > 0:
            ratio = 100.0 * float(snap.ch1_rate_hz) / float(snap.ch0_rate_hz)
            if ratio <= 5.0:
                self.lbl_pileup.setText(f"✓ 信号良好 ({ratio:.2f}%)")
                self.lbl_pileup.setStyleSheet("color: #3fb950; font-weight: bold; font-size: 11px; border: none;")
            else:
                self.lbl_pileup.setText(f"⚠ パイルアップ注意 ({ratio:.1f}%)")
                self.lbl_pileup.setStyleSheet("color: #f0b72f; font-weight: bold; font-size: 11px; border: none;")
        elif snap.running:
            self.lbl_pileup.setText(f"測定中 ({snap.live_mode})")
            self.lbl_pileup.setStyleSheet("color: #3fb950; font-weight: bold; font-size: 11px; border: none;")
        else:
            self.lbl_pileup.setText("待機中")
            self.lbl_pileup.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")

        if snap.warnings:
            self.banner_lbl.setText(" / ".join(snap.warnings))
            self.banner_lbl.setVisible(True)

        self._render_tick += 1
        run_fit = (self._render_tick % 4 == 0) or (not snap.running)
        self._render_snapshot(snap, run_fit=run_fit)

    def _rerender_current(self) -> None:
        snap = self._offline_snapshot if self._offline_snapshot is not None else self._last_snapshot
        if snap is not None:
            self._render_snapshot(snap, run_fit=True)

    def _render_snapshot(self, snap: LivePicoHarpSnapshot, run_fit: bool = True) -> None:
        x = np.asarray(snap.x_ns, dtype=np.float64)
        counts = np.asarray(snap.counts, dtype=np.float64)
        if x.size == 0 or counts.size == 0:
            return

        rebin_f = int(self.rebin_combo.currentData() or 1)
        eff_bin_ps = snap.bin_width_ps * rebin_f
        is_lt = snap.live_mode == "lifetime"

        if rebin_f > 1 and counts.size >= rebin_f:
            x, counts = rebin_histogram(x, counts, rebin_f)
            if not is_lt:
                if self.use_baseline_norm() or snap.g2.size != snap.counts.size:
                    g2 = normalize_by_baseline(counts)
                else:
                    n_out = snap.g2.size // rebin_f
                    g2 = snap.g2[: n_out * rebin_f].reshape(n_out, rebin_f).mean(axis=1)
            else:
                g2 = np.empty(0, dtype=np.float64)
        else:
            if not is_lt:
                g2 = normalize_by_baseline(counts) if self.use_baseline_norm() else np.asarray(snap.g2, dtype=np.float64)
                if g2.size != counts.size:
                    g2 = normalize_by_baseline(counts)
            else:
                g2 = np.empty(0, dtype=np.float64)

        # Trim empty wings of 65536-bin hardware histograms
        if snap.live_mode in ("lifetime", "g2_hist") and counts.size > 4096:
            nz = np.flatnonzero(counts > 0)
            if nz.size > 0:
                lo = max(0, int(nz[0]) - 200)
                hi = min(counts.size, int(nz[-1]) + 250)
                x = x[lo:hi]
                counts = counts[lo:hi]
                if g2.size == snap.counts.size or g2.size >= hi:
                    g2 = g2[lo:hi]

        self._last_plot_x = x
        self._last_plot_counts = counts
        self._last_plot_g2 = g2

        ax = self.ax
        use_log = self.log_y_chk.isChecked()
        show_g2 = (not is_lt) and (str(self.yaxis_combo.currentData()) == "g2")

        y_plot = g2 if show_g2 else counts
        if use_log:
            y_draw = np.where(y_plot > 0.0, y_plot, np.nan)
        else:
            y_draw = y_plot

        self._data_line.set_data(x, y_draw)
        self._line_g1.set_visible(show_g2 and not use_log)
        self._line_t0.set_visible(not is_lt)

        ax.set_xlabel("Time (ns)" if is_lt else "Delay τ (ns)", color=self.FG_TEXT, fontsize=10)
        ax.set_ylabel("Counts" if (is_lt or not show_g2) else "g(2)(τ)", color=self.FG_TEXT, fontsize=10)
        ax.set_yscale("log" if use_log else "linear")

        span_roi = float(self.fit_span_spin.value())
        if is_lt:
            if self.fit_chk.isChecked() and run_fit and float(np.sum(counts)) >= 20.0:
                self._last_lt_stats = analyze_lifetime_histogram(x, counts, do_fit=True)
            elif not self.fit_chk.isChecked():
                self._last_lt_stats = analyze_lifetime_histogram(x, counts, do_fit=False)
            st = self._last_lt_stats
            if st is not None and self.fit_chk.isChecked() and st.fit_time_ns is not None and st.fit_counts is not None:
                fy = np.where(st.fit_counts > 0.0, st.fit_counts, np.nan) if use_log else st.fit_counts
                self._fit_line.set_data(st.fit_time_ns, fy)
                self._fit_line.set_visible(True)
            else:
                self._fit_line.set_data([], [])
                self._fit_line.set_visible(False)

            tau_txt = f"{st.tau_ns:.3f} ns" if (st and st.tau_ns is not None) else "—"
            fwhm_txt = f"{st.fwhm_ps:.0f} ps" if (st and st.fwhm_ps is not None) else "—"
            pk_t = f"{st.peak_time_ns:.2f} ns" if st else "—"
            pk_c = f"{int(round(st.peak_counts)):,}" if st else "—"
            tot_c = f"{st.total_counts:,}" if st else "0"
            r2_txt = f"{st.r_squared:.4f}" if (st and st.r_squared is not None) else "—"
            self.tiles[0].set_metric("蛍光寿命 τ", tau_txt, "#3fb950" if (st and st.tau_ns) else "#f0f6fc")
            self.tiles[1].set_metric("FWHM", fwhm_txt)
            self.tiles[2].set_metric("ピーク位置", pk_t)
            self.tiles[3].set_metric("ピーク値", pk_c)
            self.tiles[4].set_metric("総カウント", tot_c)
            self.tiles[5].set_metric("フィット R²", r2_txt)
        else:
            if self.fit_chk.isChecked() and run_fit and float(np.sum(counts)) >= 30.0:
                tmin = -span_roi if span_roi > 0.0 else None
                tmax = span_roi if span_roi > 0.0 else None
                self._last_g2_fit = fit_antibunching(x, g2, tau_min_ns=tmin, tau_max_ns=tmax)
            fit = self._last_g2_fit if self.fit_chk.isChecked() else None
            if fit is not None and show_g2:
                fy = np.where(fit.g2_fit > 0.0, fit.g2_fit, np.nan) if use_log else fit.g2_fit
                self._fit_line.set_data(fit.tau_fit_ns, fy)
                self._fit_line.set_visible(True)
                g0_col = "#3fb950" if fit.g2_zero < 0.5 else "#f0b72f"
                self.tiles[0].set_metric("g(2)(0)", f"{fit.g2_zero:.3f}", g0_col)
                self.tiles[1].set_metric("相関時間 τ_c", f"{fit.tau_c_ns:.2f} ns")
                self.tiles[2].set_metric("中心遅延 τ₀", f"{fit.tau0_ns:+.2f} ns")
                self.tiles[3].set_metric("フィット R²", f"{fit.r_squared:.3f}")
            else:
                self._fit_line.set_data([], [])
                self._fit_line.set_visible(False)
                self.tiles[0].set_metric("g(2)(0)", "—")
                self.tiles[1].set_metric("相関時間 τ_c", "—")
                self.tiles[2].set_metric("中心遅延 τ₀", "—")
                self.tiles[3].set_metric("フィット R²", "—")

            bin_txt = f"{eff_bin_ps / 1000.0:.2f} ns" if eff_bin_ps >= 1000.0 else f"{eff_bin_ps:.0f} ps"
            self.tiles[4].set_metric("総コインシデンス", f"{snap.total_counts:,}")
            self.tiles[5].set_metric("実効Δt", bin_txt)

        if self._manual_xlim is not None:
            ax.set_xlim(*self._manual_xlim)
        elif x.size >= 2:
            x0, x1 = float(np.min(x)), float(np.max(x))
            if x1 <= x0:
                x0, x1 = x0 - 1.0, x1 + 1.0
            ax.set_xlim(x0, x1)

        finite_y = y_plot[np.isfinite(y_plot)]
        if use_log:
            pos = finite_y[finite_y > 0.0]
            if pos.size > 0:
                ax.set_ylim(max(0.5, float(np.min(pos)) * 0.7), float(np.max(pos)) * 1.6)
        else:
            if finite_y.size > 0:
                ymin = min(0.0, float(np.min(finite_y)) * 1.1)
                ymax = max(1.35 if show_g2 else 10.0, float(np.max(finite_y)) * 1.15)
                ax.set_ylim(ymin, ymax)

        self.canvas.draw_idle()

    def _set_zoom_span(self, half_ns: Optional[float]) -> None:
        if half_ns is None:
            self._manual_xlim = None
        else:
            self._manual_xlim = (-float(half_ns), float(half_ns))
        self._rerender_current()

    def _on_mouse_move(self, event) -> None:
        if event.inaxes is self.ax and event.xdata is not None and event.ydata is not None:
            self.lbl_cursor.setText(f"x = {event.xdata:+.2f} ns, y = {event.ydata:.3f}")

    def load_offline_file(self, filepath: str | Path) -> None:
        """Load PicoQuant .ptu (T2) or .phu (Histogram) for offline g^(2) or lifetime analysis."""
        self.stop_requested.emit()
        path = Path(filepath)
        ext = path.suffix.lower()
        try:
            if ext == ".ptu":
                ptu = load_ptu_t2(path)
                corr = correlate_ptu_t2(
                    ptu,
                    window_ns=float(self.window_spin.value()),
                    bin_width_ps=float(self.t2_bin_combo.currentData()),
                )
                tau_ns, counts, g2 = corr.get_g2(use_baseline=self.use_baseline_norm())
                dur = corr.duration_s if corr.duration_s > 0 else ptu.acq_time_s
                r0 = int(corr.n_ch0 / dur) if dur > 0 else 0
                r1 = int(corr.n_ch1 / dur) if dur > 0 else 0
                snap = LivePicoHarpSnapshot(
                    running=False,
                    live_mode="g2_t2",
                    elapsed_s=dur,
                    target_s=dur,
                    ch0_rate_hz=r0,
                    ch1_rate_hz=r1,
                    x_ns=tau_ns,
                    counts=counts,
                    g2=g2,
                    bin_width_ps=corr.bin_width_ps,
                    total_counts=int(corr.total_pairs),
                )
                idx = self.mode_combo.findData("g2_t2")
                if idx >= 0:
                    self.mode_combo.blockSignals(True)
                    self.mode_combo.setCurrentIndex(idx)
                    self.mode_combo.blockSignals(False)
                self._offline_snapshot = snap
                self._offline_source_name = path.name
                self.lbl_ch0.setText(_format_rate(r0))
                self.lbl_ch1.setText(_format_rate(r1))
                self.lbl_progress.setText(f"PTU: {ptu.num_records:,} rec ({dur:.2f} s)")
                self.banner_lbl.setText(
                    f"オフライン解析中: {path.name} (PicoHarp T2, Ch0={corr.n_ch0:,}, Ch1={corr.n_ch1:,})"
                )
                self.banner_lbl.setVisible(True)
                self._manual_xlim = None
                self._render_snapshot(snap, run_fit=True)
            elif ext == ".phu":
                curves = load_phu(path)
                c0 = curves[0]
                cur_mode = str(self.mode_combo.currentData())
                is_lt = cur_mode == "lifetime"
                counts = c0.counts.astype(np.float64)
                if is_lt:
                    snap = LivePicoHarpSnapshot(
                        running=False,
                        live_mode="lifetime",
                        elapsed_s=c0.acq_time_s,
                        target_s=c0.acq_time_s,
                        ch0_rate_hz=0,
                        ch1_rate_hz=0,
                        x_ns=c0.time_ns,
                        counts=counts,
                        g2=np.empty(0, dtype=np.float64),
                        bin_width_ps=c0.resolution_ps,
                        total_counts=int(np.sum(c0.counts)),
                    )
                else:
                    tau_ns = c0.time_ns - float(self.hist_tau0_spin.value())
                    snap = LivePicoHarpSnapshot(
                        running=False,
                        live_mode="g2_hist",
                        elapsed_s=c0.acq_time_s,
                        target_s=c0.acq_time_s,
                        ch0_rate_hz=0,
                        ch1_rate_hz=0,
                        x_ns=tau_ns,
                        counts=counts,
                        g2=normalize_by_baseline(counts),
                        bin_width_ps=c0.resolution_ps,
                        total_counts=int(np.sum(c0.counts)),
                    )
                self._offline_snapshot = snap
                self._offline_source_name = path.name
                self.lbl_progress.setText(f"PHU: {c0.name} ({c0.resolution_ps:.0f} ps)")
                self.banner_lbl.setText(
                    f"オフライン解析中: {path.name} (PHU, 分解能 {c0.resolution_ps:.0f} ps, 総カウント {int(np.sum(c0.counts)):,})"
                )
                self.banner_lbl.setVisible(True)
                self._manual_xlim = None
                self._render_snapshot(snap, run_fit=True)
            else:
                raise ValueError(f"未対応の拡張子です ({ext})。.ptu または .phu を選択してください。")
        except Exception as exc:
            QMessageBox.warning(self, "ファイル読込エラー", str(exc))

    def _open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "PicoQuant データファイル (.ptu / .phu) を開く",
            "",
            "PicoQuant (*.ptu *.phu);;PTU TTTR (*.ptu);;PHU Histogram (*.phu);;All Files (*.*)",
        )
        if path:
            self.load_offline_file(path)

    def _export_csv_dialog(self) -> None:
        if self._last_plot_x.size == 0:
            QMessageBox.information(self, "CSV保存", "保存するデータがありません。")
            return
        snap = self._offline_snapshot or self._last_snapshot
        is_lt = snap is not None and snap.live_mode == "lifetime"
        default_name = "tcspc_lifetime.csv" if is_lt else "g2_correlation.csv"
        path, _ = QFileDialog.getSaveFileName(self, "CSV 保存", default_name, "CSV (*.csv)")
        if not path:
            return
        meta = {"source": self._offline_source_name or "PicoHarp 300"}
        if is_lt:
            if self._last_lt_stats is not None:
                if self._last_lt_stats.tau_ns is not None:
                    meta["tau_ns"] = f"{self._last_lt_stats.tau_ns:.4f}"
                if self._last_lt_stats.fwhm_ps is not None:
                    meta["fwhm_ps"] = f"{self._last_lt_stats.fwhm_ps:.1f}"
            export_histogram_csv(path, self._last_plot_x, self._last_plot_counts, metadata=meta)
        else:
            if self._last_g2_fit is not None:
                meta["g2_zero"] = f"{self._last_g2_fit.g2_zero:.4f}"
                meta["tau_c_ns"] = f"{self._last_g2_fit.tau_c_ns:.3f}"
                meta["tau0_ns"] = f"{self._last_g2_fit.tau0_ns:.3f}"
                meta["r_squared"] = f"{self._last_g2_fit.r_squared:.4f}"
            export_g2_csv(path, self._last_plot_x, self._last_plot_counts, self._last_plot_g2, metadata=meta)

    def _export_png_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "グラフ画像を PNG 保存", "picoquant_plot.png", "PNG (*.png)")
        if path:
            self.figure.savefig(path, dpi=150, facecolor=self.BG_FIG)
