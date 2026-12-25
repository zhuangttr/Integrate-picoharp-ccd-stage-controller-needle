from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.config import AppConfig
from src.gui.dispenser_panel import DispenserPanel
from src.gui.stage_jog_panel import StageJogPanel
from src.models import CalibrationModel, ScatterSpot, SpotStatus
from src.vision.scatter_stitcher import ScatterStitcher

_STATUS_JP: dict[SpotStatus, str] = {
    SpotStatus.SINGLE_PHOTON: "★ 単一光子",
    SpotStatus.MULTI_PHOTON: "多光子",
    SpotStatus.LOW_SIGNAL: "信号微弱",
    SpotStatus.SKIPPED: "未確定",
    SpotStatus.DETECTED: "候補検出",
    SpotStatus.ALIGNING: "自動調心中",
    SpotStatus.SCREENING: "g(2)測定中",
    SpotStatus.ERROR: "エラー",
}


class ControlPanel(QWidget):
    """Tabbed Japanese control panel with always-visible E-STOP, workflow actions, measurement & hardware tabs."""

    run_full_clicked = Signal()
    run_dispense_clicked = Signal()
    run_scatter_clicked = Signal()
    run_search_clicked = Signal()
    calibrate_clicked = Signal()
    auto_calibrate_clicked = Signal()
    set_corner_a_clicked = Signal()
    set_corner_b_clicked = Signal()
    jog_requested = Signal(float, float)
    move_abs_requested = Signal(float, float)
    home_requested = Signal()
    refresh_pos_requested = Signal()
    disp_refresh_requested = Signal()
    disp_z_jog_requested = Signal(float)
    disp_z_abs_requested = Signal(float)
    disp_retract_org_requested = Signal()
    disp_set_zero_requested = Signal()
    disp_test_requested = Signal(float, int, int)
    move_to_spot_clicked = Signal(int)
    prev_spot_clicked = Signal()
    next_spot_clicked = Signal()
    export_spots_clicked = Signal()
    spot_row_selected = Signal(int)
    estop_clicked = Signal()
    estop_reset_clicked = Signal()
    reconnect_clicked = Signal()
    diagnose_clicked = Signal()
    save_config_clicked = Signal()
    mode_changed = Signal(bool, str)
    exposure_setting_changed = Signal(float)

    @staticmethod
    def all_devices_sim(config: AppConfig) -> bool:
        return all(
            (
                config.stage.simulation,
                config.dispenser.simulation or (not config.dispenser.enabled),
                config.camera.simulation,
                config.picoharp.simulation,
                config.counter.simulation or (not config.counter.enabled),
            )
        )

    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._config = config
        self._spots: list[ScatterSpot] = []
        self._limit_edited: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 常時表示: 緊急停止 + 停止解除ボタン
        estop_row = QHBoxLayout()
        estop_row.setSpacing(6)
        self.estop_btn = QPushButton("緊急停止 (E-STOP)")
        self.estop_btn.setMinimumHeight(46)
        self.estop_btn.setToolTip("全ステージ・ディスペンサー・測定を即座に緊急停止します。")
        self.estop_btn.setStyleSheet(
            "QPushButton { background-color: #d50000; color: #ffffff; font-size: 14px; font-weight: bold; "
            "border: 2px solid #ff8a80; border-radius: 6px; }"
            "QPushButton:hover { background-color: #ff1744; }"
        )
        self.estop_btn.clicked.connect(self.estop_clicked.emit)

        self.estop_reset_btn = QPushButton("停止解除")
        self.estop_reset_btn.setMinimumHeight(46)
        self.estop_reset_btn.setMaximumWidth(86)
        self.estop_reset_btn.setEnabled(False)
        self.estop_reset_btn.setToolTip("安全を確認した後、緊急停止ラッチを解除して再操作を可能にします。")
        self.estop_reset_btn.setStyleSheet(
            "QPushButton { background-color: #30363d; color: #f0f6fc; font-weight: bold; "
            "border: 1px solid #6e7681; border-radius: 6px; }"
            "QPushButton:enabled { background-color: #9e6a03; border-color: #d29922; }"
            "QPushButton:enabled:hover { background-color: #bb8009; }"
        )
        self.estop_reset_btn.clicked.connect(self.estop_reset_clicked.emit)

        estop_row.addWidget(self.estop_btn, stretch=3)
        estop_row.addWidget(self.estop_reset_btn, stretch=1)
        root.addLayout(estop_row)

        # 4タブ構成（日常操作 / 手動ステージ / 測定・解析設定 / 機器接続）
        init_lim = max(
            abs(config.stage.x_min_um),
            abs(config.stage.x_max_um),
            abs(config.stage.y_min_um),
            abs(config.stage.y_max_um),
        )
        self.stage_jog_panel = StageJogPanel(limit_um=init_lim)
        self.stage_jog_panel.set_limits_xy(
            config.stage.x_min_um, config.stage.x_max_um, config.stage.y_min_um, config.stage.y_max_um
        )
        self.stage_jog_panel.jog_requested.connect(self.jog_requested.emit)
        self.stage_jog_panel.move_abs_requested.connect(self.move_abs_requested.emit)
        self.stage_jog_panel.home_requested.connect(self.home_requested.emit)
        self.stage_jog_panel.refresh_pos_requested.connect(self.refresh_pos_requested.emit)
        self.stage_jog_panel.set_corner_a_clicked.connect(self.set_corner_a_clicked.emit)
        self.stage_jog_panel.set_corner_b_clicked.connect(self.set_corner_b_clicked.emit)

        self.dispenser_panel = DispenserPanel(config)
        self.dispenser_panel.refresh_status_requested.connect(self.disp_refresh_requested.emit)
        self.dispenser_panel.z_jog_requested.connect(self.disp_z_jog_requested.emit)
        self.dispenser_panel.z_move_abs_requested.connect(self.disp_z_abs_requested.emit)
        self.dispenser_panel.retract_org_requested.connect(self.disp_retract_org_requested.emit)
        self.dispenser_panel.set_zero_requested.connect(self.disp_set_zero_requested.emit)
        self.dispenser_panel.dispense_test_requested.connect(self.disp_test_requested.emit)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_operation_tab(config), "操作")
        self.tabs.addTab(self.stage_jog_panel, "XY手動")
        self.tabs.addTab(self.dispenser_panel, "Z・塗布")
        self.tabs.addTab(self._build_measurement_tab(config), "測定設定")
        self.tabs.addTab(self._build_connection_tab(config), "機器接続")
        root.addWidget(self.tabs, stretch=1)

    def _build_operation_tab(self, config: AppConfig) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        # クイック設定
        quick_group = QGroupBox("実行オプション")
        quick_layout = QVBoxLayout(quick_group)
        quick_layout.setSpacing(4)

        self.sim_checkbox = QCheckBox("一括シミュレーションモード（全機器を仮想動作）")
        self.sim_checkbox.setChecked(self.all_devices_sim(config))
        self.sim_checkbox.setToolTip("OFF にすると「接続・機器」タブで選択した実機へ接続します（個別切替も可能）。")
        self.sim_checkbox.toggled.connect(self._on_master_sim_toggled)
        quick_layout.addWidget(self.sim_checkbox)

        self.dispense_checkbox = QCheckBox("Step 1: ニードル自動塗布を含める")
        self.dispense_checkbox.setChecked(config.workflow.enable_dispense_step)
        quick_layout.addWidget(self.dispense_checkbox)

        self.pause_checkbox = QCheckBox("レーザー切替時に確認ダイアログで一時停止")
        self.pause_checkbox.setChecked(config.workflow.pause_for_red_laser)
        quick_layout.addWidget(self.pause_checkbox)

        self.auto_cal_before_scan_chk = QCheckBox("未校正ならスキャン前に1視野 A を輝点移動から自動計測")
        self.auto_cal_before_scan_chk.setChecked(bool(getattr(config.workflow, "auto_calibrate_before_scan", False)))
        quick_layout.addWidget(self.auto_cal_before_scan_chk)

        self.fiber_band_chk = QCheckBox("横ファイバー帯のみ検出（高速・背景ゴミ除去）")
        self.fiber_band_chk.setChecked(bool(getattr(config.workflow, "fiber_band_only", False)))
        self.fiber_band_chk.setToolTip(
            "横方向に伸びるナノファイバー周辺帯だけを切り出して輝点検出します（処理高速＋背景ゴミ除外）。"
        )
        quick_layout.addWidget(self.fiber_band_chk)

        scan_mode_row = QHBoxLayout()
        self.scan_mode_combo = QComboBox()
        self.scan_mode_combo.addItem("自動フルスキャン (上限・下限 B/A)", "auto_full_x")
        self.scan_mode_combo.addItem("枚数指定 (1画面ずつ隣へ)", "tile_grid")
        self.scan_mode_combo.addItem("座標範囲 (X/Y µm)", "bounds")
        sm_idx = self.scan_mode_combo.findData(str(getattr(config.workflow, "scan_mode", "bounds")).lower())
        if sm_idx >= 0:
            self.scan_mode_combo.setCurrentIndex(sm_idx)
        self.scan_mode_combo.currentIndexChanged.connect(lambda _i: self._update_scan_mode_ui())

        self.tiles_x_spin = QSpinBox()
        self.tiles_x_spin.setRange(1, 20)
        self.tiles_x_spin.setPrefix("横")
        self.tiles_x_spin.setSuffix("枚")
        self.tiles_x_spin.setValue(int(getattr(config.workflow, "scan_tiles_x", 3)))
        self.tiles_x_spin.valueChanged.connect(lambda _v: self.refresh_tile_preview())

        self.tiles_y_spin = QSpinBox()
        self.tiles_y_spin.setRange(1, 20)
        self.tiles_y_spin.setPrefix("縦")
        self.tiles_y_spin.setSuffix("枚")
        self.tiles_y_spin.setValue(int(getattr(config.workflow, "scan_tiles_y", 1)))
        self.tiles_y_spin.valueChanged.connect(lambda _v: self.refresh_tile_preview())

        scan_mode_row.addWidget(self.scan_mode_combo, stretch=2)
        scan_mode_row.addWidget(self.tiles_x_spin, stretch=1)
        scan_mode_row.addWidget(self.tiles_y_spin, stretch=1)
        quick_layout.addLayout(scan_mode_row)

        self.anchor_widget = QWidget()
        anchor_row = QHBoxLayout(self.anchor_widget)
        anchor_row.setContentsMargins(0, 0, 0, 0)
        anchor_lbl = QLabel("展開方向:")
        anchor_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.scan_anchor_combo = QComboBox()
        self.scan_anchor_combo.addItem("現在地を中心に左右均等", "center")
        self.scan_anchor_combo.addItem("現在地から右側へ順次 (+)", "right")
        self.scan_anchor_combo.addItem("現在地から左側へ順次 (-)", "left")
        anc_idx = self.scan_anchor_combo.findData(str(getattr(config.workflow, "scan_anchor", "center")).lower())
        if anc_idx >= 0:
            self.scan_anchor_combo.setCurrentIndex(anc_idx)
        self.scan_anchor_combo.currentIndexChanged.connect(lambda _i: self.refresh_tile_preview())
        anchor_row.addWidget(anchor_lbl)
        anchor_row.addWidget(self.scan_anchor_combo, stretch=1)
        quick_layout.addWidget(self.anchor_widget)

        # 座標指定スキャン範囲（座標範囲モード選択時に操作タブ内で直接編集可能）
        self.bounds_widget = QWidget()
        bounds_layout = QVBoxLayout(self.bounds_widget)
        bounds_layout.setContentsMargins(0, 2, 0, 0)
        bounds_layout.setSpacing(4)

        self.scan_xmin_spin = QDoubleSpinBox()
        self.scan_xmax_spin = QDoubleSpinBox()
        self.scan_ymin_spin = QDoubleSpinBox()
        self.scan_ymax_spin = QDoubleSpinBox()
        lim_x_min, lim_x_max = sorted((float(config.stage.x_min_um), float(config.stage.x_max_um)))
        lim_y_min, lim_y_max = sorted((float(config.stage.y_min_um), float(config.stage.y_max_um)))
        for sp, lo, hi, val in (
            (self.scan_xmin_spin, lim_x_min, lim_x_max, config.workflow.scan_x_min_um),
            (self.scan_xmax_spin, lim_x_min, lim_x_max, config.workflow.scan_x_max_um),
            (self.scan_ymin_spin, lim_y_min, lim_y_max, config.workflow.scan_y_min_um),
            (self.scan_ymax_spin, lim_y_min, lim_y_max, config.workflow.scan_y_max_um),
        ):
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(50.0)
            sp.setSuffix(" µm")
            sp.setValue(val)
            sp.valueChanged.connect(lambda _v: self.refresh_tile_preview())

        x_rng_row = QHBoxLayout()
        x_rng_row.setSpacing(4)
        x_rng_row.addWidget(QLabel("X:"))
        x_rng_row.addWidget(self.scan_xmin_spin, stretch=1)
        x_rng_row.addWidget(QLabel("〜"))
        x_rng_row.addWidget(self.scan_xmax_spin, stretch=1)
        bounds_layout.addLayout(x_rng_row)

        y_rng_row = QHBoxLayout()
        y_rng_row.setSpacing(4)
        y_rng_row.addWidget(QLabel("Y:"))
        y_rng_row.addWidget(self.scan_ymin_spin, stretch=1)
        y_rng_row.addWidget(QLabel("〜"))
        y_rng_row.addWidget(self.scan_ymax_spin, stretch=1)
        bounds_layout.addLayout(y_rng_row)

        corner_row = QHBoxLayout()
        corner_row.setSpacing(4)
        self.corner_a_btn = QPushButton("現在地→角A(始点)")
        self.corner_b_btn = QPushButton("現在地→角B(終点)")
        self.corner_a_btn.setToolTip("ステージをスキャンしたい領域の一方の角へ動かしてから押してください。")
        self.corner_b_btn.setToolTip("ステージを対角のもう一方の角へ動かしてから押してください。")
        self.corner_a_btn.clicked.connect(self.set_corner_a_clicked.emit)
        self.corner_b_btn.clicked.connect(self.set_corner_b_clicked.emit)
        corner_row.addWidget(self.corner_a_btn)
        corner_row.addWidget(self.corner_b_btn)
        bounds_layout.addLayout(corner_row)
        quick_layout.addWidget(self.bounds_widget)

        layout.addWidget(quick_group)

        # ワークフロー実行ボタン
        act_group = QGroupBox("4ステップ探索ワークフロー")
        act_layout = QVBoxLayout(act_group)
        act_layout.setSpacing(6)

        self.run_full_btn = QPushButton("▶ 全自動 4ステップ探索を実行")
        self.run_full_btn.setMinimumHeight(40)
        self.run_full_btn.setStyleSheet(
            "QPushButton { background-color: #238636; color: #ffffff; font-size: 13px; "
            "font-weight: bold; border-radius: 6px; border: 1px solid #3fb950; }"
            "QPushButton:hover { background-color: #2ea043; }"
        )
        self.run_full_btn.clicked.connect(self.run_full_clicked.emit)
        act_layout.addWidget(self.run_full_btn)

        row1 = QHBoxLayout()
        self.step1_btn = QPushButton("① 自動塗布")
        self.step2_btn = QPushButton("② パノラマ輝点認識")
        self.step1_btn.setToolTip("SC-210 と FC-401 で QD 溶液をグリッド塗布します。")
        self.step2_btn.setToolTip(
            "1視野 A とステージ上下限 B から必要枚数 (B/A) を自動算出し、1枚の広域実写画像を合成して全輝点座標を記録します。"
        )
        self.step2_btn.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.step1_btn.clicked.connect(self.run_dispense_clicked.emit)
        self.step2_btn.clicked.connect(self.run_scatter_clicked.emit)
        row1.addWidget(self.step1_btn)
        row1.addWidget(self.step2_btn)
        act_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.step34_btn = QPushButton("③④ 単一光子探索")
        self.auto_cal_btn = QPushButton("自動視野校正")
        self.cal_btn = QPushButton("手動校正")
        self.step34_btn.setToolTip("検出済みスポットを巡回し、50 nm 自動調心と g(2) 判定を実行します。")
        self.auto_cal_btn.setToolTip("現在位置から X/Y へ微小移動して 3 枚撮影し、実視野サイズ・µm/px・回転を自動計算します。")
        self.cal_btn.setToolTip("励起レーザー中心 (u, v) とアフィン行列を手動確認・編集します。")
        self.auto_cal_btn.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.step34_btn.clicked.connect(self.run_search_clicked.emit)
        self.auto_cal_btn.clicked.connect(self.auto_calibrate_clicked.emit)
        self.cal_btn.clicked.connect(self.calibrate_clicked.emit)
        row2.addWidget(self.step34_btn, stretch=2)
        row2.addWidget(self.auto_cal_btn, stretch=2)
        row2.addWidget(self.cal_btn, stretch=1)
        act_layout.addLayout(row2)

        self.tile_summary_op_label = QLabel("")
        self.tile_summary_op_label.setWordWrap(True)
        self.tile_summary_op_label.setStyleSheet("color: #79c0ff; font-size: 11px;")
        act_layout.addWidget(self.tile_summary_op_label)
        layout.addWidget(act_group)

        # 検出スポット一覧テーブル
        tbl_group = QGroupBox("検出スポット一覧（赤行 = 確定単一光子源）")
        tbl_layout = QVBoxLayout(tbl_group)
        tbl_layout.setSpacing(6)

        self.spots_table = QTableWidget(0, 5)
        self.spots_table.setMinimumHeight(140)
        self.spots_table.setHorizontalHeaderLabels(["ID", "判定", "X (µm)", "Y (µm)", "g(2)(0)"])
        self.spots_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.spots_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.spots_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.spots_table.verticalHeader().setVisible(False)
        self.spots_table.itemSelectionChanged.connect(self._on_table_selection)
        tbl_layout.addWidget(self.spots_table, stretch=1)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(4)
        self.prev_spot_btn = QPushButton("◀ 前")
        self.prev_spot_btn.setMaximumWidth(56)
        self.prev_spot_btn.setToolTip("前の輝点を選択します。")
        self.prev_spot_btn.clicked.connect(self.prev_spot_clicked.emit)

        self.move_btn = QPushButton("🎯 選択輝点へレーザー移動")
        self.move_btn.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.move_btn.setToolTip("テーブルまたはマップで選択した輝点へ励起レーザー光が当たるよう FC-401 を移動します。")
        self.move_btn.clicked.connect(self._on_move_clicked)

        self.next_spot_btn = QPushButton("次 ▶")
        self.next_spot_btn.setMaximumWidth(56)
        self.next_spot_btn.setToolTip("次の輝点を選択します。")
        self.next_spot_btn.clicked.connect(self.next_spot_clicked.emit)

        nav_row.addWidget(self.prev_spot_btn)
        nav_row.addWidget(self.move_btn, stretch=1)
        nav_row.addWidget(self.next_spot_btn)
        tbl_layout.addLayout(nav_row)

        btn_footer = QHBoxLayout()
        btn_footer.setSpacing(4)
        self.export_csv_btn = QPushButton("💾 座標CSV保存")
        self.export_csv_btn.setToolTip("検出した全輝点のステージ座標 (X, Y µm) を CSV ファイルへ保存します。")
        self.export_csv_btn.clicked.connect(self.export_spots_clicked.emit)

        self.save_cfg_btn = QPushButton("設定保存")
        self.save_cfg_btn.setMaximumWidth(86)
        self.save_cfg_btn.setToolTip("現在の設定・キャリブレーション結果を JSON ファイルに保存します。")
        self.save_cfg_btn.clicked.connect(self.save_config_clicked.emit)

        btn_footer.addWidget(self.export_csv_btn, stretch=2)
        btn_footer.addWidget(self.save_cfg_btn, stretch=1)
        tbl_layout.addLayout(btn_footer)

        layout.addWidget(tbl_group, stretch=1)
        scroll.setWidget(tab)
        return scroll

    def _build_measurement_tab(self, config: AppConfig) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(8)

        # PicoHarp 300 設定
        ph_group = QGroupBox("PicoHarp 300 光子相関設定")
        form = QFormLayout(ph_group)

        self.acq_mode_combo = QComboBox()
        self.acq_mode_combo.addItem("TTTR T2 (±τ 両側・推奨)", "t2")
        self.acq_mode_combo.addItem("Histogram (Start-Stop)", "histogram")
        acq_idx = self.acq_mode_combo.findData(str(getattr(config.picoharp, "acquisition_mode", "t2")).lower())
        if acq_idx >= 0:
            self.acq_mode_combo.setCurrentIndex(acq_idx)
        form.addRow("取得モード:", self.acq_mode_combo)

        self.t2_window_spin = QDoubleSpinBox()
        self.t2_window_spin.setRange(50.0, 5000.0)
        self.t2_window_spin.setSingleStep(100.0)
        self.t2_window_spin.setDecimals(0)
        self.t2_window_spin.setSuffix(" ns")
        self.t2_window_spin.setValue(float(getattr(config.picoharp, "t2_window_ns", 600.0)))
        form.addRow("T2 相関窓 (±):", self.t2_window_spin)

        self.t2_bin_spin = QDoubleSpinBox()
        self.t2_bin_spin.setRange(0.1, 10.0)
        self.t2_bin_spin.setSingleStep(0.5)
        self.t2_bin_spin.setDecimals(2)
        self.t2_bin_spin.setSuffix(" ns")
        self.t2_bin_spin.setValue(float(getattr(config.picoharp, "t2_bin_ns", 1.0)))
        form.addRow("T2 ビン幅:", self.t2_bin_spin)

        self.t2_offset_spin = QSpinBox()
        self.t2_offset_spin.setRange(-200000, 200000)
        self.t2_offset_spin.setSingleStep(500)
        self.t2_offset_spin.setSuffix(" ps")
        self.t2_offset_spin.setValue(int(getattr(config.picoharp, "t2_offset_ps", 0)))
        self.t2_offset_spin.setToolTip("T2 モードでの Ch1-Ch0 ケーブル遅延補正（通常は 0 ps）。")
        form.addRow("T2 遅延補正:", self.t2_offset_spin)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("CW (連続光励起)", "cw")
        self.mode_combo.addItem("Pulsed (パルス励起)", "pulsed")
        m_idx = self.mode_combo.findData(str(config.picoharp.excitation_mode).lower())
        if m_idx >= 0:
            self.mode_combo.setCurrentIndex(m_idx)
        form.addRow("励起方式:", self.mode_combo)

        self.resolution_combo = QComboBox()
        for res in ("64", "128", "256", "512", "1024"):
            self.resolution_combo.addItem(f"{res} ps", int(res))
        idx = self.resolution_combo.findData(config.picoharp.resolution_ps)
        if idx >= 0:
            self.resolution_combo.setCurrentIndex(idx)
        form.addRow("Hist 分解能:", self.resolution_combo)

        self.offset_spin = QSpinBox()
        self.offset_spin.setRange(-99999, 99999)
        self.offset_spin.setSingleStep(5000)
        self.offset_spin.setSuffix(" ps")
        self.offset_spin.setValue(config.picoharp.ch1_offset_ps)
        form.addRow("Hist 遅延線:", self.offset_spin)

        sync_note = QLabel("※ Sync Divider = 1 (None) はドライバ側で常時強制")
        sync_note.setStyleSheet("color: #8b949e; font-size: 11px;")
        form.addRow(sync_note)

        self.acq_mode_combo.currentIndexChanged.connect(lambda _i: self._update_acq_mode_fields(emit=True))
        self._update_acq_mode_fields(emit=False)
        layout.addWidget(ph_group)

        # 判定・スキャン範囲設定
        scan_group = QGroupBox("判定閾値・スキャン範囲")
        sform = QFormLayout(scan_group)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.10, 0.90)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setValue(config.workflow.single_photon_threshold)
        sform.addRow("g(2)(0) 閾値:", self.threshold_spin)

        self.min_cps_spin = QDoubleSpinBox()
        self.min_cps_spin.setRange(100.0, 500000.0)
        self.min_cps_spin.setSingleStep(500.0)
        self.min_cps_spin.setDecimals(0)
        self.min_cps_spin.setSuffix(" cps")
        self.min_cps_spin.setValue(config.workflow.min_signal_cps)
        sform.addRow("最小カウント:", self.min_cps_spin)

        self.overlap_spin = QSpinBox()
        self.overlap_spin.setRange(0, 50)
        self.overlap_spin.setSingleStep(5)
        self.overlap_spin.setSuffix(" %")
        self.overlap_spin.setValue(int(round(config.camera.overlap_ratio * 100.0)))
        self.overlap_spin.setToolTip(
            "隣接タイルの重なり率（0% = 重なり無し・横1列ファイバースキャン最速、10% = 境界微調整あり）。"
        )
        self.overlap_spin.valueChanged.connect(lambda _v: self.refresh_tile_preview())

        self.fiber_band_half_spin = QSpinBox()
        self.fiber_band_half_spin.setRange(32, 512)
        self.fiber_band_half_spin.setSingleStep(20)
        self.fiber_band_half_spin.setPrefix("±")
        self.fiber_band_half_spin.setSuffix(" px")
        self.fiber_band_half_spin.setValue(int(getattr(config.workflow, "fiber_band_half_px", 120)))
        self.fiber_band_half_spin.setToolTip("横ファイバー帯モード時の上下検出半幅（標準 ±120 px）。")

        self.cal_step_spin = QDoubleSpinBox()
        self.cal_step_spin.setRange(1.0, 500.0)
        self.cal_step_spin.setSingleStep(5.0)
        self.cal_step_spin.setDecimals(1)
        self.cal_step_spin.setSuffix(" µm")
        self.cal_step_spin.setValue(float(getattr(config.workflow, "cal_step_um", 20.0)))
        self.cal_step_spin.setToolTip("自動視野校正の初期移動幅（10x 対物・0.01 µm/pulse では 20 µm 推奨）。")

        sform.addRow("重なり率:", self.overlap_spin)
        sform.addRow("ファイバー帯幅:", self.fiber_band_half_spin)
        sform.addRow("校正移動幅:", self.cal_step_spin)

        self.tile_preview_label = QLabel("")
        self.tile_preview_label.setWordWrap(True)
        self.tile_preview_label.setStyleSheet("color: #79c0ff; font-size: 11px;")
        sform.addRow(self.tile_preview_label)
        layout.addWidget(scan_group)

        self._corner_a_xy: Optional[tuple[float, float]] = None
        self._corner_b_xy: Optional[tuple[float, float]] = None
        self._update_scan_mode_ui()
        self.refresh_tile_preview(config.calibration)

        layout.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _build_connection_tab(self, config: AppConfig) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        # 機器ごとの実機 / 仮想 個別切替
        mode_group = QGroupBox("機器別 実機モード切替（チェックON = 実機接続）")
        mode_layout = QVBoxLayout(mode_group)
        mode_layout.setSpacing(4)
        self.stage_real_chk = QCheckBox("FC-401 ステージを実機接続")
        self.disp_real_chk = QCheckBox("SC-210 ディスペンサーを実機接続")
        self.disp_enabled_chk = QCheckBox("SC-210 ディスペンサーを有効化（未接続時はOFF）")
        self.cam_real_chk = QCheckBox("ThorCam カメラを実機接続")
        self.ph_real_chk = QCheckBox("PicoHarp 300 を実機接続")
        self.counter_real_chk = QCheckBox("C8855-01 カウンタを実機接続 (WinUSB)")
        self.counter_enabled_chk = QCheckBox("C8855-01 カウンタを有効化（未接続時はOFF）")
        self.counter_align_chk = QCheckBox("Step 3 (50 nm 自動調心) に C8855-01 を使用")

        self.stage_real_chk.setChecked(not config.stage.simulation)
        self.disp_real_chk.setChecked(not config.dispenser.simulation)
        self.disp_enabled_chk.setChecked(config.dispenser.enabled)
        self.cam_real_chk.setChecked(not config.camera.simulation)
        self.ph_real_chk.setChecked(not config.picoharp.simulation)
        self.counter_real_chk.setChecked(not config.counter.simulation)
        self.counter_enabled_chk.setChecked(config.counter.enabled)
        self.counter_align_chk.setChecked(bool(config.counter.use_for_alignment))

        for chk in (
            self.stage_real_chk,
            self.disp_real_chk,
            self.disp_enabled_chk,
            self.cam_real_chk,
            self.ph_real_chk,
            self.counter_real_chk,
            self.counter_enabled_chk,
        ):
            mode_layout.addWidget(chk)
            chk.toggled.connect(self._sync_master_sim_from_devices)
        mode_layout.addWidget(self.counter_align_chk)
        self.disp_enabled_chk.toggled.connect(self.dispenser_panel.set_dispenser_enabled)
        layout.addWidget(mode_group)

        hw_group = QGroupBox("ポート・接続パラメータ")
        form = QFormLayout(hw_group)

        self.stage_port_combo = QComboBox()
        self.stage_port_combo.setEditable(True)
        self.stage_baud_spin = QSpinBox()
        self.stage_baud_spin.setRange(1200, 921600)
        self.stage_baud_spin.setValue(config.stage.baudrate)
        self.stage_upp_spin = QDoubleSpinBox()
        self.stage_upp_spin.setRange(0.001, 5.0)
        self.stage_upp_spin.setDecimals(4)
        self.stage_upp_spin.setSingleStep(0.005)
        self.stage_upp_spin.setSuffix(" µm/pulse")
        self.stage_upp_spin.setValue(float(config.stage.um_per_pulse))
        self.stage_upp_spin.valueChanged.connect(lambda _v: self.refresh_tile_preview())
        self.stage_upp_spin.setToolTip("FC-401 の1パルス当たり移動量（10 nm/pulse = 0.0100、50 nm/pulse = 0.0500）")

        self.stage_limit_spin = QDoubleSpinBox()
        self.stage_limit_spin.setRange(100.0, 50000.0)
        self.stage_limit_spin.setDecimals(0)
        self.stage_limit_spin.setSingleStep(1000.0)
        self.stage_limit_spin.setPrefix("±")
        self.stage_limit_spin.setSuffix(" µm")
        self.stage_limit_spin.setValue(
            max(
                abs(config.stage.x_min_um),
                abs(config.stage.x_max_um),
                abs(config.stage.y_min_um),
                abs(config.stage.y_max_um),
            )
        )
        self.stage_limit_spin.valueChanged.connect(self._on_stage_limit_edited)
        self.stage_limit_spin.setToolTip("FC-401 のソフトリミット（SoftWareJoyStick 標準: ±15000 µm = ±15 mm）")

        self.stage_cmd_delay_spin = QSpinBox()
        self.stage_cmd_delay_spin.setRange(20, 5000)
        self.stage_cmd_delay_spin.setSingleStep(10)
        self.stage_cmd_delay_spin.setSuffix(" ms")
        self.stage_cmd_delay_spin.setValue(max(20, int(getattr(config.stage, "command_delay_ms", 40))))
        self.stage_cmd_delay_spin.setToolTip(
            "FC-401 へ送る全命令間の最小休止時間（実測物理下限 20 ms、安全最速推奨 40 ms）。"
        )

        self.stage_poll_spin = QSpinBox()
        self.stage_poll_spin.setRange(20, 5000)
        self.stage_poll_spin.setSingleStep(10)
        self.stage_poll_spin.setSuffix(" ms")
        self.stage_poll_spin.setValue(max(20, int(getattr(config.stage, "poll_interval_ms", 50))))
        self.stage_poll_spin.setToolTip("移動完了待ち中の q: 問い合わせ間隔（実測物理下限 20 ms、安全最速推奨 50 ms）。")

        form.addRow("FC-401 ポート:", self.stage_port_combo)
        form.addRow("FC-401 ボーレート:", self.stage_baud_spin)
        form.addRow("FC-401 分解能:", self.stage_upp_spin)
        form.addRow("FC-401 ソフトリミット:", self.stage_limit_spin)
        form.addRow("FC-401 命令間隔:", self.stage_cmd_delay_spin)
        form.addRow("FC-401 ポーリング:", self.stage_poll_spin)

        self.disp_port_combo = QComboBox()
        self.disp_port_combo.setEditable(True)
        self.disp_baud_spin = QSpinBox()
        self.disp_baud_spin.setRange(1200, 921600)
        self.disp_baud_spin.setValue(config.dispenser.baudrate)
        form.addRow("SC-210 ポート:", self.disp_port_combo)
        form.addRow("SC-210 ボーレート:", self.disp_baud_spin)

        self.refresh_ports_btn = QPushButton("COM ポート再検出")
        self.refresh_ports_btn.clicked.connect(lambda _checked=False: self.refresh_com_ports())
        form.addRow(self.refresh_ports_btn)

        self.cam_exp_spin = QDoubleSpinBox()
        self.cam_exp_spin.setRange(0.1, 5000.0)
        self.cam_exp_spin.setDecimals(1)
        self.cam_exp_spin.setSuffix(" ms")
        self.cam_exp_spin.setValue(config.camera.exposure_ms)
        self.cam_exp_spin.valueChanged.connect(lambda v: self.exposure_setting_changed.emit(float(v)))
        form.addRow("ThorCam 露光:", self.cam_exp_spin)

        self.ph_dev_spin = QSpinBox()
        self.ph_dev_spin.setRange(0, 7)
        self.ph_dev_spin.setValue(config.picoharp.device_index)
        form.addRow("PicoHarp DevIdx:", self.ph_dev_spin)

        layout.addWidget(hw_group)

        self.refresh_com_ports(initial_stage=config.stage.port, initial_disp=config.dispenser.port)

        btn_row = QHBoxLayout()
        self.reconnect_btn = QPushButton("接続設定を反映 / 再接続")
        self.reconnect_btn.setMinimumHeight(34)
        self.reconnect_btn.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.reconnect_btn.clicked.connect(self.reconnect_clicked.emit)

        self.diagnose_btn = QPushButton("各機器 疎通診断")
        self.diagnose_btn.setMinimumHeight(34)
        self.diagnose_btn.clicked.connect(self.diagnose_clicked.emit)
        btn_row.addWidget(self.reconnect_btn, stretch=2)
        btn_row.addWidget(self.diagnose_btn, stretch=1)
        layout.addLayout(btn_row)

        status_group = QGroupBox("接続状態 / 診断結果")
        st_layout = QVBoxLayout(status_group)
        self.hw_status_label = QLabel("未接続（「各機器 疎通診断」または「再接続」で確認できます）")
        self.hw_status_label.setWordWrap(True)
        self.hw_status_label.setStyleSheet("color: #8b949e; font-size: 11px;")
        st_layout.addWidget(self.hw_status_label)
        layout.addWidget(status_group)

        layout.addStretch(1)
        scroll.setWidget(tab)
        return scroll

    def _on_stage_limit_edited(self, value: float) -> None:
        self._limit_edited = True
        lim_um = max(100.0, float(abs(value)))
        self.stage_jog_panel.set_limit_um(lim_um)
        for sp in (self.scan_xmin_spin, self.scan_xmax_spin, self.scan_ymin_spin, self.scan_ymax_spin):
            sp.setRange(-lim_um, lim_um)
        self.refresh_tile_preview()

    def _current_all_sim(self) -> bool:
        if not hasattr(self, "stage_real_chk"):
            return self.sim_checkbox.isChecked()
        return not any(
            (
                self.stage_real_chk.isChecked(),
                self.disp_real_chk.isChecked() and self.disp_enabled_chk.isChecked(),
                self.cam_real_chk.isChecked(),
                self.ph_real_chk.isChecked(),
                self.counter_real_chk.isChecked() and self.counter_enabled_chk.isChecked(),
            )
        )

    def _emit_mode_changed(self) -> None:
        acq = str(self.acq_mode_combo.currentData()) if hasattr(self, "acq_mode_combo") else self._config.picoharp.acquisition_mode
        self.mode_changed.emit(self._current_all_sim(), acq)

    def _on_master_sim_toggled(self, checked: bool) -> None:
        if not hasattr(self, "stage_real_chk"):
            return
        real = not checked
        for chk in (self.stage_real_chk, self.disp_real_chk, self.cam_real_chk, self.ph_real_chk, self.counter_real_chk):
            chk.blockSignals(True)
            chk.setChecked(real)
            chk.blockSignals(False)
        self._emit_mode_changed()

    def _sync_master_sim_from_devices(self) -> None:
        all_sim = self._current_all_sim()
        self.sim_checkbox.blockSignals(True)
        self.sim_checkbox.setChecked(all_sim)
        self.sim_checkbox.blockSignals(False)
        self._emit_mode_changed()

    def refresh_com_ports(self, initial_stage: Optional[str] = None, initial_disp: Optional[str] = None) -> None:
        cur_stage = initial_stage if isinstance(initial_stage, str) and initial_stage else self._extract_com_device(self.stage_port_combo.currentText())
        cur_disp = initial_disp if isinstance(initial_disp, str) and initial_disp else self._extract_com_device(self.disp_port_combo.currentText())
        ports: list[tuple[str, str, str]] = []
        try:
            import serial.tools.list_ports as lp

            for p in lp.comports():
                label = f"{p.device} — {p.description}"
                meta = " ".join(
                    str(v or "")
                    for v in (p.device, p.description, getattr(p, "manufacturer", ""), getattr(p, "hwid", ""))
                ).lower()
                ports.append((p.device, label, meta))
        except Exception:
            pass

        targets = [
            (self.stage_port_combo, cur_stage, ("aten", "ftdi", "0557", "0403")),
            (self.disp_port_combo, cur_disp, ("prolific", "corega", "067b", "07aa")),
        ]
        resolved: list[tuple[QComboBox, str, int]] = []
        used_devs: set[str] = set()

        # Pass 1: reserve exact existing port matches first so auto-follow never steals them
        for combo, cur_val, _hints in targets:
            combo.clear()
            for dev, label, _meta in ports:
                combo.addItem(label, dev)
            idx = combo.findData(cur_val)
            if idx >= 0:
                used_devs.add(cur_val)
            resolved.append((combo, cur_val, idx))

        # Pass 2: auto-follow unassigned ports using description + manufacturer + HWID/VID
        for (combo, cur_val, idx), (_c, _cv, hints) in zip(resolved, targets):
            if idx < 0:
                for i, (dev, _label, meta) in enumerate(ports):
                    if dev in used_devs:
                        continue
                    if any(h in meta for h in hints):
                        idx = i
                        used_devs.add(dev)
                        break
            if idx >= 0:
                combo.setCurrentIndex(idx)
            else:
                combo.setEditText(cur_val)

    @staticmethod
    def _extract_com_device(text: str) -> str:
        t = text.strip()
        return t.split("—")[0].strip() if "—" in t else t

    def _update_acq_mode_fields(self, emit: bool = True) -> None:
        is_t2 = str(self.acq_mode_combo.currentData()) == "t2"
        self.t2_window_spin.setEnabled(is_t2)
        self.t2_bin_spin.setEnabled(is_t2)
        self.t2_offset_spin.setEnabled(is_t2)
        self.resolution_combo.setEnabled(not is_t2)
        self.offset_spin.setEnabled(not is_t2)
        if emit:
            self._emit_mode_changed()

    def apply_to_config(self, config: AppConfig) -> None:
        config.stage.simulation = not self.stage_real_chk.isChecked()
        config.dispenser.simulation = not self.disp_real_chk.isChecked()
        config.dispenser.enabled = self.disp_enabled_chk.isChecked()
        config.camera.simulation = not self.cam_real_chk.isChecked()
        config.picoharp.simulation = not self.ph_real_chk.isChecked()
        config.counter.simulation = not self.counter_real_chk.isChecked()
        config.counter.enabled = self.counter_enabled_chk.isChecked()
        config.counter.use_for_alignment = self.counter_align_chk.isChecked()

        st_port = self._extract_com_device(self.stage_port_combo.currentText())
        dp_port = self._extract_com_device(self.disp_port_combo.currentText())
        config.stage.port = st_port or config.stage.port
        config.stage.baudrate = int(self.stage_baud_spin.value())
        config.stage.um_per_pulse = float(self.stage_upp_spin.value())
        if self._limit_edited:
            lim_um = float(self.stage_limit_spin.value())
            config.stage.x_min_um = -lim_um
            config.stage.x_max_um = lim_um
            config.stage.y_min_um = -lim_um
            config.stage.y_max_um = lim_um
            self.stage_jog_panel.set_limit_um(lim_um)
            for sp in (self.scan_xmin_spin, self.scan_xmax_spin, self.scan_ymin_spin, self.scan_ymax_spin):
                sp.setRange(-lim_um, lim_um)
        else:
            self.stage_jog_panel.set_limits_xy(
                config.stage.x_min_um, config.stage.x_max_um, config.stage.y_min_um, config.stage.y_max_um
            )
        cmd_delay = max(20, int(self.stage_cmd_delay_spin.value()))
        config.stage.command_delay_ms = cmd_delay
        config.stage.move_go_delay_ms = max(cmd_delay, int(config.stage.move_go_delay_ms), 20)
        config.stage.poll_interval_ms = max(cmd_delay, int(self.stage_poll_spin.value()), 20)
        config.dispenser.port = dp_port or config.dispenser.port
        config.dispenser.baudrate = int(self.disp_baud_spin.value())
        if hasattr(self, "dispenser_panel"):
            config.dispenser.default_drop_um = float(self.dispenser_panel.drop_um_spin.value())
            config.dispenser.default_dwell_ms = int(self.dispenser_panel.dwell_ms_spin.value())
            config.dispenser.default_drops = int(self.dispenser_panel.drops_spin.value())
        config.camera.exposure_ms = float(self.cam_exp_spin.value())
        config.camera.overlap_ratio = float(self.overlap_spin.value()) / 100.0
        config.picoharp.device_index = int(self.ph_dev_spin.value())

        config.workflow.enable_dispense_step = self.dispense_checkbox.isChecked()
        config.workflow.pause_for_red_laser = self.pause_checkbox.isChecked()
        config.workflow.pause_for_excitation_laser = self.pause_checkbox.isChecked()
        config.workflow.auto_calibrate_before_scan = self.auto_cal_before_scan_chk.isChecked()
        config.workflow.fiber_band_only = self.fiber_band_chk.isChecked()
        config.workflow.fiber_band_half_px = int(self.fiber_band_half_spin.value())
        config.workflow.scan_mode = str(self.scan_mode_combo.currentData())
        config.workflow.scan_tiles_x = int(self.tiles_x_spin.value())
        config.workflow.scan_tiles_y = int(self.tiles_y_spin.value())
        config.workflow.scan_anchor = str(self.scan_anchor_combo.currentData())
        config.workflow.cal_step_um = float(self.cal_step_spin.value())
        config.workflow.single_photon_threshold = float(self.threshold_spin.value())
        config.workflow.min_signal_cps = float(self.min_cps_spin.value())
        config.workflow.scan_x_min_um = float(self.scan_xmin_spin.value())
        config.workflow.scan_x_max_um = float(self.scan_xmax_spin.value())
        config.workflow.scan_y_min_um = float(self.scan_ymin_spin.value())
        config.workflow.scan_y_max_um = float(self.scan_ymax_spin.value())

        config.picoharp.acquisition_mode = str(self.acq_mode_combo.currentData())
        config.picoharp.t2_window_ns = float(self.t2_window_spin.value())
        config.picoharp.t2_bin_ns = float(self.t2_bin_spin.value())
        config.picoharp.t2_offset_ps = int(self.t2_offset_spin.value())
        config.picoharp.excitation_mode = str(self.mode_combo.currentData())
        config.picoharp.resolution_ps = int(self.resolution_combo.currentData())
        config.picoharp.ch1_offset_ps = int(self.offset_spin.value())

    def set_scan_bounds(self, x_min: float, x_max: float, y_min: float, y_max: float) -> None:
        x0, x1 = sorted((float(x_min), float(x_max)))
        y0, y1 = sorted((float(y_min), float(y_max)))
        for sp, val in (
            (self.scan_xmin_spin, x0),
            (self.scan_xmax_spin, x1),
            (self.scan_ymin_spin, y0),
            (self.scan_ymax_spin, y1),
        ):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        self.refresh_tile_preview()

    def register_scan_corner(self, which: str, x_um: float, y_um: float) -> None:
        if which == "a":
            self._corner_a_xy = (float(x_um), float(y_um))
            self.corner_a_btn.setText(f"角A ({x_um:.0f},{y_um:.0f})")
        else:
            self._corner_b_xy = (float(x_um), float(y_um))
            self.corner_b_btn.setText(f"角B ({x_um:.0f},{y_um:.0f})")
        self.stage_jog_panel.set_corner_button_label(which, x_um, y_um)

        # 角登録時は自動で「座標範囲 (X/Y µm)」モードへ切り替え
        bounds_idx = self.scan_mode_combo.findData("bounds")
        if bounds_idx >= 0 and self.scan_mode_combo.currentIndex() != bounds_idx:
            self.scan_mode_combo.setCurrentIndex(bounds_idx)

        if self._corner_a_xy is not None and self._corner_b_xy is not None:
            self.set_scan_bounds(
                self._corner_a_xy[0],
                self._corner_b_xy[0],
                self._corner_a_xy[1],
                self._corner_b_xy[1],
            )
        else:
            self.refresh_tile_preview()

    def _current_stage_x_limits(self) -> tuple[float, float]:
        if self._limit_edited and hasattr(self, "stage_limit_spin"):
            lim = max(100.0, float(abs(self.stage_limit_spin.value())))
            return (-lim, lim)
        return sorted((float(self._config.stage.x_min_um), float(self._config.stage.x_max_um)))

    def _update_scan_mode_ui(self) -> None:
        mode = str(self.scan_mode_combo.currentData())
        is_grid = mode == "tile_grid"
        is_bounds = mode == "bounds"
        self.tiles_x_spin.setVisible(is_grid)
        self.tiles_y_spin.setVisible(is_grid)
        self.tiles_x_spin.setEnabled(is_grid)
        self.tiles_y_spin.setEnabled(is_grid)
        if hasattr(self, "anchor_widget"):
            self.anchor_widget.setVisible(is_grid)
        if hasattr(self, "bounds_widget"):
            self.bounds_widget.setVisible(is_bounds)
        if hasattr(self, "scan_xmin_spin"):
            for w in (self.scan_xmin_spin, self.scan_xmax_spin, self.scan_ymin_spin, self.scan_ymax_spin):
                w.setEnabled(is_bounds)
        self.refresh_tile_preview()

    def refresh_tile_preview(self, calibration: Optional[CalibrationModel] = None) -> None:
        cal = calibration or self._config.calibration
        try:
            ov = float(self.overlap_spin.value()) / 100.0
            mode = str(self.scan_mode_combo.currentData())
            if mode == "auto_full_x":
                x_lo, x_hi = self._current_stage_x_limits()
                info = ScatterStitcher.estimate_stage_limit_x_layout(x_lo, x_hi, cal, overlap_ratio=ov)
                nx = int(info["nx"])
                txt = (
                    f"自動算出 (B/A={info['raw_ratio']:.1f}): 横{nx}枚 (1列・現在Y固定 / 重なり{info['actual_overlap_ratio']*100:.1f}%)\n"
                    f"・1視野 A = {info['fov_x_um']:.1f} µm ({cal.image_width_px}px × {cal.um_per_px():.4f} µm/px)\n"
                    f"・ステージX範囲 B = {info['span_x_um']:.0f} µm ({x_lo:.0f} 〜 {x_hi:.0f} µm)"
                )
            elif mode == "tile_grid":
                nx = int(self.tiles_x_spin.value())
                ny = int(self.tiles_y_spin.value())
                anchor_txt = self.scan_anchor_combo.currentText() if hasattr(self, "scan_anchor_combo") else "center"
                fov_x, fov_y = cal.fov_um()
                step_x = fov_x * (1.0 - ov)
                step_y = fov_y * (1.0 - ov)
                total_w = fov_x + max(0, nx - 1) * step_x
                total_h = fov_y + max(0, ny - 1) * step_y
                txt = (
                    f"撮影予定: 横{nx}×縦{ny} = {nx * ny}枚 [{anchor_txt}] "
                    f"｜ 全体: {total_w / 1000.0:.2f}×{total_h / 1000.0:.2f} mm "
                    f"(1視野: {fov_x:.0f}×{fov_y:.0f} µm, {cal.um_per_px():.3f} µm/px)"
                )
            else:
                info = ScatterStitcher.estimate_tile_layout(
                    self.scan_xmin_spin.value(),
                    self.scan_xmax_spin.value(),
                    self.scan_ymin_spin.value(),
                    self.scan_ymax_spin.value(),
                    cal,
                    overlap_ratio=ov,
                )
                txt = (
                    f"撮影予定: {info['nx']}×{info['ny']} = {info['total_tiles']}枚 "
                    f"｜ 1視野: {info['fov_x_um']:.1f}×{info['fov_y_um']:.1f} µm "
                    f"({cal.image_width_px}×{cal.image_height_px}px, {cal.um_per_px():.4f} µm/px)"
                )
        except Exception:
            txt = "撮影予定: 計算不可（校正行列を確認）"
        if hasattr(self, "tile_preview_label"):
            self.tile_preview_label.setText(txt)
        if hasattr(self, "tile_summary_op_label"):
            self.tile_summary_op_label.setText(txt)
        if hasattr(self, "stage_jog_panel") and hasattr(self, "scan_xmin_spin"):
            mode = str(self.scan_mode_combo.currentData())
            if mode == "auto_full_x":
                self.stage_jog_panel.set_range_summary(f"自動フルスキャン (ステージX上下限 B/A)\n{txt}")
            elif mode == "tile_grid":
                self.stage_jog_panel.set_range_summary(f"展開モード: 枚数指定 (現在地基準)\n{txt}")
            else:
                x0, x1 = sorted((self.scan_xmin_spin.value(), self.scan_xmax_spin.value()))
                y0, y1 = sorted((self.scan_ymin_spin.value(), self.scan_ymax_spin.value()))
                self.stage_jog_panel.set_range_summary(
                    f"X: [{x0:.1f} 〜 {x1:.1f}] µm / Y: [{y0:.1f} 〜 {y1:.1f}] µm\n{txt}"
                )

    def set_busy(self, busy: bool) -> None:
        enabled = not busy
        for widget in (
            self.run_full_btn,
            self.step1_btn,
            self.step2_btn,
            self.step34_btn,
            self.auto_cal_btn,
            self.cal_btn,
            self.corner_a_btn,
            self.corner_b_btn,
            self.prev_spot_btn,
            self.next_spot_btn,
            self.move_btn,
            self.export_csv_btn,
            self.reconnect_btn,
            self.diagnose_btn,
            self.save_cfg_btn,
            self.refresh_ports_btn,
            self.sim_checkbox,
            self.dispense_checkbox,
            self.pause_checkbox,
            self.auto_cal_before_scan_chk,
            self.fiber_band_chk,
            self.scan_mode_combo,
            self.scan_anchor_combo,
            self.tiles_x_spin,
            self.tiles_y_spin,
            self.scan_xmin_spin,
            self.scan_xmax_spin,
            self.scan_ymin_spin,
            self.scan_ymax_spin,
            self.acq_mode_combo,
            self.t2_window_spin,
            self.t2_bin_spin,
            self.t2_offset_spin,
            self.mode_combo,
            self.resolution_combo,
            self.offset_spin,
            self.threshold_spin,
            self.min_cps_spin,
            self.overlap_spin,
            self.fiber_band_half_spin,
            self.cal_step_spin,
            self.stage_real_chk,
            self.disp_real_chk,
            self.disp_enabled_chk,
            self.cam_real_chk,
            self.ph_real_chk,
            self.counter_real_chk,
            self.counter_enabled_chk,
            self.counter_align_chk,
            self.stage_port_combo,
            self.stage_baud_spin,
            self.stage_upp_spin,
            self.stage_limit_spin,
            self.stage_cmd_delay_spin,
            self.stage_poll_spin,
            self.disp_port_combo,
            self.disp_baud_spin,
            self.cam_exp_spin,
            self.ph_dev_spin,
        ):
            widget.setEnabled(enabled)
        if enabled:
            self._update_acq_mode_fields(emit=False)
            self._update_scan_mode_ui()
        if hasattr(self, "stage_jog_panel"):
            self.stage_jog_panel.set_busy(busy)
        if hasattr(self, "dispenser_panel"):
            self.dispenser_panel.set_busy(busy)

    def set_estop_latched(self, latched: bool) -> None:
        self.estop_reset_btn.setEnabled(bool(latched))

    def set_hardware_status_text(self, text: str, connected: bool) -> None:
        color = "#3fb950" if connected else "#f85149"
        self.hw_status_label.setText(text)
        self.hw_status_label.setStyleSheet(f"color: {color}; font-size: 12px;")

    def update_spots(self, spots: Sequence[ScatterSpot], *, reset_selection: bool = False) -> None:
        prev_id = None if reset_selection else self.selected_spot_id()
        self._spots = list(spots)
        self.spots_table.blockSignals(True)
        try:
            self.spots_table.setRowCount(len(self._spots))
            restore_row: Optional[int] = None
            for r, sp in enumerate(self._spots):
                if prev_id is not None and sp.spot_id == prev_id:
                    restore_row = r
                g2_txt = f"{sp.g2_result.g2_zero:.3f}" if sp.g2_result is not None else "-"
                status_txt = _STATUS_JP.get(sp.status, sp.status.value)
                vals = [str(sp.spot_id), status_txt, f"{sp.best_x_um:.2f}", f"{sp.best_y_um:.2f}", g2_txt]
                is_sp = sp.status == SpotStatus.SINGLE_PHOTON
                for c, txt in enumerate(vals):
                    item = QTableWidgetItem(txt)
                    item.setTextAlignment(Qt.AlignCenter)
                    if is_sp:
                        item.setBackground(QColor("#7f1d1d"))
                        item.setForeground(QColor("#ffffff"))
                    self.spots_table.setItem(r, c, item)
            if restore_row is not None:
                self.spots_table.setCurrentCell(restore_row, 0)
                self.spots_table.selectRow(restore_row)
            elif reset_selection and self._spots:
                self.spots_table.setCurrentCell(0, 0)
                self.spots_table.selectRow(0)
            else:
                self.spots_table.clearSelection()
        finally:
            self.spots_table.blockSignals(False)

    def select_spot_id(self, spot_id: int) -> None:
        for r, sp in enumerate(self._spots):
            if sp.spot_id == spot_id:
                self.spots_table.blockSignals(True)
                try:
                    self.spots_table.setCurrentCell(r, 0)
                    self.spots_table.selectRow(r)
                finally:
                    self.spots_table.blockSignals(False)
                return

    def selected_spot_id(self) -> Optional[int]:
        row = self.spots_table.currentRow()
        if 0 <= row < len(self._spots):
            return self._spots[row].spot_id
        return None

    def _on_table_selection(self) -> None:
        sid = self.selected_spot_id()
        if sid is not None:
            self.spot_row_selected.emit(sid)

    def _on_move_clicked(self) -> None:
        sid = self.selected_spot_id()
        if sid is None and self._spots:
            sid = self._spots[0].spot_id
            self.select_spot_id(sid)
        if sid is not None:
            self.move_to_spot_clicked.emit(sid)
        else:
            self.move_to_spot_clicked.emit(-1)
