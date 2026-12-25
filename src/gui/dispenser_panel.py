from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.config import AppConfig


class DispenserPanel(QWidget):
    """SC-210 Z 軸ディスペンサーの手動上下移動・原点復帰・Z=0基準設定・1回塗布テストパネル。"""

    refresh_status_requested = Signal()
    z_jog_requested = Signal(float)  # dz_um (- = 上昇/退避, + = 下降/塗布)
    z_move_abs_requested = Signal(float)
    retract_org_requested = Signal()
    set_zero_requested = Signal()
    dispense_test_requested = Signal(float, int, int)  # (drop_um, dwell_ms, drops)

    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._busy = False
        self._enabled_in_config = bool(config.dispenser.enabled)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(8)

        # 現在の Z 軸状態
        pos_group = QGroupBox("現在の Z 軸状態 (SC-210)")
        pos_layout = QVBoxLayout(pos_group)
        pos_layout.setSpacing(4)

        self.z_pos_label = QLabel("Z: +0.00 µm")
        self.z_pos_label.setStyleSheet(
            "color: #3fb950; font-size: 13px; font-weight: bold; padding: 4px; "
            "background: #0d1117; border: 1px solid #30363d; border-radius: 4px;"
        )
        self.z_pos_label.setAlignment(Qt.AlignCenter)

        self.z_pulse_label = QLabel("生パルス: +0 (0.2500 µm/pulse)")
        self.z_pulse_label.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.z_pulse_label.setAlignment(Qt.AlignCenter)

        self.interlock_label = QLabel("インターロック: 未接続")
        self.interlock_label.setAlignment(Qt.AlignCenter)
        self.interlock_label.setStyleSheet(
            "color: #8b949e; font-size: 11px; font-weight: bold; padding: 3px; "
            "background: #161b22; border: 1px solid #30363d; border-radius: 4px;"
        )

        self.sensor_label = QLabel("センサー: 未接続")
        self.sensor_label.setStyleSheet("color: #8b949e; font-size: 10px;")
        self.sensor_label.setAlignment(Qt.AlignCenter)
        self.sensor_label.setWordWrap(True)

        self.raw_status_label = QLabel("STR1/1: -")
        self.raw_status_label.setStyleSheet("color: #6e7681; font-size: 9px;")
        self.raw_status_label.setAlignment(Qt.AlignCenter)
        self.raw_status_label.setWordWrap(True)

        self.refresh_btn = QPushButton("現在状態を再読込 (STR1 / RDP1)")
        self.refresh_btn.clicked.connect(self.refresh_status_requested.emit)

        pos_layout.addWidget(self.z_pos_label)
        pos_layout.addWidget(self.z_pulse_label)
        pos_layout.addWidget(self.interlock_label)
        pos_layout.addWidget(self.sensor_label)
        pos_layout.addWidget(self.raw_status_label)
        pos_layout.addWidget(self.refresh_btn)
        layout.addWidget(pos_group)

        # Z 軸手動ジョグ
        jog_group = QGroupBox("Z 軸手動ジョグ（ライブ映像を見ながら操作可能）")
        jog_layout = QVBoxLayout(jog_group)
        jog_layout.setSpacing(6)

        step_row = QHBoxLayout()
        step_lbl = QLabel("1クリック移動幅:")
        step_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.z_step_spin = QDoubleSpinBox()
        self.z_step_spin.setRange(0.5, 5000.0)
        self.z_step_spin.setDecimals(1)
        self.z_step_spin.setSingleStep(10.0)
        self.z_step_spin.setSuffix(" µm")
        self.z_step_spin.setValue(50.0)
        step_row.addWidget(step_lbl)
        step_row.addWidget(self.z_step_spin, stretch=1)
        jog_layout.addLayout(step_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        self._preset_btns: list[QPushButton] = []
        for val in (5.0, 10.0, 50.0, 100.0, 200.0, 500.0):
            lbl = f"{int(val)}"
            btn = QPushButton(lbl)
            btn.setToolTip(f"Z 移動幅を {lbl} µm に設定")
            btn.setMaximumWidth(52)
            btn.clicked.connect(lambda _checked=False, v=val: self.z_step_spin.setValue(v))
            preset_row.addWidget(btn)
            self._preset_btns.append(btn)
        jog_layout.addLayout(preset_row)

        self.z_up_btn = QPushButton("▲ 上昇 (-Z / 退避方向)")
        self.z_up_btn.setMinimumHeight(40)
        self.z_up_btn.setToolTip("ニードルを -Z 方向（退避方向）へ相対移動します（RPS1）。")
        self.z_up_btn.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #388bfd; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.z_up_btn.clicked.connect(lambda: self.z_jog_requested.emit(-float(self.z_step_spin.value())))

        self.z_goto_zero_btn = QPushButton("Z = 0.00 µm へ退避移動 (APS 0)")
        self.z_goto_zero_btn.setMinimumHeight(34)
        self.z_goto_zero_btn.setToolTip("Z 軸を基準位置 0.00 µm（退避位置）へ絶対移動します（APS1）。")
        self.z_goto_zero_btn.setStyleSheet(
            "QPushButton { background-color: #238636; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #2ea043; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.z_goto_zero_btn.clicked.connect(lambda: self.z_move_abs_requested.emit(0.0))

        self.z_down_btn = QPushButton("▼ 下降 (+Z / 塗布方向)")
        self.z_down_btn.setMinimumHeight(40)
        self.z_down_btn.setToolTip(
            "ニードルを +Z 方向（塗布・下降方向）へ相対移動します（RPS1）。ファイバーへの接触に注意してください。"
        )
        self.z_down_btn.setStyleSheet(
            "QPushButton { background-color: #9e6a03; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #bb8009; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.z_down_btn.clicked.connect(lambda: self.z_jog_requested.emit(float(self.z_step_spin.value())))

        jog_layout.addWidget(self.z_up_btn)
        jog_layout.addWidget(self.z_goto_zero_btn)
        jog_layout.addWidget(self.z_down_btn)
        layout.addWidget(jog_group)

        # 指定 Z 座標・原点復帰・基準設定
        abs_group = QGroupBox("指定 Z 移動・原点復帰・退避基準設定")
        abs_form = QFormLayout(abs_group)

        self.target_z_spin = QDoubleSpinBox()
        self.target_z_spin.setRange(-20000.0, 20000.0)
        self.target_z_spin.setDecimals(2)
        self.target_z_spin.setSingleStep(50.0)
        self.target_z_spin.setSuffix(" µm")
        self.target_z_spin.setValue(0.0)
        abs_form.addRow("目標 Z:", self.target_z_spin)

        abs_btn_row = QHBoxLayout()
        self.move_abs_btn = QPushButton("指定 Z へ移動 (APS)")
        self.move_abs_btn.clicked.connect(lambda: self.z_move_abs_requested.emit(float(self.target_z_spin.value())))
        self.org_btn = QPushButton("機械原点復帰 (ORG)")
        self.org_btn.setToolTip("SC-210 の原点復帰コマンド (ORG1/1/0/9/8/0) を実行し Z=0 にします。")
        self.org_btn.clicked.connect(self.retract_org_requested.emit)
        abs_btn_row.addWidget(self.move_abs_btn)
        abs_btn_row.addWidget(self.org_btn)
        abs_form.addRow(abs_btn_row)

        self.set_zero_btn = QPushButton("現在位置を Z=0（退避基準）に設定 (WRP 0)")
        self.set_zero_btn.setToolTip(
            "ステージを動かさずに現在位置のカウンタを 0 に設定します。ニードルが安全に退避した位置で実行してください。"
        )
        self.set_zero_btn.clicked.connect(self.set_zero_requested.emit)
        abs_form.addRow(self.set_zero_btn)
        layout.addWidget(abs_group)

        # 1 回塗布テスト (OSC)
        osc_group = QGroupBox("ニードル 1 回塗布テスト (OSC 往復)")
        osc_form = QFormLayout(osc_group)

        self.drop_um_spin = QDoubleSpinBox()
        self.drop_um_spin.setRange(1.0, 10000.0)
        self.drop_um_spin.setDecimals(1)
        self.drop_um_spin.setSingleStep(50.0)
        self.drop_um_spin.setSuffix(" µm")
        self.drop_um_spin.setValue(float(config.dispenser.default_drop_um))
        osc_form.addRow("下降距離:", self.drop_um_spin)

        self.dwell_ms_spin = QSpinBox()
        self.dwell_ms_spin.setRange(0, 10000)
        self.dwell_ms_spin.setSingleStep(50)
        self.dwell_ms_spin.setSuffix(" ms")
        self.dwell_ms_spin.setValue(int(config.dispenser.default_dwell_ms))
        osc_form.addRow("滞在時間:", self.dwell_ms_spin)

        self.drops_spin = QSpinBox()
        self.drops_spin.setRange(1, 20)
        self.drops_spin.setSuffix(" 回")
        self.drops_spin.setValue(int(config.dispenser.default_drops))
        osc_form.addRow("往復回数:", self.drops_spin)

        self.dispense_btn = QPushButton("1 回塗布を実行 (OSC)")
        self.dispense_btn.setMinimumHeight(34)
        self.dispense_btn.setStyleSheet(
            "QPushButton { background-color: #8957e5; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #a371f7; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.dispense_btn.clicked.connect(
            lambda: self.dispense_test_requested.emit(
                float(self.drop_um_spin.value()),
                int(self.dwell_ms_spin.value()),
                int(self.drops_spin.value()),
            )
        )
        osc_form.addRow(self.dispense_btn)
        layout.addWidget(osc_group)

        self.disabled_note = QLabel("※「接続・機器」タブで SC-210 が無効になっています。")
        self.disabled_note.setWordWrap(True)
        self.disabled_note.setStyleSheet("color: #f0883e; font-size: 11px;")
        self.disabled_note.setVisible(not self._enabled_in_config)
        layout.addWidget(self.disabled_note)

        layout.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self._apply_enabled_state()

    def set_disconnected(self) -> None:
        self.z_pos_label.setText("Z: 未接続")
        self.z_pulse_label.setText("生パルス: -")
        self.interlock_label.setText("インターロック: 未接続")
        self.interlock_label.setStyleSheet(
            "color: #8b949e; font-size: 11px; font-weight: bold; padding: 3px; "
            "background: #161b22; border: 1px solid #30363d; border-radius: 4px;"
        )
        self.sensor_label.setText("センサー: 未接続")
        self.raw_status_label.setText("STR1/1: -")

    def update_status(self, status: dict[str, Any]) -> None:
        z_um = float(status.get("z_um", 0.0))
        z_pulses = int(status.get("z_pulses", 0))
        upp = float(status.get("um_per_pulse", 0.25))
        retracted = bool(status.get("needle_retracted", False))
        moving = int(bool(status.get("moving", False)))
        org = int(bool(status.get("org", False)))
        norg = int(bool(status.get("norg", False)))
        cw = int(bool(status.get("cw_limit", False)))
        ccw = int(bool(status.get("ccw_limit", False)))
        sw = int(bool(status.get("sw_limit", False)))
        err = str(status.get("err_code", "0"))
        raw_reply = str(status.get("raw_reply", "") or "")

        self.z_pos_label.setText(f"Z: {z_um:+.2f} µm")
        self.z_pulse_label.setText(f"生パルス: {z_pulses:+d} ({upp:.4f} µm/pulse)")
        if retracted:
            self.interlock_label.setText("インターロック: 退避済み（XY 移動許可）")
            self.interlock_label.setStyleSheet(
                "color: #3fb950; font-size: 11px; font-weight: bold; padding: 3px; "
                "background: #0d2818; border: 1px solid #238636; border-radius: 4px;"
            )
        else:
            self.interlock_label.setText("インターロック: 未退避（XY 移動ロック中）")
            self.interlock_label.setStyleSheet(
                "color: #f0883e; font-size: 11px; font-weight: bold; padding: 3px; "
                "background: #2b1d0e; border: 1px solid #d29922; border-radius: 4px;"
            )
        self.sensor_label.setText(
            f"MOV={moving} / ORG={org} / NORG={norg} / CW={cw} / CCW={ccw} / SW={sw} / ERR={err}"
        )
        self.raw_status_label.setText(f"STR1/1: {raw_reply}" if raw_reply else "STR1/1: -")

    def sync_target_z(self, z_um: float) -> None:
        self.target_z_spin.blockSignals(True)
        self.target_z_spin.setValue(float(z_um))
        self.target_z_spin.blockSignals(False)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._apply_enabled_state()

    def set_dispenser_enabled(self, enabled: bool) -> None:
        self._enabled_in_config = bool(enabled)
        self.disabled_note.setVisible(not self._enabled_in_config)
        self._apply_enabled_state()

    def _apply_enabled_state(self) -> None:
        can_use = (not self._busy) and self._enabled_in_config
        for widget in (
            self.refresh_btn,
            self.z_step_spin,
            self.z_up_btn,
            self.z_goto_zero_btn,
            self.z_down_btn,
            self.target_z_spin,
            self.move_abs_btn,
            self.org_btn,
            self.set_zero_btn,
            self.drop_um_spin,
            self.dwell_ms_spin,
            self.drops_spin,
            self.dispense_btn,
            *self._preset_btns,
        ):
            widget.setEnabled(can_use)
