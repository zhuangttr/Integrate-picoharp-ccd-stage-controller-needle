from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


class StageJogPanel(QWidget):
    """FC-401 ステージの手動ジョグ移動・絶対座標移動・スキャン角登録パネル。"""

    jog_requested = Signal(float, float)
    move_abs_requested = Signal(float, float)
    home_requested = Signal()
    refresh_pos_requested = Signal()
    set_corner_a_clicked = Signal()
    set_corner_b_clicked = Signal()

    def __init__(self, limit_um: float = 15000.0, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._limit_um = float(abs(limit_um))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setSpacing(8)

        # 現在位置表示
        pos_group = QGroupBox("現在のステージ座標 (FC-401)")
        pos_layout = QVBoxLayout(pos_group)
        pos_layout.setSpacing(4)
        self.pos_label = QLabel("X: 0.00 µm  /  Y: 0.00 µm")
        self.pos_label.setStyleSheet(
            "color: #3fb950; font-size: 13px; font-weight: bold; padding: 4px; "
            "background: #0d1117; border: 1px solid #30363d; border-radius: 4px;"
        )
        self.pos_label.setAlignment(Qt.AlignCenter)
        self.pulse_label = QLabel("生パルス: X=0, Y=0")
        self.pulse_label.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.pulse_label.setAlignment(Qt.AlignCenter)

        self.refresh_btn = QPushButton("現在座標を再読込 (q:)")
        self.refresh_btn.clicked.connect(self.refresh_pos_requested.emit)
        pos_layout.addWidget(self.pos_label)
        pos_layout.addWidget(self.pulse_label)
        pos_layout.addWidget(self.refresh_btn)
        layout.addWidget(pos_group)

        # ジョグ操作
        jog_group = QGroupBox("手動ジョグ移動（ライブ映像を見ながら操作可能）")
        jog_layout = QVBoxLayout(jog_group)
        jog_layout.setSpacing(6)

        step_row = QHBoxLayout()
        step_lbl = QLabel("1クリック移動幅:")
        step_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.step_spin = QDoubleSpinBox()
        self.step_spin.setRange(0.1, 5000.0)
        self.step_spin.setDecimals(1)
        self.step_spin.setSingleStep(10.0)
        self.step_spin.setSuffix(" µm")
        self.step_spin.setValue(50.0)
        step_row.addWidget(step_lbl)
        step_row.addWidget(self.step_spin, stretch=1)
        jog_layout.addLayout(step_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        self._preset_btns: list[QPushButton] = []
        for val in (1.0, 10.0, 50.0, 200.0, 500.0, 1000.0):
            lbl = f"{int(val)}" if val >= 1.0 else f"{val:g}"
            btn = QPushButton(lbl)
            btn.setToolTip(f"移動幅を {lbl} µm に設定")
            btn.setMaximumWidth(52)
            btn.clicked.connect(lambda _checked=False, v=val: self.step_spin.setValue(v))
            preset_row.addWidget(btn)
            self._preset_btns.append(btn)
        jog_layout.addLayout(preset_row)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.up_btn = QPushButton("▲\n+Y")
        self.down_btn = QPushButton("▼\n-Y")
        self.left_btn = QPushButton("◀ -X")
        self.right_btn = QPushButton("+X ▶")
        self.zero_btn = QPushButton("(0, 0)\n移動")

        for b in (self.up_btn, self.down_btn, self.left_btn, self.right_btn):
            b.setMinimumHeight(42)
            b.setStyleSheet(
                "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
                "QPushButton:hover { background-color: #388bfd; }"
                "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
            )
        self.zero_btn.setMinimumHeight(42)
        self.zero_btn.setToolTip("論理座標 (0.0, 0.0) µm へ移動します。")

        self.up_btn.clicked.connect(lambda: self.jog_requested.emit(0.0, float(self.step_spin.value())))
        self.down_btn.clicked.connect(lambda: self.jog_requested.emit(0.0, -float(self.step_spin.value())))
        self.left_btn.clicked.connect(lambda: self.jog_requested.emit(-float(self.step_spin.value()), 0.0))
        self.right_btn.clicked.connect(lambda: self.jog_requested.emit(float(self.step_spin.value()), 0.0))
        self.zero_btn.clicked.connect(lambda: self.move_abs_requested.emit(0.0, 0.0))

        grid.addWidget(self.up_btn, 0, 1)
        grid.addWidget(self.left_btn, 1, 0)
        grid.addWidget(self.zero_btn, 1, 1)
        grid.addWidget(self.right_btn, 1, 2)
        grid.addWidget(self.down_btn, 2, 1)
        jog_layout.addLayout(grid)
        layout.addWidget(jog_group)

        # 指定座標への絶対移動
        abs_group = QGroupBox("指定座標へ絶対移動")
        abs_form = QFormLayout(abs_group)
        self.target_x_spin = QDoubleSpinBox()
        self.target_y_spin = QDoubleSpinBox()
        for sp in (self.target_x_spin, self.target_y_spin):
            sp.setRange(-self._limit_um, self._limit_um)
            sp.setDecimals(2)
            sp.setSingleStep(50.0)
            sp.setSuffix(" µm")
            sp.setValue(0.0)
        abs_form.addRow("目標 X:", self.target_x_spin)
        abs_form.addRow("目標 Y:", self.target_y_spin)

        abs_btn_row = QHBoxLayout()
        self.move_abs_btn = QPushButton("指定座標へ移動")
        self.move_abs_btn.setStyleSheet(
            "QPushButton { background-color: #238636; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #2ea043; }"
        )
        self.move_abs_btn.clicked.connect(
            lambda: self.move_abs_requested.emit(
                float(self.target_x_spin.value()),
                float(self.target_y_spin.value()),
            )
        )
        self.home_btn = QPushButton("機械原点 (h:)")
        self.home_btn.setToolTip("FC-401 の機械原点復帰を実行します（サンプル・ファイバー干渉に注意）。")
        self.home_btn.clicked.connect(self.home_requested.emit)
        abs_btn_row.addWidget(self.move_abs_btn, stretch=2)
        abs_btn_row.addWidget(self.home_btn, stretch=1)
        abs_form.addRow(abs_btn_row)
        layout.addWidget(abs_group)

        # 現在位置からスキャン座標範囲を登録
        range_group = QGroupBox("スキャン座標範囲の角登録")
        range_layout = QVBoxLayout(range_group)
        range_layout.setSpacing(6)
        hint = QLabel("ステージをスキャン領域の両端（角A・角B）へ動かして押すと、自動で座標スキャン範囲に設定されます。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        range_layout.addWidget(hint)

        c_row = QHBoxLayout()
        self.corner_a_btn = QPushButton("現在地 → 角A (始点)")
        self.corner_b_btn = QPushButton("現在地 → 角B (終点)")
        self.corner_a_btn.clicked.connect(self.set_corner_a_clicked.emit)
        self.corner_b_btn.clicked.connect(self.set_corner_b_clicked.emit)
        c_row.addWidget(self.corner_a_btn)
        c_row.addWidget(self.corner_b_btn)
        range_layout.addLayout(c_row)

        self.range_summary_label = QLabel("登録範囲: 未設定")
        self.range_summary_label.setWordWrap(True)
        self.range_summary_label.setStyleSheet("color: #79c0ff; font-size: 11px;")
        range_layout.addWidget(self.range_summary_label)
        layout.addWidget(range_group)

        layout.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

    def set_limit_um(self, limit_um: float) -> None:
        lim = max(100.0, float(abs(limit_um)))
        self.set_limits_xy(-lim, lim, -lim, lim)

    def set_limits_xy(self, x_min: float, x_max: float, y_min: float, y_max: float) -> None:
        x0, x1 = sorted((float(x_min), float(x_max)))
        y0, y1 = sorted((float(y_min), float(y_max)))
        self._limit_um = max(abs(x0), abs(x1), abs(y0), abs(y1))
        self.target_x_spin.setRange(x0, x1)
        self.target_y_spin.setRange(y0, y1)

    def update_position(self, x_um: float, y_um: float, um_per_pulse: float = 0.01) -> None:
        self.pos_label.setText(f"X: {x_um:+.2f} µm  /  Y: {y_um:+.2f} µm")
        if um_per_pulse > 0:
            px = int(round(x_um / um_per_pulse))
            py = int(round(y_um / um_per_pulse))
            self.pulse_label.setText(f"生パルス: X={px:+d}, Y={py:+d} ({um_per_pulse:.4f} µm/pulse)")
        else:
            self.pulse_label.setText("生パルス: N/A")

    def sync_target_inputs(self, x_um: float, y_um: float) -> None:
        self.target_x_spin.blockSignals(True)
        self.target_y_spin.blockSignals(True)
        self.target_x_spin.setValue(float(x_um))
        self.target_y_spin.setValue(float(y_um))
        self.target_x_spin.blockSignals(False)
        self.target_y_spin.blockSignals(False)

    def set_range_summary(self, text: str) -> None:
        self.range_summary_label.setText(text)

    def set_corner_button_label(self, which: str, x_um: float, y_um: float) -> None:
        if which == "a":
            self.corner_a_btn.setText(f"角A ({x_um:.0f},{y_um:.0f})")
        else:
            self.corner_b_btn.setText(f"角B ({x_um:.0f},{y_um:.0f})")

    def set_busy(self, busy: bool) -> None:
        for widget in (
            self.refresh_btn,
            self.up_btn,
            self.down_btn,
            self.left_btn,
            self.right_btn,
            self.zero_btn,
            self.move_abs_btn,
            self.home_btn,
            self.corner_a_btn,
            self.corner_b_btn,
            self.step_spin,
            self.target_x_spin,
            self.target_y_spin,
            *self._preset_btns,
        ):
            widget.setEnabled(not busy)
