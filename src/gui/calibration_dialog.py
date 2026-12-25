from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.models import CalibrationModel
from src.vision.scatter_stitcher import ScatterStitcher


class CalibrationDialog(QDialog):
    """Dialog for excitation laser center and 3+ point affine pixel-to-stage calibration."""

    def __init__(
        self,
        initial_calibration: Optional[CalibrationModel] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("励起レーザー中心・アフィン座標キャリブレーション")
        self.resize(650, 520)

        cal = initial_calibration or CalibrationModel()
        self._calibration_model: CalibrationModel = cal

        root = QVBoxLayout(self)
        root.setSpacing(10)

        laser_group = QGroupBox("励起レーザー照射中心（カメラ画素座標）")
        laser_form = QFormLayout(laser_group)

        self.u_laser_spin = QDoubleSpinBox()
        self.u_laser_spin.setRange(0.0, 10000.0)
        self.u_laser_spin.setDecimals(2)
        self.u_laser_spin.setSuffix(" px")
        self.u_laser_spin.setValue(cal.laser_center_px[0])

        self.v_laser_spin = QDoubleSpinBox()
        self.v_laser_spin.setRange(0.0, 10000.0)
        self.v_laser_spin.setDecimals(2)
        self.v_laser_spin.setSuffix(" px")
        self.v_laser_spin.setValue(cal.laser_center_px[1])

        laser_form.addRow("u_laser (水平方向):", self.u_laser_spin)
        laser_form.addRow("v_laser (垂直方向):", self.v_laser_spin)
        root.addWidget(laser_group)

        pts_group = QGroupBox("アフィン変換対応点（同一直線上にない 3 点以上）")
        pts_layout = QVBoxLayout(pts_group)

        guide = QLabel(
            "入力規約: デフォルトでは「カメラ画素 (u, v) にある対象をレーザー中心へ運ぶステージ目標座標 (X, Y)」を入力します。\n"
            "同一の基準マーカーをステージ移動で3箇所以上撮影して (画素 u, v) と (そのときのステージ現在値 X, Y) を入力する場合は、"
            "下のチェックを ON にしてください（符号を自動補正します）。"
        )
        guide.setWordWrap(True)
        guide.setStyleSheet("color: #8b949e; font-size: 11px;")
        pts_layout.addWidget(guide)

        self.single_marker_checkbox = QCheckBox("単一マーカー移動モード（ステージ現在値入力・自動符号反転）")
        self.single_marker_checkbox.setChecked(False)
        pts_layout.addWidget(self.single_marker_checkbox)

        self.points_table = QTableWidget(0, 4)
        self.points_table.setHorizontalHeaderLabels(["画素 u (px)", "画素 v (px)", "ステージ X (µm)", "ステージ Y (µm)"])
        self.points_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        pts_layout.addWidget(self.points_table)

        btn_row = QHBoxLayout()
        self.add_row_btn = QPushButton("点を追加")
        self.remove_row_btn = QPushButton("選択行を削除")
        self.compute_btn = QPushButton("変換行列を計算")
        self.compute_btn.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: white; font-weight: bold; padding: 6px 12px; }"
        )
        btn_row.addWidget(self.add_row_btn)
        btn_row.addWidget(self.remove_row_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.compute_btn)
        pts_layout.addLayout(btn_row)
        root.addWidget(pts_group, stretch=1)

        m0 = cal.pixel_to_stage_matrix
        self.result_label = QLabel(
            f"現在値: M = [[{m0[0][0]:.4f}, {m0[0][1]:.4f}], [{m0[1][0]:.4f}, {m0[1][1]:.4f}]] µm/px "
            f"| スケール ≈ {cal.um_per_px():.4f} µm/px"
        )
        self.result_label.setWordWrap(True)
        root.addWidget(self.result_label)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        root.addWidget(self.button_box)

        # 既存の校正行列から初期 3 点を復元（レーザー中心のみ変更しても既存行列を保持）
        u0, v0 = cal.laser_center_px
        for du, dv in ((0.0, 0.0), (100.0, 0.0), (0.0, 100.0)):
            sx, sy = cal.pixel_to_stage_um(u0 + du, v0 + dv, 0.0, 0.0)
            self.add_point_row(u0 + du, v0 + dv, sx, sy)

        self.add_row_btn.clicked.connect(
            lambda: self.add_point_row(self.u_laser_spin.value(), self.v_laser_spin.value(), 0.0, 0.0)
        )
        self.remove_row_btn.clicked.connect(self._remove_selected_row)
        self.compute_btn.clicked.connect(self._on_compute_clicked)
        self.button_box.accepted.connect(self._on_accept)
        self.button_box.rejected.connect(self.reject)

    @property
    def calibration_model(self) -> CalibrationModel:
        return self._calibration_model

    def add_point_row(self, u: float, v: float, x_um: float, y_um: float) -> None:
        row = self.points_table.rowCount()
        self.points_table.insertRow(row)
        for col, val in enumerate((u, v, x_um, y_um)):
            item = QTableWidgetItem(f"{val:.4f}")
            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.points_table.setItem(row, col, item)

    def _remove_selected_row(self) -> None:
        row = self.points_table.currentRow()
        if row >= 0:
            self.points_table.removeRow(row)

    def _read_points(self) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        px_pts: list[tuple[float, float]] = []
        st_pts: list[tuple[float, float]] = []
        sign = -1.0 if self.single_marker_checkbox.isChecked() else 1.0
        for r in range(self.points_table.rowCount()):
            vals = []
            for c in range(4):
                it = self.points_table.item(r, c)
                raw = it.text().strip() if it is not None else ""
                if not raw:
                    raise ValueError(f"対応点テーブルの {r + 1} 行目・{c + 1} 列目が空欄です。数値を入力してください。")
                val = float(raw)
                if not math.isfinite(val):
                    raise ValueError(f"対応点テーブルの {r + 1} 行目・{c + 1} 列目に有限でない値があります: {raw}")
                vals.append(val)
            px_pts.append((vals[0], vals[1]))
            st_pts.append((sign * vals[2], sign * vals[3]))
        return px_pts, st_pts

    def compute_calibration(self) -> CalibrationModel:
        px_pts, st_pts = self._read_points()
        model = ScatterStitcher.calibrate_affine_from_points(
            pixel_points=px_pts,
            stage_points=st_pts,
            laser_center_px=(self.u_laser_spin.value(), self.v_laser_spin.value()),
            image_shape=(self._calibration_model.image_height_px, self._calibration_model.image_width_px),
        )
        self._calibration_model = model
        m = model.pixel_to_stage_matrix
        self.result_label.setText(
            f"計算完了: M = [[{m[0][0]:.4f}, {m[0][1]:.4f}], [{m[1][0]:.4f}, {m[1][1]:.4f}]] µm/px  "
            f"| スケール ≈ {model.um_per_px():.4f} µm/px"
        )
        return model

    def _on_compute_clicked(self) -> None:
        try:
            self.compute_calibration()
        except Exception as exc:
            QMessageBox.warning(self, "キャリブレーションエラー", str(exc))

    def _on_accept(self) -> None:
        try:
            self.compute_calibration()
            self.accept()
        except Exception as exc:
            QMessageBox.warning(self, "キャリブレーションエラー", str(exc))
