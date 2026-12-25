"""PC-side GUI tab for Mobile Stage Remote Control (Native x64 BLE GATT + WebSocket Hub & Registered Points)."""

from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.config import MobileRemoteConfig
from src.mobile.hub_controller import detect_local_ipv4_addresses
from src.mobile.qr_encoder import render_qr_grayscale
from src.models import RegisteredPoint


class MobileRemotePanel(QWidget):
    """Controls the native StageBtHub.exe (BLE + WebSocket), displays QR/URL, and syncs registered points."""

    start_hub_requested = Signal(int, bool)  # port, ble_enabled
    stop_hub_requested = Signal()
    register_current_requested = Signal(str, str)  # label, note
    move_to_point_requested = Signal(int)  # point_id
    promote_point_requested = Signal(int)  # point_id
    delete_point_requested = Signal(int)  # point_id
    export_points_csv_requested = Signal()

    def __init__(self, config: MobileRemoteConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._config = config
        self._points: list[RegisteredPoint] = []
        self._running: bool = False
        self._port: int = int(config.port)
        self._token: str = ""
        self._ips: list[tuple[str, str]] = []
        self._build_ui()
        self.refresh_network_addresses()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # Top control bar
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.btn_start = QPushButton("▶ スマホ操作ハブ起動 (Native BLE + WS)")
        self.btn_start.setStyleSheet(
            "QPushButton { background-color: #238636; color: #ffffff; font-weight: bold; padding: 6px 12px; }"
            "QPushButton:hover { background-color: #2ea043; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.btn_start.clicked.connect(
            lambda: self.start_hub_requested.emit(int(self.port_spin.value()), self.ble_chk.isChecked())
        )

        self.btn_stop = QPushButton("■ 停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet(
            "QPushButton { background-color: #b62324; color: #ffffff; font-weight: bold; padding: 6px 10px; }"
            "QPushButton:hover { background-color: #da3633; }"
            "QPushButton:disabled { background-color: #161b22; color: #6e7681; }"
        )
        self.btn_stop.clicked.connect(self.stop_hub_requested.emit)

        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        self.port_spin.setValue(int(self._config.port))
        self.port_spin.setPrefix("Port: ")

        self.ble_chk = QCheckBox("BLE GATT 広告")
        self.ble_chk.setChecked(bool(self._config.ble_enabled))
        self.ble_chk.setToolTip("Windows Bluetooth ON 時にネイティブ BLE GATT サーバー (Service 7a4c0001) を起動します。")

        self.btn_refresh_ip = QPushButton("IP再取得")
        self.btn_refresh_ip.clicked.connect(self.refresh_network_addresses)

        bar.addWidget(self.btn_start)
        bar.addWidget(self.btn_stop)
        bar.addWidget(self.port_spin)
        bar.addWidget(self.ble_chk)
        bar.addWidget(self.btn_refresh_ip)
        bar.addStretch(1)
        root.addLayout(bar)

        # Middle split: Left QR + connection guide | Right Registered points table
        mid = QHBoxLayout()
        mid.setSpacing(10)

        # Left card: QR & Connection info
        left_card = QFrame()
        left_card.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        left_card.setFixedWidth(285)
        ll = QVBoxLayout(left_card)
        ll.setContentsMargins(10, 8, 10, 8)
        ll.setSpacing(6)

        self.lbl_ws_status = QLabel("● WebSocket: 停止中")
        self.lbl_ws_status.setStyleSheet("color: #8b949e; font-weight: bold; font-size: 11px; border: none;")
        self.lbl_ble_status = QLabel("● BLE GATT: 停止中")
        self.lbl_ble_status.setWordWrap(True)
        self.lbl_ble_status.setStyleSheet("color: #8b949e; font-weight: bold; font-size: 11px; border: none;")
        ll.addWidget(self.lbl_ws_status)
        ll.addWidget(self.lbl_ble_status)

        self.ip_combo = QComboBox()
        self.ip_combo.currentIndexChanged.connect(self._refresh_qr_and_url)
        ll.addWidget(self.ip_combo)

        self.qr_label = QLabel("起動すると QR コードを\nここに表示します")
        self.qr_label.setAlignment(Qt.AlignCenter)
        self.qr_label.setFixedSize(220, 220)
        self.qr_label.setStyleSheet(
            "background-color: #0d1117; color: #8b949e; border: 1px solid #30363d; border-radius: 6px; font-size: 11px;"
        )
        ll.addWidget(self.qr_label, alignment=Qt.AlignCenter)

        url_row = QHBoxLayout()
        self.url_edit = QLineEdit()
        self.url_edit.setReadOnly(True)
        self.url_edit.setPlaceholderText("http://<PC_IP>:8765/?t=...")
        self.btn_copy_url = QPushButton("コピー")
        self.btn_copy_url.setFixedWidth(56)
        self.btn_copy_url.clicked.connect(self._copy_url)
        url_row.addWidget(self.url_edit, stretch=1)
        url_row.addWidget(self.btn_copy_url)
        ll.addLayout(url_row)

        guide = QLabel(
            "【接続方法 (iPhone / Android 両対応)】\n"
            "① Bluetooth テザリング (PAN) または同じ Wi-Fi に接続し、上の QR をスマホカメラで開く → 超低遅延 WebSocket (<2ms) で全機能＋マップ表示。\n"
            "② Android Chrome / iOS Bluefy は画面上部の「🔵 BLE」ボタンで Windows BLE GATT へ直接接続（10B バイナリ超低遅延）。\n"
            "※ 接続できない時は Windows ファイアウォールで TCP ポート許可を確認してください。"
        )
        guide.setWordWrap(True)
        guide.setStyleSheet("color: #8b949e; font-size: 10px; border: none;")
        ll.addWidget(guide)
        ll.addStretch(1)
        mid.addWidget(left_card)

        # Right card: Registered points table (synced in real time with phone & MapCanvas)
        right_card = QFrame()
        right_card.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }")
        rl = QVBoxLayout(right_card)
        rl.setContentsMargins(10, 8, 10, 8)
        rl.setSpacing(6)

        hdr = QLabel("📍 登録地点一覧（スマホ ⇄ PC 広域散乱マップ 双方向リアルタイム同期）")
        hdr.setStyleSheet("color: #f0b72f; font-weight: bold; font-size: 12px; border: none;")
        rl.addWidget(hdr)

        add_row = QHBoxLayout()
        self.inp_label = QLineEdit()
        self.inp_label.setPlaceholderText("地点名 (空欄で P1..)")
        self.inp_note = QLineEdit()
        self.inp_note.setPlaceholderText("メモ (任意)")
        self.btn_reg_cur = QPushButton("📍 現在地を登録")
        self.btn_reg_cur.setStyleSheet(
            "QPushButton { background-color: #9e6a03; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #bb8009; }"
        )
        self.btn_reg_cur.clicked.connect(self._on_reg_current)
        add_row.addWidget(self.inp_label, stretch=1)
        add_row.addWidget(self.inp_note, stretch=2)
        add_row.addWidget(self.btn_reg_cur)
        rl.addLayout(add_row)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "地点名", "X (µm)", "Y (µm)", "メモ", "登録元"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.Stretch)
        hh.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        rl.addWidget(self.table, stretch=1)

        act_row = QHBoxLayout()
        self.btn_move = QPushButton("🎯 選択地点へ移動")
        self.btn_move.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: bold; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.btn_move.clicked.connect(self._on_move_selected)

        self.btn_promote = QPushButton("⭐ 輝点測定候補へ追加")
        self.btn_promote.clicked.connect(self._on_promote_selected)

        self.btn_csv = QPushButton("💾 CSV保存")
        self.btn_csv.clicked.connect(self.export_points_csv_requested.emit)

        self.btn_delete = QPushButton("🗑 削除")
        self.btn_delete.clicked.connect(self._on_delete_selected)

        act_row.addWidget(self.btn_move, stretch=2)
        act_row.addWidget(self.btn_promote, stretch=2)
        act_row.addWidget(self.btn_csv, stretch=1)
        act_row.addWidget(self.btn_delete, stretch=1)
        rl.addLayout(act_row)

        mid.addWidget(right_card, stretch=1)
        root.addLayout(mid, stretch=1)

    def refresh_network_addresses(self) -> None:
        self._ips = detect_local_ipv4_addresses()
        self.ip_combo.blockSignals(True)
        self.ip_combo.clear()
        for alias, ip in self._ips:
            self.ip_combo.addItem(f"{alias}: {ip}", ip)
        self.ip_combo.blockSignals(False)
        self._refresh_qr_and_url()

    def current_url(self) -> str:
        ip = str(self.ip_combo.currentData() or "127.0.0.1")
        if self._running and self._token:
            return f"http://{ip}:{self._port}/?t={self._token}"
        return ""

    def _refresh_qr_and_url(self) -> None:
        url = self.current_url()
        self.url_edit.setText(url)
        if not url:
            self.qr_label.setPixmap(QPixmap())
            self.qr_label.setText("起動すると QR コードを\nここに表示します")
            return
        try:
            qr_img = render_qr_grayscale(url, module_px=6, border_modules=3)
            h, w = qr_img.shape
            qimg = QImage(qr_img.data, w, h, w, QImage.Format_Grayscale8).copy()
            pix = QPixmap.fromImage(qimg).scaled(212, 212, Qt.KeepAspectRatio, Qt.FastTransformation)
            self.qr_label.setPixmap(pix)
        except Exception as exc:
            self.qr_label.setText(f"QR生成エラー:\n{exc}")

    def _copy_url(self) -> None:
        url = self.url_edit.text().strip()
        if url:
            QApplication.clipboard().setText(url)

    def update_hub_status(self, st: dict) -> None:
        self._running = bool(st.get("running", False))
        self._port = int(st.get("port", self._port))
        self._token = str(st.get("token", self._token) or "")
        self.btn_start.setEnabled(not self._running)
        self.btn_stop.setEnabled(self._running)
        self.port_spin.setEnabled(not self._running)
        self.ble_chk.setEnabled(not self._running)

        if self._running:
            ws_n = int(st.get("ws_clients", 0))
            self.lbl_ws_status.setText(f"● WebSocket (Native x64): 稼働中 Port {self._port} (接続 {ws_n} 台)")
            self.lbl_ws_status.setStyleSheet("color: #3fb950; font-weight: bold; font-size: 11px; border: none;")
        else:
            self.lbl_ws_status.setText("● WebSocket: 停止中")
            self.lbl_ws_status.setStyleSheet("color: #8b949e; font-weight: bold; font-size: 11px; border: none;")

        ble_st = str(st.get("ble_state", "stopped"))
        ble_det = str(st.get("ble_detail", ""))
        ble_n = int(st.get("ble_clients", 0))
        if ble_st == "advertising":
            self.lbl_ble_status.setText(f"● BLE GATT: 広告中 (接続 {ble_n} 台)")
            self.lbl_ble_status.setStyleSheet("color: #38bdf8; font-weight: bold; font-size: 11px; border: none;")
        elif ble_st == "radio_off":
            self.lbl_ble_status.setText("● BLE GATT: Bluetooth OFF (ON で自動起動)")
            self.lbl_ble_status.setStyleSheet("color: #f0b72f; font-weight: bold; font-size: 11px; border: none;")
        elif ble_st == "disabled":
            self.lbl_ble_status.setText("● BLE GATT: 無効")
            self.lbl_ble_status.setStyleSheet("color: #8b949e; font-weight: bold; font-size: 11px; border: none;")
        elif not self._running:
            self.lbl_ble_status.setText("● BLE GATT: 停止中")
            self.lbl_ble_status.setStyleSheet("color: #8b949e; font-weight: bold; font-size: 11px; border: none;")
        else:
            self.lbl_ble_status.setText(f"● BLE GATT: {ble_det or ble_st}")
            self.lbl_ble_status.setStyleSheet("color: #f0b72f; font-weight: bold; font-size: 11px; border: none;")

        self._refresh_qr_and_url()

    def update_points(self, points: Sequence[RegisteredPoint]) -> None:
        self._points = list(points)
        self.table.setRowCount(len(self._points))
        for r, p in enumerate(self._points):
            src_txt = "📱 スマホ" if p.source == "mobile" else "💻 PC"
            vals = [str(p.point_id), p.label, f"{p.x_um:.2f}", f"{p.y_um:.2f}", p.note, src_txt]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c in (0, 2, 3, 5):
                    item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, item)

    def _selected_point_id(self) -> Optional[int]:
        row = self.table.currentRow()
        if 0 <= row < len(self._points):
            return self._points[row].point_id
        return None

    def _on_reg_current(self) -> None:
        self.register_current_requested.emit(self.inp_label.text().strip(), self.inp_note.text().strip())
        self.inp_label.clear()
        self.inp_note.clear()

    def _on_move_selected(self) -> None:
        pid = self._selected_point_id()
        if pid is not None:
            self.move_to_point_requested.emit(pid)

    def _on_promote_selected(self) -> None:
        pid = self._selected_point_id()
        if pid is not None:
            self.promote_point_requested.emit(pid)

    def _on_delete_selected(self) -> None:
        pid = self._selected_point_id()
        if pid is not None:
            self.delete_point_requested.emit(pid)
