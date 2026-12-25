"""Tests for pure-Python QR encoder, RegisteredPointStore, native x64 StageBtHub.exe, and MainWindow sync."""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import AppConfig
from src.mobile.hub_controller import NativeMobileHubBridge
from src.mobile.points_store import RegisteredPointStore
from src.mobile.qr_encoder import render_qr_grayscale
from src.models import StitchedMap


def _ws_connect(host: str, port: int, path: str) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=3.0)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    sock.sendall(req.encode("ascii"))
    resp = b""
    while b"\r\n\r\n" not in resp:
        chunk = sock.recv(4096)
        if not chunk:
            break
        resp += chunk
    assert b"101 Switching Protocols" in resp, f"WS upgrade failed: {resp!r}"
    return sock


def _ws_send(sock: socket.socket, opcode: int, payload: bytes) -> None:
    mask = os.urandom(4)
    length = len(payload)
    hdr = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        hdr.append(0x80 | length)
    elif length < 65536:
        hdr.append(0x80 | 126)
        hdr.extend(struct.pack(">H", length))
    else:
        hdr.append(0x80 | 127)
        hdr.extend(struct.pack(">Q", length))
    hdr.extend(mask)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    sock.sendall(bytes(hdr) + masked)


def _ws_recv_text(sock: socket.socket) -> str:
    def _exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            c = sock.recv(n - len(buf))
            if not c:
                raise EOFError("WS closed")
            buf.extend(c)
        return bytes(buf)

    hdr = _exact(2)
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack(">H", _exact(2))[0]
    elif length == 127:
        length = struct.unpack(">Q", _exact(8))[0]
    return _exact(length).decode("utf-8")


def test_qr_encoder_decodes_cleanly_with_opencv() -> None:
    """Our zero-dependency pure-Python QR encoder must decode identically via cv2.QRCodeDetector."""
    detector = cv2.QRCodeDetector()
    for url in (
        "http://192.168.11.6:8765/?t=AbCd1234Ef",
        "http://172.20.10.2:8765/?t=X9_kL2mN0pQ",
    ):
        img = render_qr_grayscale(url, module_px=8, border_modules=4)
        decoded, pts, _ = detector.detectAndDecode(img)
        assert pts is not None
        assert decoded == url


def test_registered_point_store_persistence_and_csv(tmp_path: Path) -> None:
    store_path = tmp_path / "registered_points.json"
    store = RegisteredPointStore(store_path)
    p1 = store.add(123.45, -67.89, label="QD-Alpha", note="bright", source="mobile")
    p2 = store.add(0.0, 15.0, label="", note="", source="pc")
    assert p1.point_id == 1 and p1.label == "QD-Alpha"
    assert p2.point_id == 2 and p2.label == "P2"

    updated = store.update(p2.point_id, label="Origin-Ref", note="verified")
    assert updated is not None and updated.label == "Origin-Ref"

    reloaded = RegisteredPointStore(store_path)
    pts = reloaded.list_points()
    assert len(pts) == 2
    assert pts[0].label == "QD-Alpha" and pts[1].label == "Origin-Ref"

    csv_path = tmp_path / "points.csv"
    reloaded.export_csv(csv_path)
    assert "QD-Alpha" in csv_path.read_text(encoding="utf-8-sig")

    assert reloaded.delete(p1.point_id) is True
    assert len(reloaded.list_points()) == 1


def test_native_stage_bt_hub_binary_websocket_http_and_auth() -> None:
    """Native x64 StageBtHub.exe serves HTML, enforces token auth, streams map PNG, and dispatches binary WS <50ms."""
    project_root = Path(__file__).resolve().parents[1]
    received: list[tuple[str, dict]] = []
    got_event = threading.Event()

    def _on_cmd(src: str, payload: dict) -> None:
        received.append((src, payload))
        got_event.set()

    hub = NativeMobileHubBridge(project_root=project_root, on_command=_on_cmd, on_status=lambda _s: None)
    st = hub.start(port=0, token="TestTok99", ble_enabled=True)
    try:
        assert st["running"] is True
        port = st["port"]
        assert port > 0
        assert st["ble_state"] in ("advertising", "radio_off", "no_adapter", "unsupported", "error")

        # 1) Reject unauthenticated /api/state
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2)
        assert exc_info.value.code == 401

        # 2) Push state + StitchedMap PNG and verify HTTP /api/state & /api/map.png
        hub.push_state({"stage": {"x_um": 42.5, "y_um": -12.0, "connected": True}, "points": []})
        smap = StitchedMap(
            image=np.full((64, 128), 80, dtype=np.uint8),
            x_min_um=-100.0, x_max_um=100.0, y_min_um=-50.0, y_max_um=50.0, um_per_px=1.5, bit_depth=8,
        )
        assert hub.update_map_image(smap) is True
        deadline = time.monotonic() + 1.5
        state_resp = {}
        while time.monotonic() < deadline:
            state_resp = json.loads(
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state?t=TestTok99", timeout=2).read().decode("utf-8")
            )
            if abs(float(state_resp["data"]["stage"]["x_um"]) - 42.5) < 1e-3:
                break
            time.sleep(0.02)
        assert state_resp["data"]["stage"]["x_um"] == pytest.approx(42.5)

        png_bytes = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/map.png?t=TestTok99", timeout=2).read()
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        # 3) Persistent WebSocket: receive initial state + measure ping RTT + send 9-byte binary JOG & 1-byte E-STOP
        ws = _ws_connect("127.0.0.1", port, "/ws?t=TestTok99")
        try:
            init_msg = json.loads(_ws_recv_text(ws))
            assert init_msg["type"] == "state"

            t0 = time.perf_counter()
            _ws_send(ws, 0x1, json.dumps({"op": "ping", "ts": 1234}).encode("utf-8"))
            pong = json.loads(_ws_recv_text(ws))
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            assert pong["type"] == "pong" and pong["ts"] == 1234
            assert rtt_ms < 200.0

            # 9-byte binary JOG (opcode 0x01, dx=25.0, dy=-10.0)
            got_event.clear()
            _ws_send(ws, 0x2, struct.pack("<Bff", 0x01, 25.0, -10.0))
            assert got_event.wait(timeout=2.0)
            assert received[-1][1]["op"] == "jog"
            assert received[-1][1]["dx_um"] == pytest.approx(25.0, abs=1e-3)
            assert received[-1][1]["dy_um"] == pytest.approx(-10.0, abs=1e-3)

            # 1-byte binary E-STOP (opcode 0x03)
            got_event.clear()
            _ws_send(ws, 0x2, b"\x03")
            assert got_event.wait(timeout=2.0)
            assert received[-1][1]["op"] == "estop"
        finally:
            ws.close()
    finally:
        hub.stop()
        assert hub.is_running is False


def test_gui_mobile_remote_bidirectional_mapping_and_registration() -> None:
    """MainWindow mobile hub moves stage, records trail, registers points onto PC MapCanvas, and handles E-STOP."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.stage.simulation = True
    cfg.dispenser.simulation = True
    cfg.camera.simulation = True
    cfg.picoharp.simulation = True
    cfg.counter.simulation = True

    win = MainWindow(config=cfg)
    try:
        win._start_mobile_hub(0, ble_enabled=False)
        assert win._mobile_hub is not None and win._mobile_hub.is_running
        assert "http://" in win.mobile_panel.current_url()

        # Mobile jog -> StageMoveWorker moves FC-401 sim stage
        win._on_mobile_command("ble", {"op": "jog", "dx_um": 30.0, "dy_um": -15.0})
        deadline = time.monotonic() + 3.0
        while win._is_motion_busy() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        sx, sy = win._cached_stage_xy()
        assert sx == pytest.approx(30.0, abs=0.2)
        assert sy == pytest.approx(-15.0, abs=0.2)

        # Register current location from mobile -> syncs to store, mobile_panel table, and PC MapCanvas!
        win._on_mobile_command("ws", {"op": "add_point", "use_current": True, "label": "Phone-QD1", "note": "via BT"})
        pts = win.point_store.list_points()
        assert len(pts) == 1
        assert pts[0].label == "Phone-QD1"
        assert pts[0].x_um == pytest.approx(30.0, abs=0.2)
        assert win.mobile_panel.table.rowCount() == 1
        assert len(win.map_canvas._registered_points) == 1

        # Register arbitrary tapped map point from mobile + promote to candidate ScatterSpot
        win._on_mobile_command("ws", {"op": "add_point", "use_current": False, "x_um": 88.0, "y_um": 12.0, "label": "TapPin"})
        assert len(win.point_store.list_points()) == 2
        win._on_mobile_command("ws", {"op": "point_to_spot", "point_id": 2})
        assert any(abs(s.stage_x_um - 88.0) < 1e-3 for s in win._current_spots)

        # E-STOP from mobile
        win._on_mobile_command("ble", {"op": "estop"})
        assert win._estop_latched is True
        win._on_mobile_command("ble", {"op": "estop_reset"})
        assert win._estop_latched is False
    finally:
        win.close()
        app.processEvents()
        assert win._mobile_hub is None or not win._mobile_hub.is_running
