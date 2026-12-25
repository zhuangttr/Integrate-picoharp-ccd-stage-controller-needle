"""Python supervisor & NDJSON IPC bridge for the compiled native StageBtHub.exe (BLE GATT + WebSocket)."""

from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.io.map_renderer import compute_display_contrast_bounds, downsample_max_for_display
from src.models import StitchedMap

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0


def detect_local_ipv4_addresses() -> list[tuple[str, str]]:
    """Return list of (label, ip) prioritizing Bluetooth PAN & Wi-Fi / LAN addresses."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    if os.name == "nt":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } | Select-Object InterfaceAlias, IPAddress | ConvertTo-Json -Compress",
                ],
                timeout=3,
                stderr=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW,
            ).decode("utf-8", errors="replace").strip()
            if out:
                parsed = json.loads(out)
                items = parsed if isinstance(parsed, list) else [parsed]
                for item in items:
                    alias = str(item.get("InterfaceAlias", "") or "").strip()
                    ip = str(item.get("IPAddress", "") or "").strip()
                    if ip and ip not in seen:
                        seen.add(ip)
                        found.append((alias or "LAN", ip))
        except Exception:
            pass

    if not found:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("8.8.8.8", 80))
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127.") and ip not in seen:
                    found.append(("LAN", ip))
                    seen.add(ip)
            finally:
                s.close()
        except Exception:
            pass

    if not found:
        found.append(("Localhost", "127.0.0.1"))

    # Sort Bluetooth PAN first (if connected), then Wi-Fi, then others
    def _rank(entry: tuple[str, str]) -> int:
        low = entry[0].lower()
        if "bluetooth" in low or "pan" in low:
            return 0
        if "wi-fi" in low or "wifi" in low or "wireless" in low:
            return 1
        return 2

    found.sort(key=_rank)
    return found


def ensure_native_hub_binary(project_root: Path) -> Path:
    """Locate StageBtHub.exe, building it via native Windows csc.exe if missing or outdated."""
    hub_dir = project_root / "native" / "StageBtHub"
    exe_path = hub_dir / "StageBtHub.exe"
    src_path = hub_dir / "StageBtHub.cs"
    build_ps1 = hub_dir / "build.ps1"

    need_build = (not exe_path.is_file()) or (
        src_path.is_file() and src_path.stat().st_mtime > exe_path.stat().st_mtime + 1.0
    )
    if need_build and build_ps1.is_file() and os.name == "nt":
        logger.info("Building native x64 StageBtHub.exe...")
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(build_ps1)],
            capture_output=True,
            timeout=30,
            creationflags=_CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace") + proc.stdout.decode("utf-8", errors="replace")
            raise RuntimeError(f"StageBtHub.exe build failed: {err.strip()}")

    if not exe_path.is_file():
        raise FileNotFoundError(f"Native hub binary not found: {exe_path}")
    return exe_path


class NativeMobileHubBridge:
    """Manages StageBtHub.exe lifecycle, NDJSON state push, image caches, and inbound commands."""

    def __init__(
        self,
        project_root: Path,
        on_command: Callable[[str, dict[str, Any]], None],
        on_status: Callable[[dict[str, Any]], None],
    ) -> None:
        self._project_root = Path(project_root)
        self._on_command = on_command
        self._on_status = on_status
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._running: bool = False
        self._port: int = 8765
        self._token: str = ""
        self._ble_state: str = "stopped"
        self._ble_detail: str = ""
        self._ws_clients: int = 0
        self._ble_clients: int = 0
        self._cache_dir = Path(tempfile.mkdtemp(prefix="qd_bt_hub_"))
        self._map_png_path = self._cache_dir / "map.png"
        self._cam_jpg_path = self._cache_dir / "camera.jpg"

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running and self._proc is not None and self._proc.poll() is None

    @property
    def port(self) -> int:
        return self._port

    @property
    def token(self) -> str:
        return self._token

    @property
    def ble_state(self) -> str:
        return self._ble_state

    @property
    def ble_detail(self) -> str:
        return self._ble_detail

    def start(self, port: int = 8765, token: str = "", ble_enabled: bool = True) -> dict[str, Any]:
        with self._lock:
            if self.is_running:
                return self.status_dict()

            exe_path = ensure_native_hub_binary(self._project_root)
            html_path = self._project_root / "src" / "mobile" / "mobile_ui.html"
            use_token = str(token or "").strip() or secrets.token_urlsafe(8)
            cmd = [
                str(exe_path),
                "--port",
                str(int(port)),
                "--token",
                use_token,
                "--html",
                str(html_path),
            ]
            if not ble_enabled:
                cmd.append("--no-ble")

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_CREATE_NO_WINDOW,
            )
            assert proc.stdout is not None

            # Wait for the single-line "ready" or "fatal" handshake
            first_line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
            if not first_line:
                err_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                try:
                    proc.terminate()
                except Exception:
                    pass
                raise RuntimeError(f"StageBtHub failed to start: {err_out.strip() or 'no output'}")

            msg = json.loads(first_line)
            if msg.get("type") == "fatal":
                try:
                    proc.terminate()
                except Exception:
                    pass
                raise RuntimeError(str(msg.get("error", "StageBtHub startup error")))

            self._proc = proc
            self._running = True
            self._port = int(msg.get("port", port))
            self._token = use_token
            self._ble_state = str(msg.get("ble_state", "unknown"))
            self._ble_detail = str(msg.get("ble_detail", ""))
            self._ws_clients = 0
            self._ble_clients = 0

            self._reader_thread = threading.Thread(
                target=self._stdout_loop, args=(proc,), name="StageBtHubReader", daemon=True
            )
            self._reader_thread.start()
            return self.status_dict()

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._running = False
            self._ws_clients = 0
            self._ble_clients = 0
            self._ble_state = "stopped"
            self._ble_detail = "停止中"

        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b'{"type":"shutdown"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def status_dict(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "port": self._port,
            "token": self._token,
            "ble_state": self._ble_state,
            "ble_detail": self._ble_detail,
            "ws_clients": self._ws_clients,
            "ble_clients": self._ble_clients,
        }

    def _send_ipc(self, payload: dict[str, Any]) -> None:
        with self._lock:
            proc = self._proc
            if not self._running or proc is None or proc.poll() is not None or proc.stdin is None:
                return
            try:
                raw = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                proc.stdin.write(raw)
                proc.stdin.flush()
            except Exception:
                logger.exception("Failed writing IPC message to StageBtHub")

    def push_state(self, state_data: dict[str, Any]) -> None:
        self._send_ipc({"type": "state", "data": state_data})

    def update_map_image(self, stitched_map: Optional[StitchedMap]) -> bool:
        """Render StitchedMap to fast display PNG and notify StageBtHub to load it into RAM."""
        if stitched_map is None or stitched_map.image is None or stitched_map.image.size == 0:
            self._send_ipc({"type": "map_png", "path": ""})
            return False
        try:
            disp = downsample_max_for_display(stitched_map.image, max_dim=2048)
            vmin, vmax = compute_display_contrast_bounds(
                stitched_map.image, bit_depth=getattr(stitched_map, "bit_depth", None)
            )
            span = max(float(vmax) - float(vmin), 1e-6)
            norm = np.clip((disp.astype(np.float32) - float(vmin)) / span, 0.0, 1.0)
            u8 = np.round(norm * 255.0).astype(np.uint8)
            # Flip vertically so image top aligns with +Y stage coordinate on HTML Canvas
            u8_flip = np.flipud(u8)
            ok, enc = cv2.imencode(".png", u8_flip)
            if not ok:
                return False
            tmp = self._map_png_path.with_suffix(".tmp")
            tmp.write_bytes(enc.tobytes())
            os.replace(tmp, self._map_png_path)
            self._send_ipc({"type": "map_png", "path": str(self._map_png_path)})
            return True
        except Exception:
            logger.exception("Failed encoding mobile map PNG")
            return False

    def update_camera_frame(self, raw_image: Optional[np.ndarray], bit_depth: Optional[int] = None) -> bool:
        """Encode latest ThorCam preview frame as compact JPEG and cache in StageBtHub RAM."""
        if raw_image is None or raw_image.size == 0:
            return False
        try:
            img = np.asarray(raw_image)
            h, w = img.shape[:2]
            if max(h, w) > 960:
                scale = 960.0 / float(max(h, w))
                img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            vmin, vmax = compute_display_contrast_bounds(img, bit_depth=bit_depth)
            span = max(float(vmax) - float(vmin), 1e-6)
            u8 = np.round(np.clip((img.astype(np.float32) - float(vmin)) / span, 0.0, 1.0) * 255.0).astype(np.uint8)
            ok, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return False
            tmp = self._cam_jpg_path.with_suffix(".tmp")
            tmp.write_bytes(enc.tobytes())
            os.replace(tmp, self._cam_jpg_path)
            self._send_ipc({"type": "cam_jpg", "path": str(self._cam_jpg_path)})
            return True
        except Exception:
            logger.exception("Failed encoding mobile camera JPEG")
            return False

    def _stdout_loop(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                txt = raw_line.decode("utf-8", errors="replace").strip()
                if not txt:
                    continue
                try:
                    msg = json.loads(txt)
                except Exception:
                    continue
                mtype = msg.get("type")
                if mtype == "cmd":
                    src = str(msg.get("source", "ws"))
                    payload = msg.get("payload")
                    if isinstance(payload, dict):
                        try:
                            self._on_command(src, payload)
                        except Exception:
                            logger.exception("Mobile hub command callback failed")
                elif mtype == "hub_status":
                    self._ws_clients = int(msg.get("ws_clients", 0))
                    self._ble_clients = int(msg.get("ble_clients", 0))
                    self._ble_state = str(msg.get("ble_state", self._ble_state))
                    self._ble_detail = str(msg.get("ble_detail", self._ble_detail))
                    try:
                        self._on_status(self.status_dict())
                    except Exception:
                        logger.exception("Mobile hub status callback failed")
        finally:
            with self._lock:
                if self._proc is proc:
                    self._running = False
            try:
                self._on_status(self.status_dict())
            except Exception:
                pass
