from __future__ import annotations

import importlib
import os
import platform
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import AppConfig


@dataclass(frozen=True)
class CheckItem:
    """単一の環境診断項目結果。"""

    category: str
    name: str
    status: str  # "OK" | "WARN" | "NG" | "SKIP"
    detail: str
    hint: str = ""


@dataclass
class DiagnosticReport:
    """新規PC導入・実機接続診断の結果レポート。"""

    items: list[CheckItem] = field(default_factory=list)
    detected_stage_port: str | None = None
    detected_dispenser_port: str | None = None

    @property
    def has_errors(self) -> bool:
        return any(item.status == "NG" for item in self.items)

    def format_text(self) -> str:
        lines = [
            "============================================================",
            " QD Single-Photon Finder — 環境・実機ドライバ診断レポート",
            "============================================================",
        ]
        for item in self.items:
            lines.append(f"[{item.status:4s}] ({item.category}) {item.name}: {item.detail}")
            if item.hint:
                lines.append(f"       -> 対処: {item.hint}")
        lines.append("------------------------------------------------------------")
        lines.append(
            f"推定ポート: FC-401={self.detected_stage_port or '未検出'} / "
            f"SC-210={self.detected_dispenser_port or '未検出'}"
        )
        summary = "異常あり（[NG] 項目を解消してください）" if self.has_errors else "必須要件 OK"
        lines.append(f"総合判定: {summary}")
        lines.append("============================================================")
        return "\n".join(lines)


class EnvironmentChecker:
    """新規PCへの導入確認・ドライバ/DLL検出・安全な読み取り専用疎通チェックを行うクラス。"""

    REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("cv2", "opencv-python"),
        ("matplotlib", "matplotlib"),
        ("PySide6", "PySide6"),
        ("PIL", "Pillow"),
        ("serial", "pyserial"),
        ("pytest", "pytest"),
    )

    DCX_DLL_CANDIDATES: tuple[Path, ...] = (
        Path(r"C:\Windows\System32\uc480_64.dll"),
        Path(r"C:\Program Files\Thorlabs\Scientific Imaging\DCx Camera Support\Develop\Lib\uc480_64.dll"),
        Path(r"C:\Program Files\Thorlabs\Scientific Imaging\ThorCam\uc480_64.dll"),
        Path(r"C:\Program Files (x86)\Thorlabs\Scientific Imaging\DCx Camera Support\Develop\Lib\uc480_64.dll"),
        Path(r"C:\Program Files (x86)\Thorlabs\Scientific Imaging\ThorCam\uc480_64.dll"),
    )

    PICOHARP_DLL_CANDIDATES: tuple[Path, ...] = (
        Path(r"C:\Windows\System32\phlib64.dll"),
        Path(r"C:\Program Files\PicoQuant\PicoHarp 300\phlib64.dll"),
        Path(r"C:\Program Files\PicoQuant\PicoHarp 300 v3.0\phlib64.dll"),
        Path(r"C:\Program Files\PicoQuant\PicoHarp 300 Software\phlib64.dll"),
        Path(r"C:\Program Files\PicoQuant\PHLib\phlib64.dll"),
        Path(r"C:\Program Files\PicoQuant\PH300-PHLibv30\demos\64\c\TTTRmode\PHLib64.dll"),
        Path(r"C:\Program Files (x86)\PicoQuant\PicoHarp 300\phlib64.dll"),
    )

    PNP_ERROR_KEYWORDS: tuple[str, ...] = (
        "picoharp",
        "pqusb",
        "thor",
        "uc480",
        "ids",
        "usb",
        "serial",
        "prolific",
        "ftdi",
        "07aa",
        "0557",
        "067b",
        "0403",
        "1313",
        "1409",
        "0e0d",
    )

    TSI_ZIP_PATH: Path = Path(
        r"C:\Program Files\Thorlabs\Scientific Imaging\Scientific Camera Support\Scientific_Camera_Interfaces.zip"
    )

    @staticmethod
    def match_serial_ports(port_entries: list[tuple[str, str, str]]) -> tuple[str | None, str | None]:
        """(device, description, hwid) 一覧から FC-401 / SC-210 の候補 COM ポートを推定する。"""
        stage_port: str | None = None
        disp_port: str | None = None
        for dev, desc, hwid in port_entries:
            text = f"{desc} {hwid}".lower()
            if "bluetooth" in text or "bthenum" in text:
                continue
            if stage_port is None and any(k in text for k in ("aten", "0557:2008", "ftdi", "0403:")):
                stage_port = dev
                continue
            if disp_port is None and dev != stage_port and any(k in text for k in ("prolific", "corega", "07aa:002a", "067b:")):
                disp_port = dev
        return (stage_port, disp_port)

    def run_all(self, probe_hardware: bool = False) -> DiagnosticReport:
        report = DiagnosticReport()
        self._check_python(report)
        self._check_packages(report)
        self._check_external_dlls(report)
        self._check_com_ports(report)
        self._check_windows_pnp_errors(report)
        self._check_windows_hvci(report)
        if probe_hardware:
            self._probe_connected_hardware(report)
        return report

    def generate_recommended_config(
        self,
        report: DiagnosticReport,
        output_path: Path,
        force_hardware: bool = False,
    ) -> Path:
        """診断結果（自動検出した COM ポート・DLL 等）を反映した初期 config.json を生成する。

        ``force_hardware=False`` の場合、ポートまたは DLL が未検出の機器は安全のため
        ``simulation=True`` のままにする。
        """
        cfg = AppConfig()
        camera_detected = any(
            item.status == "OK"
            and item.category in ("DLL", "SDK")
            and any(k in item.name.lower() for k in ("thorcam", "uc480", "thorlabs_tsi_sdk"))
            for item in report.items
        )
        picoharp_detected = any(
            item.status == "OK"
            and item.category == "DLL"
            and any(k in item.name.lower() for k in ("picoharp", "phlib"))
            for item in report.items
        )
        cfg.stage.simulation = not (force_hardware or bool(report.detected_stage_port))
        cfg.dispenser.simulation = not (force_hardware or bool(report.detected_dispenser_port))
        cfg.camera.simulation = not (force_hardware or camera_detected)
        cfg.picoharp.simulation = not (force_hardware or picoharp_detected)
        if report.detected_stage_port:
            cfg.stage.port = report.detected_stage_port
        if report.detected_dispenser_port:
            cfg.dispenser.port = report.detected_dispenser_port
        cfg.workflow.scan_mode = "tile_grid"
        cfg.workflow.scan_tiles_x = 5
        cfg.workflow.scan_tiles_y = 1
        cfg.workflow.auto_calibrate_before_scan = True
        cfg.workflow.cal_step_um = 20.0
        cfg.workflow.enable_dispense_step = bool(force_hardware or report.detected_dispenser_port)
        cfg.camera.overlap_ratio = 0.10
        cfg.save(output_path)
        return output_path

    def _check_python(self, report: DiagnosticReport) -> None:
        ver = sys.version_info
        bits = struct.calcsize("P") * 8
        ver_str = f"{ver.major}.{ver.minor}.{ver.micro} ({bits}-bit, {sys.executable})"
        if (ver.major, ver.minor) < (3, 10):
            report.items.append(
                CheckItem(
                    "Python",
                    "実行環境",
                    "NG",
                    ver_str,
                    "Python 3.10 以上 (64-bit) をインストールして仮想環境を再作成してください。",
                )
            )
        elif bits != 64:
            report.items.append(
                CheckItem(
                    "Python",
                    "実行環境",
                    "NG",
                    ver_str,
                    "64-bit 版 Python (3.10+) を使用してください（uc480_64.dll / phlib64.dll は 64-bit 専用）。",
                )
            )
        else:
            report.items.append(CheckItem("Python", "実行環境", "OK", ver_str))

    def _check_packages(self, report: DiagnosticReport) -> None:
        missing: list[str] = []
        for mod_name, pip_name in self.REQUIRED_PACKAGES:
            try:
                importlib.import_module(mod_name)
            except Exception:
                missing.append(pip_name)
        if not missing:
            report.items.append(CheckItem("Python", "必須パッケージ", "OK", "全 8 パッケージ導入済み"))
        else:
            report.items.append(
                CheckItem(
                    "Python",
                    "必須パッケージ",
                    "NG",
                    f"未導入: {', '.join(missing)}",
                    "pip install -r requirements.txt を実行してください。",
                )
            )

        try:
            importlib.import_module("thorlabs_tsi_sdk")
            report.items.append(CheckItem("SDK", "thorlabs_tsi_sdk", "OK", "導入済み（TSI系カメラ対応）"))
        except Exception:
            hint = (
                f"{self.TSI_ZIP_PATH} から導入可能（DCC1545M など DCx 系は uc480_64.dll のみでも動作します）"
                if self.TSI_ZIP_PATH.exists()
                else "TSI 系カメラを使う場合のみ Thorlabs Scientific Imaging SDK から導入してください。"
            )
            report.items.append(CheckItem("SDK", "thorlabs_tsi_sdk", "WARN", "未導入（DCxカメラは動作可能）", hint))

    def _check_external_dlls(self, report: DiagnosticReport) -> None:
        dcx_hit = next((p for p in self.DCX_DLL_CANDIDATES if p.exists()), None)
        if dcx_hit is not None:
            report.items.append(CheckItem("DLL", "ThorCam DCx (uc480_64.dll)", "OK", str(dcx_hit)))
        else:
            report.items.append(
                CheckItem(
                    "DLL",
                    "ThorCam DCx (uc480_64.dll)",
                    "WARN",
                    "未検出",
                    "Thorlabs ThorCam / DCx Camera Software をインストールしてください。",
                )
            )

        ph_hit = next((p for p in self.PICOHARP_DLL_CANDIDATES if p.exists()), None)
        if ph_hit is not None:
            report.items.append(CheckItem("DLL", "PicoHarp 300 (phlib64.dll)", "OK", str(ph_hit)))
        else:
            report.items.append(
                CheckItem(
                    "DLL",
                    "PicoHarp 300 (phlib64.dll)",
                    "WARN",
                    "未検出",
                    "PicoQuant PicoHarp 300 ソフトウェア v3.0 および Windows 11 対応ドライバを導入してください。",
                )
            )

    def _check_com_ports(self, report: DiagnosticReport) -> None:
        try:
            import serial.tools.list_ports as lp

            raw_ports = [(p.device, p.description or "", p.hwid or "") for p in lp.comports()]
        except Exception as exc:
            report.items.append(CheckItem("COM", "シリアルポート列挙", "WARN", f"取得失敗: {exc}"))
            return

        usb_ports = [p for p in raw_ports if "bluetooth" not in (p[1] + p[2]).lower() and "bthenum" not in p[2].lower()]
        stage_port, disp_port = self.match_serial_ports(raw_ports)
        report.detected_stage_port = stage_port
        report.detected_dispenser_port = disp_port

        if usb_ports:
            desc_list = ", ".join(f"{d} ({desc})" for d, desc, _ in usb_ports)
            report.items.append(CheckItem("COM", "USB シリアルポート", "OK", desc_list))
        else:
            report.items.append(
                CheckItem(
                    "COM",
                    "USB シリアルポート",
                    "WARN",
                    "USB-RS232 ポート未検出（シミュレーション動作のみ可能）",
                    "FC-401 / SC-210 の USB ケーブル接続とドライバ状態を確認してください。",
                )
            )

    def _check_windows_pnp_errors(self, report: DiagnosticReport) -> None:
        if platform.system().lower() != "windows":
            return
        kw_regex = "|".join(self.PNP_ERROR_KEYWORDS)
        cmd = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            f"$pat = '{kw_regex}'; "
            "Get-CimInstance Win32_PnPEntity -ErrorAction Stop | "
            "Where-Object { $_.ConfigManagerErrorCode -ne 0 } | "
            "ForEach-Object { \"$($_.Name) [Err=$($_.ConfigManagerErrorCode)] ($($_.DeviceID))\" } | "
            "Where-Object { $_ -imatch $pat } | "
            "Select-Object -First 8"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                check=False,
            )
        except Exception as exc:
            report.items.append(CheckItem("Driver", "Windows USBドライバ状態", "SKIP", f"PnP 状態確認をスキップ: {exc}"))
            return

        if proc.returncode != 0:
            err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout or "").splitlines() if ln.strip()]
            detail = err_lines[0] if err_lines else f"exit={proc.returncode}"
            report.items.append(
                CheckItem(
                    "Driver",
                    "Windows USBドライバ状態",
                    "SKIP",
                    f"PnP 状態確認に失敗 ({detail})",
                    "PowerShell / WMI (CIM) の実行権限を確認してください。",
                )
            )
            return

        relevant = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if relevant:
            report.items.append(
                CheckItem(
                    "Driver",
                    "Windows デバイス異常",
                    "WARN",
                    " / ".join(relevant[:4]),
                    "Err=28 はドライバ未導入、PicoHarp の Err=39 は Windows 11 メモリ整合性 OFF + Updated Driver が必要です（docs/DEVELOPMENT_HISTORY.md 参照）。",
                )
            )
        else:
            report.items.append(CheckItem("Driver", "Windows USBドライバ状態", "OK", "関連デバイスの異常コードなし"))

    def _check_windows_hvci(self, report: DiagnosticReport) -> None:
        if platform.system().lower() != "windows":
            return
        try:
            import winreg

            key_path = r"SYSTEM\CurrentControlSet\Control\DeviceGuard\Scenarios\HypervisorEnforcedCodeIntegrity"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                enabled, _ = winreg.QueryValueEx(key, "Enabled")
        except FileNotFoundError:
            report.items.append(CheckItem("Driver", "Windows メモリ整合性 (HVCI)", "OK", "未設定（無効）"))
            return
        except Exception as exc:
            report.items.append(
                CheckItem("Driver", "Windows メモリ整合性 (HVCI)", "SKIP", f"状態取得不可: {exc}")
            )
            return

        if int(enabled) == 1:
            report.items.append(
                CheckItem(
                    "Driver",
                    "Windows メモリ整合性 (HVCI)",
                    "WARN",
                    "有効 (Enabled=1) — PicoHarp 300 で Err=39 が発生する可能性があります",
                    "PicoHarp 300 使用時に Err=39 が出る場合は、Windows セキュリティ → コア分離 → メモリ整合性を OFF にして再起動し、Updated Windows Driver を適用してください。",
                )
            )
        else:
            report.items.append(CheckItem("Driver", "Windows メモリ整合性 (HVCI)", "OK", "無効 (Enabled=0)"))

    def _probe_connected_hardware(self, report: DiagnosticReport) -> None:
        """実機に対して安全な読み取り専用接続テストを実行（ステージ・ニードルは駆動しない）。"""
        from src.config import CameraConfig, DispenserConfig, PicoHarpConfig, StageConfig
        from src.drivers.dispenser_sc210 import DispenserSC210
        from src.drivers.picoharp300 import PicoHarp300Driver
        from src.drivers.stage_fc401 import StageFC401
        from src.drivers.thorcam import ThorCamDriver
        from src.models import CalibrationModel

        probes: list[tuple[str, Any]] = []
        if report.detected_stage_port:
            probes.append(("FC-401", StageFC401(StageConfig(port=report.detected_stage_port, simulation=False))))
        if report.detected_dispenser_port:
            probes.append(("SC-210", DispenserSC210(DispenserConfig(port=report.detected_dispenser_port, simulation=False))))
        probes.append(("ThorCam", ThorCamDriver(CameraConfig(simulation=False), CalibrationModel())))
        probes.append(("PicoHarp 300", PicoHarp300Driver(PicoHarpConfig(simulation=False))))

        for name, drv in probes:
            try:
                drv.connect()
                extra = ""
                if name == "FC-401":
                    x, y = drv.get_position_um()
                    extra = f" (現在地 {x:.2f}, {y:.2f} µm)"
                elif name == "ThorCam":
                    fr = drv.capture_frame(0.0, 0.0)
                    extra = f" ({fr.image.shape[1]}×{fr.image.shape[0]}px, max={int(fr.image.max())})"
                drv.disconnect()
                report.items.append(CheckItem("HW-Probe", name, "OK", f"接続・応答確認 OK{extra}"))
            except Exception as exc:
                try:
                    drv.disconnect()
                except Exception:
                    pass
                report.items.append(CheckItem("HW-Probe", name, "WARN", f"未接続または応答不可: {exc}"))
