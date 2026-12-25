from __future__ import annotations

import platform
import struct
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

from src.config import AppConfig
from src.diagnostics.environment_checker import CheckItem, DiagnosticReport, EnvironmentChecker


def test_environment_checker_port_matching_and_config_generation(tmp_path: Path) -> None:
    ports = [
        ("COM3", "Bluetooth リンク経由の標準シリアル (COM3)", "BTHENUM\\..."),
        ("COM14", "ATEN USB to Serial Bridge (COM14)", "USB VID:PID=0557:2008"),
        ("COM13", "Prolific USB-to-Serial Comm Port (COM13)", "USB VID:PID=07AA:002A"),
    ]
    stage_p, disp_p = EnvironmentChecker.match_serial_ports(ports)
    assert stage_p == "COM14"
    assert disp_p == "COM13"

    checker = EnvironmentChecker()
    with (
        patch.object(checker, "_check_packages", lambda r: r.items.append(CheckItem("Python", "必須パッケージ", "OK", "mocked"))),
        patch.object(checker, "_check_com_ports", lambda r: None),
        patch.object(checker, "_check_windows_pnp_errors", lambda r: r.items.append(CheckItem("Driver", "Windows USBドライバ状態", "OK", "mocked"))),
        patch.object(checker, "_check_windows_hvci", lambda r: r.items.append(CheckItem("Driver", "Windows メモリ整合性 (HVCI)", "OK", "mocked"))),
    ):
        report = checker.run_all(probe_hardware=False)
    assert not report.has_errors
    text = report.format_text()
    assert "環境・実機ドライバ診断レポート" in text

    partial_report = DiagnosticReport(
        detected_stage_port="COM14",
        detected_dispenser_port="COM13",
    )
    out = checker.generate_recommended_config(partial_report, tmp_path / "config.local.json")
    loaded = AppConfig.load(out)
    assert loaded.stage.port == "COM14"
    assert loaded.dispenser.port == "COM13"
    assert loaded.stage.um_per_pulse == 0.01
    assert loaded.stage.simulation is False
    assert loaded.dispenser.simulation is False
    # Undetected camera / PicoHarp stay in simulation mode by default
    assert loaded.camera.simulation is True
    assert loaded.picoharp.simulation is True

    # force_hardware=True overrides all four to simulation=False
    forced_out = checker.generate_recommended_config(
        partial_report,
        tmp_path / "config.forced.json",
        force_hardware=True,
    )
    forced = AppConfig.load(forced_out)
    assert forced.camera.simulation is False
    assert forced.picoharp.simulation is False

    # Detected DLL items enable real hardware for camera and PicoHarp
    full_report = DiagnosticReport(
        items=[
            CheckItem("DLL", "ThorCam DCx (uc480_64.dll)", "OK", r"C:\Windows\System32\uc480_64.dll"),
            CheckItem("DLL", "PicoHarp 300 (phlib64.dll)", "OK", r"C:\Windows\System32\phlib64.dll"),
        ],
        detected_stage_port="COM14",
        detected_dispenser_port="COM13",
    )
    full_loaded = AppConfig.load(checker.generate_recommended_config(full_report, tmp_path / "config.full.json"))
    assert full_loaded.camera.simulation is False
    assert full_loaded.picoharp.simulation is False


def test_match_serial_ports_no_duplicate_assignment() -> None:
    ports = [
        ("COM9", "ATEN Prolific USB-to-Serial Bridge", "USB VID:PID=0557:2008"),
        ("COM10", "Corega USB-Serial", "USB VID:PID=07AA:002A"),
    ]
    stage_p, disp_p = EnvironmentChecker.match_serial_ports(ports)
    assert stage_p == "COM9"
    assert disp_p == "COM10"

    single = [("COM9", "ATEN Prolific USB-to-Serial Bridge", "USB VID:PID=0557:2008")]
    stage_only, disp_only = EnvironmentChecker.match_serial_ports(single)
    assert stage_only == "COM9"
    assert disp_only is None


def test_check_windows_pnp_errors_failure_is_not_ok() -> None:
    checker = EnvironmentChecker()

    # Non-zero exit code must never be reported as OK
    fail_report = DiagnosticReport()
    failed_proc = subprocess.CompletedProcess(
        args=["powershell"],
        returncode=1,
        stdout="",
        stderr="Get-CimInstance : Access denied\n",
    )
    with (
        patch.object(platform, "system", return_value="Windows"),
        patch.object(subprocess, "run", return_value=failed_proc) as run_mock,
    ):
        checker._check_windows_pnp_errors(fail_report)
    assert len(fail_report.items) == 1
    assert fail_report.items[0].status == "SKIP"
    assert "Access denied" in fail_report.items[0].detail
    # Ensure UTF-8 encoding and filtering before Select-Object -First
    _, kwargs = run_mock.call_args
    assert kwargs.get("encoding") == "utf-8"
    cmd_str = run_mock.call_args[0][0][-1]
    assert cmd_str.index("-imatch") < cmd_str.index("Select-Object -First")
    assert "067b" in cmd_str and "1313" in cmd_str and "prolific" in cmd_str

    # Matching PnP error -> WARN
    warn_report = DiagnosticReport()
    warn_proc = subprocess.CompletedProcess(
        args=["powershell"],
        returncode=0,
        stdout="USB-Serial Controller D [Err=28] (USB\\VID_0557&PID_2008\\1)\n",
        stderr="",
    )
    with (
        patch.object(platform, "system", return_value="Windows"),
        patch.object(subprocess, "run", return_value=warn_proc),
    ):
        checker._check_windows_pnp_errors(warn_report)
    assert warn_report.items[0].status == "WARN"

    # Empty output with exit 0 -> OK
    ok_report = DiagnosticReport()
    ok_proc = subprocess.CompletedProcess(args=["powershell"], returncode=0, stdout="", stderr="")
    with (
        patch.object(platform, "system", return_value="Windows"),
        patch.object(subprocess, "run", return_value=ok_proc),
    ):
        checker._check_windows_pnp_errors(ok_report)
    assert ok_report.items[0].status == "OK"


def test_check_python_rejects_32bit() -> None:
    checker = EnvironmentChecker()
    report = DiagnosticReport()
    with patch.object(struct, "calcsize", return_value=4):
        checker._check_python(report)
    assert len(report.items) == 1
    assert report.items[0].status == "NG"
    assert "32-bit" in report.items[0].detail
    assert "64-bit" in report.items[0].hint


def test_check_windows_hvci_warns_when_enabled() -> None:
    checker = EnvironmentChecker()

    def _make_fake_winreg(enabled_value: int) -> types.ModuleType:
        mod = types.ModuleType("winreg")
        mod.HKEY_LOCAL_MACHINE = object()  # type: ignore[attr-defined]

        class _DummyKey:
            def __enter__(self) -> "_DummyKey":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        mod.OpenKey = lambda *_args, **_kwargs: _DummyKey()  # type: ignore[attr-defined]
        mod.QueryValueEx = lambda *_args, **_kwargs: (enabled_value, 4)  # type: ignore[attr-defined]
        return mod

    warn_report = DiagnosticReport()
    with (
        patch.object(platform, "system", return_value="Windows"),
        patch.dict(sys.modules, {"winreg": _make_fake_winreg(1)}),
    ):
        checker._check_windows_hvci(warn_report)
    assert len(warn_report.items) == 1
    assert warn_report.items[0].status == "WARN"
    assert "Err=39" in warn_report.items[0].detail

    ok_report = DiagnosticReport()
    with (
        patch.object(platform, "system", return_value="Windows"),
        patch.dict(sys.modules, {"winreg": _make_fake_winreg(0)}),
    ):
        checker._check_windows_hvci(ok_report)
    assert ok_report.items[0].status == "OK"


def test_dll_candidates_include_known_lab_paths() -> None:
    dcx_strs = {str(p) for p in EnvironmentChecker.DCX_DLL_CANDIDATES}
    assert r"C:\Program Files (x86)\Thorlabs\Scientific Imaging\ThorCam\uc480_64.dll" in dcx_strs
    assert r"C:\Program Files (x86)\Thorlabs\Scientific Imaging\DCx Camera Support\Develop\Lib\uc480_64.dll" in dcx_strs

    ph_strs = {str(p) for p in EnvironmentChecker.PICOHARP_DLL_CANDIDATES}
    assert r"C:\Program Files\PicoQuant\PH300-PHLibv30\demos\64\c\TTTRmode\PHLib64.dll" in ph_strs
    assert r"C:\Program Files\PicoQuant\PHLib\phlib64.dll" in ph_strs
    assert r"C:\Program Files\PicoQuant\PicoHarp 300 Software\phlib64.dll" in ph_strs
