from __future__ import annotations

from pathlib import Path

from src.config import AppConfig
from src.diagnostics.environment_checker import EnvironmentChecker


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
    report = checker.run_all(probe_hardware=False)
    assert not report.has_errors
    text = report.format_text()
    assert "環境・実機ドライバ診断レポート" in text

    report.detected_stage_port = "COM14"
    report.detected_dispenser_port = "COM13"
    out = checker.generate_recommended_config(report, tmp_path / "config.local.json")
    loaded = AppConfig.load(out)
    assert loaded.stage.port == "COM14"
    assert loaded.dispenser.port == "COM13"
    assert loaded.stage.um_per_pulse == 0.01
    assert loaded.stage.simulation is False
