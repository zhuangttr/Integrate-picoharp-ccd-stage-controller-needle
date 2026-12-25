from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from src.config import AppConfig
from src.gui.main_window import MainWindow


def _load_startup_config_with_path(args: argparse.Namespace) -> tuple[AppConfig, Path | None]:
    if args.config is not None:
        if not args.config.exists():
            raise FileNotFoundError(f"設定ファイルが見つかりません: {args.config}")
        resolved = args.config.resolve()
        return AppConfig.load(resolved), resolved

    local_cfg = Path("config.local.json").resolve()
    if local_cfg.exists():
        return AppConfig.load(local_cfg), local_cfg

    cfg = AppConfig()
    # Interactive GUI defaults: stage-limit auto-panorama (B/A) along horizontal fiber + auto-calibration
    cfg.workflow.scan_mode = "auto_full_x"
    cfg.workflow.scan_tiles_x = 5
    cfg.workflow.scan_tiles_y = 1
    cfg.workflow.scan_anchor = "center"
    cfg.workflow.auto_calibrate_before_scan = True
    cfg.workflow.cal_step_um = 20.0
    cfg.workflow.fiber_band_only = False
    cfg.workflow.fiber_band_half_px = 120
    cfg.workflow.max_candidates = 200
    cfg.camera.overlap_ratio = 0.05
    return cfg, None


def _load_startup_config(args: argparse.Namespace) -> AppConfig:
    cfg, _ = _load_startup_config_with_path(args)
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QD Single-Photon Finder GUI")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--sim", action="store_true", help="Force simulation mode on all devices")
    mode_group.add_argument("--hardware", action="store_true", help="Force real hardware mode on all devices")
    parser.add_argument("--config", type=Path, default=None, help="Path to config JSON file")
    args = parser.parse_args(argv)

    try:
        cfg, cfg_path = _load_startup_config_with_path(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.sim:
        cfg.stage.simulation = True
        cfg.dispenser.simulation = True
        cfg.camera.simulation = True
        cfg.picoharp.simulation = True
        cfg_path = None  # Never overwrite hardware config.local.json during --sim run
    elif args.hardware:
        cfg.stage.simulation = False
        cfg.dispenser.simulation = False
        cfg.camera.simulation = False
        cfg.picoharp.simulation = False

    app = QApplication(sys.argv)
    win = MainWindow(config=cfg, config_path=cfg_path)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
