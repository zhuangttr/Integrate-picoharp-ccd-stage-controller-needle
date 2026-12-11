from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from src.config import AppConfig
from src.gui.main_window import MainWindow


def main() -> int:
    parser = argparse.ArgumentParser(description="QD Single-Photon Finder GUI")
    parser.add_argument("--sim", action="store_true", help="Force simulation mode on all devices")
    parser.add_argument("--config", type=Path, default=None, help="Path to config JSON file")
    args = parser.parse_args()

    if args.config:
        cfg = AppConfig.load(args.config)
    else:
        cfg = AppConfig()
        # Interactive GUI defaults: exact adjacent 1-frame-at-a-time fiber-axis tiling + auto-calibration
        cfg.workflow.scan_mode = "tile_grid"
        cfg.workflow.scan_tiles_x = 5
        cfg.workflow.scan_tiles_y = 1
        cfg.workflow.scan_anchor = "center"
        cfg.workflow.auto_calibrate_before_scan = True
        cfg.workflow.cal_step_um = 20.0
        cfg.camera.overlap_ratio = 0.10
    if args.sim:
        cfg.stage.simulation = True
        cfg.dispenser.simulation = True
        cfg.camera.simulation = True
        cfg.picoharp.simulation = True

    app = QApplication(sys.argv)
    win = MainWindow(config=cfg)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
