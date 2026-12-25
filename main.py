from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from src.config import AppConfig
from src.core.workflow_engine import WorkflowEngine
from src.drivers.dispenser_sc210 import DispenserSC210
from src.drivers.picoharp300 import PicoHarp300Driver
from src.drivers.stage_fc401 import StageFC401
from src.drivers.thorcam import ThorCamDriver
from src.io.session_store import SessionStore
from src.models import SpotStatus
from src.sim_world import VirtualSampleWorld


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="QD Single-Photon Finder Headless CLI")
    parser.add_argument("--config", type=Path, default=None, help="Path to config JSON file")
    hw_mode = parser.add_mutually_exclusive_group()
    hw_mode.add_argument("--sim", action="store_true", help="Force simulation mode on all devices")
    hw_mode.add_argument("--hardware", action="store_true", help="Use real hardware devices")
    parser.add_argument("--no-dispense", action="store_true", help="Skip Step 1 needle dispensing")
    parser.add_argument("--mode", choices=("cw", "pulsed"), default=None, help="Excitation mode")
    parser.add_argument("--acq-mode", choices=("t2", "histogram"), default=None, help="PicoHarp acquisition mode")
    parser.add_argument("--t2-window", type=float, default=None, help="T2 correlation half-window in ns")
    parser.add_argument("--t2-bin", type=float, default=None, help="T2 bin width in ns")
    parser.add_argument("--output", type=Path, default=None, help="Output session root")
    args = parser.parse_args()

    if args.t2_window is not None and (not math.isfinite(args.t2_window) or args.t2_window <= 0.0):
        print(f"Error: --t2-window must be finite and positive, got {args.t2_window}.", file=sys.stderr)
        return 2
    if args.t2_bin is not None and (not math.isfinite(args.t2_bin) or args.t2_bin <= 0.0):
        print(f"Error: --t2-bin must be finite and positive, got {args.t2_bin}.", file=sys.stderr)
        return 2

    if args.config is not None:
        if not args.config.is_file():
            print(f"Error: Config file not found: {args.config}", file=sys.stderr)
            return 2
        cfg = AppConfig.load(args.config)
    else:
        local_cfg = Path("config.local.json")
        cfg = AppConfig.load(local_cfg) if local_cfg.is_file() else AppConfig()
    if args.output is not None:
        cfg.output_root = str(args.output)
    if args.mode is not None:
        cfg.picoharp.excitation_mode = args.mode
    if args.acq_mode is not None:
        cfg.picoharp.acquisition_mode = args.acq_mode
    if args.t2_window is not None:
        cfg.picoharp.t2_window_ns = float(args.t2_window)
    if args.t2_bin is not None:
        cfg.picoharp.t2_bin_ns = float(args.t2_bin)
    if args.no_dispense:
        cfg.workflow.enable_dispense_step = False
    cfg.workflow.pause_for_red_laser = False
    cfg.workflow.pause_for_excitation_laser = False
    if args.sim or args.hardware:
        sim_flag = bool(args.sim and not args.hardware)
        cfg.stage.simulation = sim_flag
        cfg.dispenser.simulation = sim_flag
        cfg.camera.simulation = sim_flag
        cfg.picoharp.simulation = sim_flag

    world = VirtualSampleWorld(seed=42)
    any_sim = cfg.stage.simulation or cfg.camera.simulation or cfg.picoharp.simulation
    sim_dispensing = cfg.workflow.enable_dispense_step and cfg.dispenser.enabled and cfg.dispenser.simulation
    if any_sim and not sim_dispensing:
        world.populate_default_sample()

    stage = StageFC401(cfg.stage, sim_world=world if cfg.stage.simulation else None, sim_time_scale=0.002)
    disp = DispenserSC210(cfg.dispenser, sim_world=world if cfg.dispenser.simulation else None, sim_time_scale=0.002)
    cam = ThorCamDriver(cfg.camera, cfg.calibration, sim_world=world if cfg.camera.simulation else None, seed=42)
    ph = PicoHarp300Driver(cfg.picoharp, sim_world=world if cfg.picoharp.simulation else None, sim_time_scale=0.005, seed=42)

    engine: WorkflowEngine | None = None
    try:
        for hw in (stage, disp, cam, ph):
            hw.connect()
        stage.set_needle_interlock(lambda: disp.needle_retracted)

        with SessionStore(Path(cfg.output_root)) as store:
            engine = WorkflowEngine(
                cfg,
                stage,
                disp,
                cam,
                ph,
                session_store=store,
                on_progress=lambda p: print(f"[{p.phase.value}] {p.message}"),
            )
            _, spots = engine.run_full_pipeline()
            store.flush(timeout=20.0)

            sp_spots = [s for s in spots if s.status == SpotStatus.SINGLE_PHOTON]
            print(f"\nFound {len(sp_spots)} single-photon emitter(s) out of {len(spots)} scatter spots:")
            for sp in sp_spots:
                g2 = sp.g2_result.g2_zero if sp.g2_result else float("nan")
                print(f"  Spot #{sp.spot_id}: ({sp.best_x_um:.2f}, {sp.best_y_um:.2f}) um | g2(0)={g2:.3f}")
            print(f"Annotated red-marker map saved to: {store.maps_dir / 'annotated_single_photon_map.png'}")
    except KeyboardInterrupt:
        print("\nInterrupted — issuing emergency stop.", file=sys.stderr)
        if engine is not None:
            engine.request_stop(emergency=True)
        else:
            for hw in (stage, disp):
                try:
                    hw.stop(emergency=True)
                except Exception:
                    pass
        return 130
    finally:
        for hw in (stage, disp, cam, ph):
            try:
                hw.disconnect()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
