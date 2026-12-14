from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.models import CalibrationModel, ExcitationMode


@dataclass
class StageConfig:
    port: str = "COM12"
    baudrate: int = 9600
    um_per_pulse: float = 0.01  # 10 nm/pulse (100,000 pulses/mm; 10x対物+5.2um/px実測一致)
    x_min_um: float = -15000.0
    x_max_um: float = 15000.0
    y_min_um: float = -15000.0
    y_max_um: float = 15000.0
    backlash_um: float = 0.0
    settle_ms: int = 150
    command_delay_ms: int = 600  # FC-401 全シリアル命令間の最小待機時間 (ms; 標準 0.6s)
    move_go_delay_ms: int = 600  # a:w -> q: -> g 各ステップ間の待機時間 (ms; 標準 0.6s)
    poll_interval_ms: int = 600  # 移動完了待ち q: ポーリング間隔 (ms; 標準 0.6s)
    simulation: bool = True


@dataclass
class DispenserConfig:
    enabled: bool = True
    port: str = "COM13"
    baudrate: int = 38400
    default_drop_um: float = 200.0
    default_dwell_ms: int = 100
    default_drops: int = 1
    simulation: bool = True


@dataclass
class CameraConfig:
    exposure_ms: float = 30.0
    gain: float = 1.0
    width_px: int = 640
    height_px: int = 480
    overlap_ratio: float = 0.20
    simulation: bool = True


@dataclass
class PicoHarpConfig:
    device_index: int = 0
    acquisition_mode: str = "t2"  # "t2" (TTTR two-sided g2, recommended) or "histogram"
    t2_window_ns: float = 600.0  # +/-600 ns correlation window (paper spec)
    t2_bin_ns: float = 1.0  # 1 ns offline bin width (paper spec)
    t2_offset_ps: int = 0  # optional Ch1-Ch0 cable delay compensation in T2 mode
    resolution_ps: int = 256  # used in histogram mode
    ch0_cfd_level_mv: int = 30
    ch0_cfd_zero_mv: int = 20
    ch1_cfd_level_mv: int = 30
    ch1_cfd_zero_mv: int = 20
    ch1_offset_ps: int = 50000  # physical cable delay on Stop channel (histogram mode)
    sync_divider: int = 1  # MUST stay 1 ("None") for photon correlation!
    excitation_mode: str = ExcitationMode.CW.value
    pulse_period_ns: float = 12.5
    simulation: bool = True


@dataclass
class ScanAndAlignConfig:
    # Step 1: Dispense grid
    enable_dispense_step: bool = True
    dispense_origin_x_um: float = 0.0
    dispense_origin_y_um: float = 0.0
    dispense_rows: int = 2
    dispense_cols: int = 3
    dispense_pitch_x_um: float = 40.0
    dispense_pitch_y_um: float = 40.0

    # Step 2: Red laser scatter scan
    scan_mode: str = "bounds"  # "tile_grid" (adjacent N x M around current pos) or "bounds" (X/Y min..max)
    scan_tiles_x: int = 3
    scan_tiles_y: int = 1
    scan_anchor: str = "center"  # "center" | "right" (0..+N-1) | "left" (0..-(N-1))
    auto_calibrate_before_scan: bool = False
    cal_step_um: float = 20.0
    scan_x_min_um: float = -30.0
    scan_x_max_um: float = 110.0
    scan_y_min_um: float = -30.0
    scan_y_max_um: float = 70.0
    spot_sigma_threshold: float = 5.0
    min_spot_separation_um: float = 3.0
    max_candidates: int = 50

    # Step 3: Auto-align
    align_search_radius_um: float = 1.5
    align_coarse_step_um: float = 0.25
    align_fine_step_um: float = 0.05
    min_signal_cps: float = 1500.0

    # Step 4: g(2) sequential screening
    screen_chunk_s: float = 3.0
    screen_max_s: float = 15.0
    deep_measure_s: float = 30.0
    single_photon_threshold: float = 0.50
    early_reject_threshold: float = 0.72
    confidence_z: float = 2.0

    # Manual optical switching pauses
    pause_for_red_laser: bool = True
    pause_for_excitation_laser: bool = True


@dataclass
class AppConfig:
    stage: StageConfig = field(default_factory=StageConfig)
    dispenser: DispenserConfig = field(default_factory=DispenserConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    picoharp: PicoHarpConfig = field(default_factory=PicoHarpConfig)
    workflow: ScanAndAlignConfig = field(default_factory=ScanAndAlignConfig)
    calibration: CalibrationModel = field(default_factory=CalibrationModel)
    output_root: str = "sessions"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": asdict(self.stage),
            "dispenser": asdict(self.dispenser),
            "camera": asdict(self.camera),
            "picoharp": asdict(self.picoharp),
            "workflow": asdict(self.workflow),
            "calibration": self.calibration.to_dict(),
            "output_root": self.output_root,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        return cls(
            stage=StageConfig(**data.get("stage", {})),
            dispenser=DispenserConfig(**data.get("dispenser", {})),
            camera=CameraConfig(**data.get("camera", {})),
            picoharp=PicoHarpConfig(**data.get("picoharp", {})),
            workflow=ScanAndAlignConfig(**data.get("workflow", {})),
            calibration=CalibrationModel.from_dict(data.get("calibration", {})),
            output_root=str(data.get("output_root", "sessions")),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AppConfig":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)
