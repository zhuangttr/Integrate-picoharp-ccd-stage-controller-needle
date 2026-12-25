from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

from src.models import CalibrationModel, ExcitationMode

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


def _build_dataclass(dc_cls: type[_T], raw: Any, section_name: str) -> _T:
    """Construct a config dataclass safely, ignoring unknown keys and handling JSON null."""
    if raw is None:
        return dc_cls()
    if not isinstance(raw, dict):
        raise ValueError(
            f"Config section '{section_name}' must be a JSON object, got {type(raw).__name__}."
        )
    valid_keys = {f.name for f in fields(dc_cls)}
    unknown = sorted(k for k in raw.keys() if k not in valid_keys)
    if unknown:
        logger.warning(
            "Ignoring unknown config key(s) in '%s': %s",
            section_name,
            ", ".join(unknown),
        )
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return dc_cls(**filtered)


@dataclass
class StageConfig:
    port: str = "COM12"
    baudrate: int = 9600
    um_per_pulse: float = 0.01  # 10 nm/pulse (100,000 pulses/mm; 10x対物+5.2um/px実測一致)
    pulse_quantum: int = 0  # 0=自動50nm刻み(0.01um/pulse時5パルス単位; FC-401実機は5の倍数以外のa:wをCOMMAND ER)
    x_min_um: float = -15000.0
    x_max_um: float = 15000.0
    y_min_um: float = -15000.0
    y_max_um: float = 15000.0
    backlash_um: float = 0.0
    settle_ms: int = 60
    command_delay_ms: int = 40  # FC-401 全シリアル命令間の最小待機時間 (ms; 実測下限 20 ms, 安全最速 40 ms)
    move_go_delay_ms: int = 50  # a:w -> q: -> g 各ステップ間の待機時間 (ms; 安全最速 50 ms)
    poll_interval_ms: int = 50  # 移動完了待ち q: ポーリング間隔 (ms; 安全最速 50 ms)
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
    hist_offset_ns: int = 0  # hardware PH_SetOffset (ns) for histogram / lifetime mode
    ch0_cfd_level_mv: int = 30
    ch0_cfd_zero_mv: int = 20
    ch1_cfd_level_mv: int = 30
    ch1_cfd_zero_mv: int = 20
    ch1_offset_ps: int = 50000  # physical cable delay on Stop channel (histogram mode)
    sync_divider: int = 1  # MUST stay 1 ("None") for photon correlation!
    sync_offset_ps: int = 0  # optional PH_SetSyncOffset (-99999..99999 ps)
    lifetime_sync_divider: int = 1  # 1/2/4/8 allowed ONLY in interactive TCSPC lifetime mode
    excitation_mode: str = ExcitationMode.CW.value
    pulse_period_ns: float = 12.5
    simulation: bool = True


@dataclass
class CounterConfig:
    enabled: bool = True
    simulation: bool = True
    board_id: int = 0
    gate_time_code: int = 12  # 100 ms (C8855-01 hardware code)
    transfer_mode: int = 1  # 1=Single, 2=Block
    num_gates: int = 2
    trigger_mode: int = 0  # 0=Software, 1=External
    dark_cps: float = 0.0
    use_for_alignment: bool = False


@dataclass
class MobileRemoteConfig:
    enabled: bool = True
    port: int = 8765
    auto_start: bool = False
    ble_enabled: bool = True
    token: str = ""  # Empty = auto-generate per session
    points_file: str = "registered_points.json"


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
    scan_mode: str = "bounds"  # "auto_full_x" (stage limits B/A) | "tile_grid" | "bounds"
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
    fiber_band_only: bool = False  # True = 横方向ファイバー帯のみ高速検出（背景ゴミ除去）
    fiber_band_half_px: int = 120  # ファイバー中心からの上下半幅 (px)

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
    counter: CounterConfig = field(default_factory=CounterConfig)
    mobile: MobileRemoteConfig = field(default_factory=MobileRemoteConfig)
    workflow: ScanAndAlignConfig = field(default_factory=ScanAndAlignConfig)
    calibration: CalibrationModel = field(default_factory=CalibrationModel)
    output_root: str = "sessions"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": asdict(self.stage),
            "dispenser": asdict(self.dispenser),
            "camera": asdict(self.camera),
            "picoharp": asdict(self.picoharp),
            "counter": asdict(self.counter),
            "mobile": asdict(self.mobile),
            "workflow": asdict(self.workflow),
            "calibration": self.calibration.to_dict(),
            "output_root": self.output_root,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be a JSON object, got {type(data).__name__}.")
        raw_cal = data.get("calibration")
        raw_out = data.get("output_root", "sessions")
        cfg = cls(
            stage=_build_dataclass(StageConfig, data.get("stage"), "stage"),
            dispenser=_build_dataclass(DispenserConfig, data.get("dispenser"), "dispenser"),
            camera=_build_dataclass(CameraConfig, data.get("camera"), "camera"),
            picoharp=_build_dataclass(PicoHarpConfig, data.get("picoharp"), "picoharp"),
            counter=_build_dataclass(CounterConfig, data.get("counter"), "counter"),
            mobile=_build_dataclass(MobileRemoteConfig, data.get("mobile"), "mobile"),
            workflow=_build_dataclass(ScanAndAlignConfig, data.get("workflow"), "workflow"),
            calibration=CalibrationModel.from_dict({} if raw_cal is None else raw_cal),
            output_root="sessions" if raw_out is None else str(raw_out),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Validate critical config invariants and normalize sync_divider=1."""
        st = self.stage
        if not math.isfinite(st.um_per_pulse) or st.um_per_pulse <= 0.0:
            raise ValueError(f"stage.um_per_pulse must be positive and finite, got {st.um_per_pulse}")
        if int(st.pulse_quantum) < 0:
            raise ValueError(f"stage.pulse_quantum must be >= 0, got {st.pulse_quantum}")
        if st.baudrate <= 0:
            raise ValueError(f"stage.baudrate must be positive, got {st.baudrate}")
        if not (math.isfinite(st.x_min_um) and math.isfinite(st.x_max_um) and st.x_min_um < st.x_max_um):
            raise ValueError(f"stage X soft limits must be finite with x_min_um < x_max_um, got [{st.x_min_um}, {st.x_max_um}]")
        if not (math.isfinite(st.y_min_um) and math.isfinite(st.y_max_um) and st.y_min_um < st.y_max_um):
            raise ValueError(f"stage Y soft limits must be finite with y_min_um < y_max_um, got [{st.y_min_um}, {st.y_max_um}]")
        if not math.isfinite(st.backlash_um) or st.backlash_um < 0.0:
            raise ValueError(f"stage.backlash_um must be non-negative and finite, got {st.backlash_um}")
        for name in ("settle_ms", "command_delay_ms", "move_go_delay_ms", "poll_interval_ms"):
            if getattr(st, name) < 0:
                raise ValueError(f"stage.{name} must be non-negative, got {getattr(st, name)}")

        dp = self.dispenser
        if dp.baudrate <= 0:
            raise ValueError(f"dispenser.baudrate must be positive, got {dp.baudrate}")
        if not math.isfinite(dp.default_drop_um) or dp.default_drop_um <= 0.0:
            raise ValueError(f"dispenser.default_drop_um must be positive and finite, got {dp.default_drop_um}")
        if dp.default_dwell_ms < 0:
            raise ValueError(f"dispenser.default_dwell_ms must be non-negative, got {dp.default_dwell_ms}")
        if dp.default_drops < 1:
            raise ValueError(f"dispenser.default_drops must be >= 1, got {dp.default_drops}")

        cam = self.camera
        if not math.isfinite(cam.exposure_ms) or cam.exposure_ms <= 0.0:
            raise ValueError(f"camera.exposure_ms must be positive and finite, got {cam.exposure_ms}")
        if not math.isfinite(cam.overlap_ratio) or not (0.0 <= cam.overlap_ratio < 1.0):
            raise ValueError(f"camera.overlap_ratio must be in [0, 1), got {cam.overlap_ratio}")
        if cam.width_px < 1 or cam.height_px < 1:
            raise ValueError(f"camera dimensions must be >= 1, got {cam.width_px}x{cam.height_px}")

        ph = self.picoharp
        if not math.isfinite(ph.t2_window_ns) or ph.t2_window_ns <= 0.0:
            raise ValueError(f"picoharp.t2_window_ns must be positive and finite, got {ph.t2_window_ns}")
        if not math.isfinite(ph.t2_bin_ns) or ph.t2_bin_ns <= 0.0:
            raise ValueError(f"picoharp.t2_bin_ns must be positive and finite, got {ph.t2_bin_ns}")
        if ph.resolution_ps <= 0:
            raise ValueError(f"picoharp.resolution_ps must be positive, got {ph.resolution_ps}")
        if not math.isfinite(ph.pulse_period_ns) or ph.pulse_period_ns <= 0.0:
            raise ValueError(f"picoharp.pulse_period_ns must be positive and finite, got {ph.pulse_period_ns}")
        if int(ph.sync_divider) != 1:
            logger.warning("Normalizing picoharp.sync_divider=%s to 1 (None).", ph.sync_divider)
            ph.sync_divider = 1
        if int(ph.lifetime_sync_divider) not in (1, 2, 4, 8):
            ph.lifetime_sync_divider = 1

        ct = self.counter
        if not math.isfinite(ct.dark_cps) or ct.dark_cps < 0.0:
            raise ValueError(f"counter.dark_cps must be non-negative and finite, got {ct.dark_cps}")
        if int(ct.transfer_mode) not in (1, 2):
            ct.transfer_mode = 1
        if int(ct.trigger_mode) not in (0, 1):
            ct.trigger_mode = 0
        if int(ct.num_gates) < 1:
            ct.num_gates = 2

        mb = self.mobile
        if not (0 <= int(mb.port) <= 65535):
            mb.port = 8765

        wf = self.workflow
        for name in ("screen_chunk_s", "screen_max_s", "cal_step_um", "align_search_radius_um", "align_coarse_step_um", "align_fine_step_um"):
            val = float(getattr(wf, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"workflow.{name} must be positive and finite, got {val}")
        if not math.isfinite(wf.deep_measure_s) or wf.deep_measure_s < 0.0:
            raise ValueError(f"workflow.deep_measure_s must be non-negative and finite, got {wf.deep_measure_s}")
        for name in ("dispense_rows", "dispense_cols", "scan_tiles_x", "scan_tiles_y", "max_candidates"):
            if int(getattr(wf, name)) < 1:
                raise ValueError(f"workflow.{name} must be >= 1, got {getattr(wf, name)}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    @classmethod
    def load(cls, path: Path, require_exists: bool = False) -> "AppConfig":
        if not path.exists():
            if require_exists:
                raise FileNotFoundError(f"Config file not found: {path}")
            return cls()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return cls.from_dict(data)
