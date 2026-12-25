from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class HardwareError(RuntimeError):
    """Raised when a hardware device fails to connect or respond."""


class SafetyInterlockError(RuntimeError):
    """Raised when a motion command violates a safety interlock (e.g., needle not retracted)."""


class EmergencyStopError(RuntimeError):
    """Raised when execution is aborted due to an emergency stop."""


class ExcitationMode(str, Enum):
    CW = "cw"
    PULSED = "pulsed"


class WorkflowPhase(str, Enum):
    IDLE = "idle"
    DISPENSING = "dispensing"
    WAIT_RED_LASER = "wait_red_laser"
    SCATTER_SCANNING = "scatter_scanning"
    SPOT_DETECTION = "spot_detection"
    WAIT_EXCITATION_LASER = "wait_excitation_laser"
    ALIGNING = "aligning"
    G2_SCREENING = "g2_screening"
    G2_DEEP_MEASURE = "g2_deep_measure"
    COMPLETED = "completed"
    PAUSED = "paused"
    STOPPED = "stopped"
    ERROR = "error"


class SpotStatus(str, Enum):
    DETECTED = "detected"
    ALIGNING = "aligning"
    SCREENING = "screening"
    SINGLE_PHOTON = "single_photon"
    MULTI_PHOTON = "multi_photon"
    LOW_SIGNAL = "low_signal"
    SKIPPED = "skipped"
    ERROR = "error"


@dataclass(frozen=True)
class StagePoint:
    x_um: float
    y_um: float


@dataclass
class DispenseTarget:
    index: int
    x_um: float
    y_um: float
    drop_um: float = 200.0
    dwell_ms: int = 100
    drops: int = 1
    label: str = ""
    status: str = "pending"


@dataclass
class CalibrationModel:
    """Affine calibration mapping ThorCam pixels to FC-401 stage coordinates (um).

    Convention:
      When the stage is at (sx, sy), an object seen at camera pixel (u, v)
      will move to the excitation laser center (u_laser, v_laser) when the stage
      moves to:
          target_xy = current_stage_xy + M @ ([u, v] - [u_laser, v_laser])
    """

    laser_center_px: tuple[float, float] = (320.0, 240.0)
    pixel_to_stage_matrix: tuple[tuple[float, float], tuple[float, float]] = (
        (0.10, 0.0),
        (0.0, 0.10),
    )
    image_width_px: int = 640
    image_height_px: int = 480

    def pixel_to_stage_um(
        self,
        u_px: float,
        v_px: float,
        current_stage_x_um: float,
        current_stage_y_um: float,
    ) -> tuple[float, float]:
        du = float(u_px) - self.laser_center_px[0]
        dv = float(v_px) - self.laser_center_px[1]
        m = self.pixel_to_stage_matrix
        dx = m[0][0] * du + m[0][1] * dv
        dy = m[1][0] * du + m[1][1] * dv
        return (current_stage_x_um + dx, current_stage_y_um + dy)

    def stage_to_pixel(
        self,
        target_x_um: float,
        target_y_um: float,
        current_stage_x_um: float,
        current_stage_y_um: float,
    ) -> tuple[float, float]:
        m = np.array(self.pixel_to_stage_matrix, dtype=np.float64)
        det = float(np.linalg.det(m))
        if not np.isfinite(det) or abs(det) < 1e-18:
            raise ValueError(
                f"CalibrationModel pixel_to_stage_matrix is singular or non-finite (det={det:.3e})."
            )
        inv_m = np.linalg.inv(m)
        dxy = np.array(
            [target_x_um - current_stage_x_um, target_y_um - current_stage_y_um],
            dtype=np.float64,
        )
        duv = inv_m @ dxy
        return (
            float(self.laser_center_px[0] + duv[0]),
            float(self.laser_center_px[1] + duv[1]),
        )

    def fov_um(self) -> tuple[float, float]:
        m = np.array(self.pixel_to_stage_matrix, dtype=np.float64)
        wx = float(np.hypot(m[0, 0], m[1, 0]) * self.image_width_px)
        hy = float(np.hypot(m[0, 1], m[1, 1]) * self.image_height_px)
        return (wx, hy)

    def um_per_px(self) -> float:
        m = np.array(self.pixel_to_stage_matrix, dtype=np.float64)
        sx = float(np.hypot(m[0, 0], m[1, 0]))
        sy = float(np.hypot(m[0, 1], m[1, 1]))
        return 0.5 * (sx + sy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "laser_center_px": list(self.laser_center_px),
            "pixel_to_stage_matrix": [list(row) for row in self.pixel_to_stage_matrix],
            "image_width_px": self.image_width_px,
            "image_height_px": self.image_height_px,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationModel":
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError(
                f"Calibration config must be a JSON object, got {type(data).__name__}."
            )
        raw_mat = data.get("pixel_to_stage_matrix")
        mat = [[0.10, 0.0], [0.0, 0.10]] if raw_mat is None else raw_mat
        if (
            not isinstance(mat, (list, tuple))
            or len(mat) != 2
            or not all(isinstance(row, (list, tuple)) and len(row) == 2 for row in mat)
        ):
            raise ValueError(f"pixel_to_stage_matrix must be a 2x2 matrix, got {mat!r}.")
        raw_lc = data.get("laser_center_px")
        lc = [320.0, 240.0] if raw_lc is None else raw_lc
        if not isinstance(lc, (list, tuple)) or len(lc) != 2:
            raise ValueError(f"laser_center_px must be a 2-element sequence, got {lc!r}.")
        raw_w = data.get("image_width_px")
        raw_h = data.get("image_height_px")
        return cls(
            laser_center_px=(float(lc[0]), float(lc[1])),
            pixel_to_stage_matrix=(
                (float(mat[0][0]), float(mat[0][1])),
                (float(mat[1][0]), float(mat[1][1])),
            ),
            image_width_px=640 if raw_w is None else int(raw_w),
            image_height_px=480 if raw_h is None else int(raw_h),
        )


@dataclass
class CameraFrame:
    image: np.ndarray
    stage_x_um: float
    stage_y_um: float
    exposure_ms: float
    timestamp: float
    bit_depth: int = 16


@dataclass
class StitchedMap:
    image: np.ndarray
    x_min_um: float
    x_max_um: float
    y_min_um: float
    y_max_um: float
    um_per_px: float
    tile_count: int = 1
    mode: str = "red_scatter"
    bit_depth: int = 16

    def stage_to_map_px(self, x_um: float, y_um: float) -> tuple[float, float]:
        if not np.isfinite(self.um_per_px) or self.um_per_px <= 0.0:
            raise ValueError(f"StitchedMap.um_per_px must be positive and finite, got {self.um_per_px}.")
        px_x = (x_um - self.x_min_um) / self.um_per_px
        px_y = (y_um - self.y_min_um) / self.um_per_px
        return (float(px_x), float(px_y))

    def map_px_to_stage(self, px_x: float, px_y: float) -> tuple[float, float]:
        x_um = self.x_min_um + px_x * self.um_per_px
        y_um = self.y_min_um + px_y * self.um_per_px
        return (float(x_um), float(y_um))


@dataclass
class G2Result:
    tau_ns: np.ndarray
    g2_values: np.ndarray
    g2_fit: np.ndarray
    g2_zero: float
    g2_zero_err: float
    lifetime_ns: float
    is_single_photon: bool
    decision: str  # "single_photon" | "multi_photon" | "inconclusive" | "low_signal"
    acquisition_time_s: float
    total_coincidences: int
    ch0_cps: float
    ch1_cps: float
    excitation_mode: ExcitationMode = ExcitationMode.CW
    histogram_counts: np.ndarray | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "g2_zero": round(float(self.g2_zero), 4),
            "g2_zero_err": round(float(self.g2_zero_err), 4),
            "lifetime_ns": round(float(self.lifetime_ns), 3),
            "is_single_photon": bool(self.is_single_photon),
            "decision": self.decision,
            "acquisition_time_s": round(float(self.acquisition_time_s), 2),
            "total_coincidences": int(self.total_coincidences),
            "ch0_cps": round(float(self.ch0_cps), 1),
            "ch1_cps": round(float(self.ch1_cps), 1),
            "excitation_mode": self.excitation_mode.value,
        }


@dataclass
class AlignResult:
    success: bool
    initial_x_um: float
    initial_y_um: float
    aligned_x_um: float
    aligned_y_um: float
    peak_cps: float
    samples_taken: int
    elapsed_s: float
    reason: str = ""


@dataclass
class ScatterSpot:
    spot_id: int
    stage_x_um: float
    stage_y_um: float
    map_px_x: float
    map_px_y: float
    scatter_intensity: float
    fwhm_um: float
    status: SpotStatus = SpotStatus.DETECTED
    aligned_x_um: float | None = None
    aligned_y_um: float | None = None
    peak_count_rate_cps: float = 0.0
    g2_result: G2Result | None = None
    notes: str = ""

    @property
    def best_x_um(self) -> float:
        return self.aligned_x_um if self.aligned_x_um is not None else self.stage_x_um

    @property
    def best_y_um(self) -> float:
        return self.aligned_y_um if self.aligned_y_um is not None else self.stage_y_um

    def to_dict(self) -> dict[str, Any]:
        return {
            "spot_id": self.spot_id,
            "stage_x_um": round(float(self.stage_x_um), 4),
            "stage_y_um": round(float(self.stage_y_um), 4),
            "map_px_x": round(float(self.map_px_x), 2),
            "map_px_y": round(float(self.map_px_y), 2),
            "scatter_intensity": round(float(self.scatter_intensity), 2),
            "fwhm_um": round(float(self.fwhm_um), 3),
            "status": self.status.value,
            "aligned_x_um": round(float(self.aligned_x_um), 4) if self.aligned_x_um is not None else None,
            "aligned_y_um": round(float(self.aligned_y_um), 4) if self.aligned_y_um is not None else None,
            "peak_count_rate_cps": round(float(self.peak_count_rate_cps), 1),
            "g2_summary": self.g2_result.to_summary_dict() if self.g2_result is not None else None,
            "notes": self.notes,
        }


@dataclass
class RegisteredPoint:
    """User-registered XY stage coordinate point (synced between mobile remote and PC GUI)."""

    point_id: int
    label: str
    x_um: float
    y_um: float
    note: str = ""
    source: str = "mobile"  # "mobile" | "pc"
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": int(self.point_id),
            "label": str(self.label),
            "x_um": round(float(self.x_um), 4),
            "y_um": round(float(self.y_um), 4),
            "note": str(self.note),
            "source": str(self.source),
            "created_at": str(self.created_at),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegisteredPoint":
        return cls(
            point_id=int(data.get("point_id", 1)),
            label=str(data.get("label", "") or f"P{int(data.get('point_id', 1))}"),
            x_um=float(data.get("x_um", 0.0)),
            y_um=float(data.get("y_um", 0.0)),
            note=str(data.get("note", "") or ""),
            source=str(data.get("source", "mobile") or "mobile"),
            created_at=str(data.get("created_at", "") or ""),
        )


@dataclass
class WorkflowProgress:
    phase: WorkflowPhase
    message: str
    current_index: int = 0
    total_items: int = 0
    stage_x_um: float = 0.0
    stage_y_um: float = 0.0
    ch0_cps: float = 0.0
    ch1_cps: float = 0.0
    single_photon_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)
