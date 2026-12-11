from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.ndimage import gaussian_filter

from src.models import CalibrationModel, EmergencyStopError


@dataclass(frozen=True)
class AutoCalibrationResult:
    calibration: CalibrationModel
    shift_x_px: tuple[float, float]
    shift_y_px: tuple[float, float]
    response_x: float
    response_y: float
    step_um: float
    fov_x_um: float
    fov_y_um: float


class AutoPixelCalibrator:
    """Automatic 1-click pixel-to-stage calibrator using energy-weighted FFT cross-correlation.

    Unlike phase-whitened correlation (which amplifies dark-frame sensor noise when only a few
    bright QD/scatter spots are visible), unwhitened zero-mean FFT cross-correlation weights
    pixels by signal energy, reliably tracking sparse bright spots as well as textured scenes.
    Enforces orthogonality and isotropic scale validation to prevent sheared/distorted maps.
    """

    @staticmethod
    def preprocess_for_correlation(image: np.ndarray) -> np.ndarray:
        """背景ムラ・固定パターンノイズを抑圧し、移動輝点の相関検出精度を高める前処理。"""
        arr = np.asarray(image, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        # 広いガウス背景差し引きで低周波の照明ムラを除去しつつ輝点エネルギーを保持
        smooth = gaussian_filter(arr, sigma=1.2)
        bg = gaussian_filter(arr, sigma=35.0)
        hp = smooth - bg
        hp -= float(np.median(hp))

        # 暗い背景に疎な輝点が点在する場合、背景の固定パターンノイズ床が相関値を希釈するため抑圧する
        mad_sigma = 1.4826 * float(np.median(np.abs(hp)))
        peak_pos = float(np.max(hp))
        noise_floor = max(3.5 * mad_sigma, 2.0)
        if peak_pos > max(6.0 * mad_sigma, 5.0):
            sparse = np.where(hp > noise_floor, hp - noise_floor, 0.0)
            if float(np.linalg.norm(sparse)) > 1e-6:
                return sparse
        return hp

    @staticmethod
    def _preprocess_for_correlation(image: np.ndarray) -> np.ndarray:
        return AutoPixelCalibrator.preprocess_for_correlation(image)

    @staticmethod
    def measure_pixel_shift(
        img_ref: np.ndarray,
        img_moved: np.ndarray,
        exclude_zero_radius_px: float = 0.0,
    ) -> tuple[tuple[float, float], float]:
        """Return ((du_px, dv_px), normalized_peak) where features moved from P0 to P0 + (du, dv)."""
        p0 = AutoPixelCalibrator.preprocess_for_correlation(img_ref)
        p1 = AutoPixelCalibrator.preprocess_for_correlation(img_moved)
        h, w = p0.shape

        norm0 = float(np.linalg.norm(p0))
        norm1 = float(np.linalg.norm(p1))
        if norm0 < 1e-6 or norm1 < 1e-6:
            return ((0.0, 0.0), 0.0)

        # Normalized unwhitened FFT cross-correlation: peak at (du, dv) where p1(x,y) ~ p0(x-du, y-dv)
        f0 = np.fft.rfft2(p0)
        f1 = np.fft.rfft2(p1)
        corr = np.fft.irfft2(f1 * np.conj(f0), s=(h, w))
        corr_norm = corr / (norm0 * norm1)

        # Limit search to realistic shift (< 45% of frame) to avoid wrap-around aliasing
        corr_shift = np.fft.fftshift(corr_norm)
        cy, cx = h // 2, w // 2
        ry = max(4, int(0.45 * h))
        rx = max(4, int(0.45 * w))
        roi = corr_shift[cy - ry : cy + ry + 1, cx - rx : cx + rx + 1].copy()

        # ステージ移動時はセンサー固有の静止ノイズ(0,0近傍)による誤ピークを除外する
        if exclude_zero_radius_px > 0.0:
            yy, xx = np.ogrid[-ry : ry + 1, -rx : rx + 1]
            roi[(xx * xx + yy * yy) < (exclude_zero_radius_px * exclude_zero_radius_px)] = -1.0

        peak_flat = int(np.argmax(roi))
        py, px = divmod(peak_flat, roi.shape[1])
        peak_val = float(roi[py, px])

        # Sub-pixel parabolic refinement around integer peak
        sub_y = 0.0
        sub_x = 0.0
        if 0 < py < roi.shape[0] - 1 and roi[py - 1, px] > -0.5 and roi[py + 1, px] > -0.5:
            denom_y = roi[py - 1, px] - 2.0 * roi[py, px] + roi[py + 1, px]
            if denom_y < -1e-12:
                sub_y = float(np.clip(0.5 * (roi[py - 1, px] - roi[py + 1, px]) / denom_y, -0.5, 0.5))
        if 0 < px < roi.shape[1] - 1 and roi[py, px - 1] > -0.5 and roi[py, px + 1] > -0.5:
            denom_x = roi[py, px - 1] - 2.0 * roi[py, px] + roi[py, px + 1]
            if denom_x < -1e-12:
                sub_x = float(np.clip(0.5 * (roi[py, px - 1] - roi[py, px + 1]) / denom_x, -0.5, 0.5))

        du = float((px - rx) + sub_x)
        dv = float((py - ry) + sub_y)
        return ((du, dv), peak_val)

    @staticmethod
    def _probe_axis_shift(
        stage: Any,
        camera: Any,
        sx0: float,
        sy0: float,
        img0: np.ndarray,
        axis: str,
        initial_step_um: float,
        min_shift_px: float,
        stop_event: threading.Event | None,
        on_frame: Callable[[np.ndarray, str], None] | None = None,
    ) -> tuple[tuple[float, float], tuple[float, float], float, float]:
        """Measure reliable (dS, dP, corr_peak, used_step) along 'x' or 'y'."""
        h, w = img0.shape[:2]
        max_useful_px = 0.40 * min(h, w)
        step_candidates = (initial_step_um, initial_step_um * 3.0, initial_step_um * 8.0)

        best: tuple[tuple[float, float], tuple[float, float], float, float] | None = None
        best_score = -1.0
        excl_r = max(2.0, min_shift_px * 0.8)

        for step in step_candidates:
            for sign in (1.0, -1.0):
                if stop_event is not None and stop_event.is_set():
                    raise EmergencyStopError("Auto calibration aborted by stop event.")
                tx = sx0 + sign * step if axis == "x" else sx0
                ty = sy0 + sign * step if axis == "y" else sy0
                sx1, sy1 = stage.move_abs_um(tx, ty, wait=True, stop_event=stop_event)
                f1 = camera.capture_frame(sx1, sy1)
                if on_frame is not None:
                    on_frame(f1.image, f"自動校正 {axis.upper()}軸テスト ({sign * step:+.1f} µm)")
                (du, dv), resp = AutoPixelCalibrator.measure_pixel_shift(
                    img0, f1.image, exclude_zero_radius_px=excl_r
                )
                mag = math.hypot(du, dv)
                if mag >= min_shift_px and resp > best_score:
                    best = ((sx1 - sx0, sy1 - sy0), (du, dv), resp, abs(step))
                    best_score = resp
                if 15.0 <= mag <= max_useful_px and resp >= 0.30:
                    return ((sx1 - sx0, sy1 - sy0), (du, dv), resp, abs(step))
                if mag >= 15.0 and resp >= 0.20:
                    break
            if best is not None and math.hypot(best[1][0], best[1][1]) >= 15.0 and best_score >= 0.25:
                break

        if best is None or best_score < 0.15:
            im_min = float(np.min(img0))
            im_med = float(np.median(img0))
            im_max = float(np.max(img0))
            raise RuntimeError(
                f"{axis.upper()}軸移動時の画像シフトを安定検出できませんでした (相関={best_score:.2f} / "
                f"基準画像 輝度 min={im_min:.0f}, med={im_med:.1f}, max={im_max:.0f})。"
                "「カメラ生画像」タブで輝点が画面中央に明るく写っているか確認してください。"
            )
        return best

    @staticmethod
    def _enforce_orthogonal_similarity(m_raw: np.ndarray) -> np.ndarray:
        """Validate orthogonality/isotropy and project M onto nearest exact similarity (scale * R)."""
        col0 = m_raw[:, 0]
        col1 = m_raw[:, 1]
        s0 = float(np.linalg.norm(col0))
        s1 = float(np.linalg.norm(col1))
        if s0 <= 1e-9 or s1 <= 1e-9:
            raise RuntimeError("校正行列のスケールがゼロです。")

        ratio = max(s0 / s1, s1 / s0)
        cos_ang = abs(float(np.dot(col0, col1) / (s0 * s1)))
        if ratio > 1.35 or cos_ang > 0.25:
            raise RuntimeError(
                f"自動校正結果が非直交・歪み大のため棄却しました "
                f"(縦横スケール比={ratio:.2f}, 直交ズレ cosθ={cos_ang:.2f})。"
                "輝点が画面中央に写った状態で校正移動幅を調整して再実行してください。"
            )

        # Nearest exact orthogonal similarity matrix via SVD (eliminates residual shear on square pixels)
        u_mat, singular_vals, vt_mat = np.linalg.svd(m_raw)
        iso_scale = float(0.5 * (singular_vals[0] + singular_vals[1]))
        return iso_scale * (u_mat @ vt_mat)

    @staticmethod
    def calibrate_live(
        stage: Any,
        camera: Any,
        current_calibration: CalibrationModel,
        step_um: float = 5.0,
        min_shift_px: float = 3.0,
        stop_event: threading.Event | None = None,
        on_frame: Callable[[np.ndarray, str], None] | None = None,
    ) -> AutoCalibrationResult:
        """Perform adaptive live calibration around current stage position and return to start."""
        step = float(step_um)
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError(f"step_um must be positive, got {step_um}")

        if stop_event is not None and stop_event.is_set():
            raise EmergencyStopError("Auto calibration aborted by stop event.")

        sx0, sy0 = stage.get_position_um()
        f0 = camera.capture_frame(sx0, sy0)
        if on_frame is not None:
            on_frame(f0.image, f"自動校正 基準画像 ({sx0:.1f}, {sy0:.1f}) µm")
        h, w = f0.image.shape[:2]

        try:
            ds_x, dp_x, resp_x, used_sx = AutoPixelCalibrator._probe_axis_shift(
                stage, camera, sx0, sy0, f0.image, "x", step, min_shift_px, stop_event, on_frame=on_frame
            )
            ds_y, dp_y, resp_y, used_sy = AutoPixelCalibrator._probe_axis_shift(
                stage, camera, sx0, sy0, f0.image, "y", step, min_shift_px, stop_event, on_frame=on_frame
            )
        finally:
            if stop_event is None or not stop_event.is_set():
                try:
                    stage.move_abs_um(sx0, sy0, wait=True, stop_event=stop_event)
                except Exception:
                    pass

        ds = np.array([[ds_x[0], ds_y[0]], [ds_x[1], ds_y[1]]], dtype=np.float64)
        dp = np.array([[dp_x[0], dp_y[0]], [dp_x[1], dp_y[1]]], dtype=np.float64)

        det_dp = float(np.linalg.det(dp))
        if abs(det_dp) < 1e-6:
            raise RuntimeError("X/Y 移動の画像シフトが独立に検出できませんでした（相関失敗）。")

        # Models convention: X_world = S + M @ (P - P_laser)  =>  dS = -M @ dP  =>  M = -dS @ inv(dP)
        m_raw = -ds @ np.linalg.inv(dp)
        m_mat = AutoPixelCalibrator._enforce_orthogonal_similarity(m_raw)

        if (current_calibration.image_width_px, current_calibration.image_height_px) == (w, h):
            laser_center = current_calibration.laser_center_px
        else:
            scale_u = w / max(1, current_calibration.image_width_px)
            scale_v = h / max(1, current_calibration.image_height_px)
            laser_center = (
                float(current_calibration.laser_center_px[0] * scale_u),
                float(current_calibration.laser_center_px[1] * scale_v),
            )

        cal = CalibrationModel(
            laser_center_px=laser_center,
            pixel_to_stage_matrix=(
                (float(m_mat[0, 0]), float(m_mat[0, 1])),
                (float(m_mat[1, 0]), float(m_mat[1, 1])),
            ),
            image_width_px=int(w),
            image_height_px=int(h),
        )
        fov_x, fov_y = cal.fov_um()
        return AutoCalibrationResult(
            calibration=cal,
            shift_x_px=dp_x,
            shift_y_px=dp_y,
            response_x=resp_x,
            response_y=resp_y,
            step_um=max(used_sx, used_sy),
            fov_x_um=fov_x,
            fov_y_um=fov_y,
        )
