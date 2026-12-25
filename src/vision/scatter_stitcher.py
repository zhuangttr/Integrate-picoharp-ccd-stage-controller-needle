from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from src.models import CalibrationModel, CameraFrame, ScatterSpot, SpotStatus, StagePoint, StitchedMap

_FWHM_FACTOR = 2.0 * math.sqrt(2.0 * math.log(2.0))
_TARGET_STITCH_PIXELS = 80_000_000
_MAX_STITCH_PIXELS = 250_000_000


class ScatterStitcher:
    """Tile-grid planner, feathered image stitcher, scatter-spot detector, and affine calibrator."""

    @staticmethod
    def _stage_axis_fov_um(calibration: CalibrationModel) -> tuple[float, float]:
        """Return effective axis-aligned stage coverage (fov_x_um, fov_y_um), handling 90-deg rotation."""
        m = np.array(calibration.pixel_to_stage_matrix, dtype=np.float64)
        w = float(calibration.image_width_px)
        h = float(calibration.image_height_px)
        fov_x = max(abs(float(m[0, 0])) * w, abs(float(m[0, 1])) * h)
        fov_y = max(abs(float(m[1, 0])) * w, abs(float(m[1, 1])) * h)
        return (fov_x, fov_y)

    @staticmethod
    def estimate_tile_layout(
        x_min_um: float,
        x_max_um: float,
        y_min_um: float,
        y_max_um: float,
        calibration: CalibrationModel,
        overlap_ratio: float = 0.2,
    ) -> dict[str, float | int]:
        """Return tile count and step summary for GUI preview without generating frames."""
        x0, x1 = sorted((float(x_min_um), float(x_max_um)))
        y0, y1 = sorted((float(y_min_um), float(y_max_um)))
        fov_x, fov_y = ScatterStitcher._stage_axis_fov_um(calibration)
        if fov_x <= 0.0 or fov_y <= 0.0:
            raise ValueError("CalibrationModel has non-positive FOV.")
        ov = max(0.0, min(0.9, float(overlap_ratio)))
        step_x = fov_x * (1.0 - ov)
        step_y = fov_y * (1.0 - ov)
        span_x = x1 - x0
        span_y = y1 - y0
        nx = 1 if span_x <= fov_x else int(math.ceil((span_x - fov_x) / step_x)) + 1
        ny = 1 if span_y <= fov_y else int(math.ceil((span_y - fov_y) / step_y)) + 1
        eff_step_x = 0.0 if nx <= 1 else (span_x - fov_x) / (nx - 1)
        eff_step_y = 0.0 if ny <= 1 else (span_y - fov_y) / (ny - 1)
        return {
            "nx": nx,
            "ny": ny,
            "total_tiles": nx * ny,
            "fov_x_um": fov_x,
            "fov_y_um": fov_y,
            "step_x_um": eff_step_x,
            "step_y_um": eff_step_y,
        }

    @staticmethod
    def estimate_stage_limit_x_layout(
        x_min_um: float,
        x_max_um: float,
        calibration: CalibrationModel,
        overlap_ratio: float = 0.05,
    ) -> dict[str, float | int]:
        """Compute minimal horizontal 1-row tile layout across stage X limits [x_min, x_max] (B / A)."""
        x0, x1 = sorted((float(x_min_um), float(x_max_um)))
        fov_x, fov_y = ScatterStitcher._stage_axis_fov_um(calibration)
        if fov_x <= 0.0 or fov_y <= 0.0:
            raise ValueError("CalibrationModel has non-positive FOV.")
        ov = max(0.0, min(0.9, float(overlap_ratio)))
        span_x = x1 - x0
        step_max = fov_x * (1.0 - ov)

        cx_px = 0.5 * calibration.image_width_px
        cy_px = 0.5 * calibration.image_height_px
        offset_x, _ = calibration.pixel_to_stage_um(cx_px, cy_px, 0.0, 0.0)

        if span_x <= fov_x:
            sx_mid = min(x1, max(x0, 0.5 * (x0 + x1) - offset_x))
            sx_lo = sx_mid
            sx_hi = sx_mid
            nx = 1
            eff_step_x = 0.0
            actual_ov = 0.0
        else:
            sx_lo = min(x1, max(x0, x0 + 0.5 * fov_x - offset_x))
            sx_hi = min(x1, max(x0, x1 - 0.5 * fov_x - offset_x))
            if sx_lo > sx_hi:
                sx_mid = min(x1, max(x0, 0.5 * (x0 + x1) - offset_x))
                sx_lo = sx_mid
                sx_hi = sx_mid
            travel_span = sx_hi - sx_lo
            if travel_span <= 1e-9:
                nx = 1
                eff_step_x = 0.0
                actual_ov = 0.0
            else:
                nx = int(math.ceil(travel_span / step_max)) + 1
                eff_step_x = travel_span / (nx - 1)
                actual_ov = max(0.0, 1.0 - eff_step_x / fov_x)

        return {
            "nx": nx,
            "ny": 1,
            "total_tiles": nx,
            "fov_x_um": fov_x,
            "fov_y_um": fov_y,
            "span_x_um": span_x,
            "raw_ratio": span_x / fov_x,
            "sx_lo_um": sx_lo,
            "sx_hi_um": sx_hi,
            "step_x_um": eff_step_x,
            "actual_overlap_ratio": actual_ov,
        }

    @staticmethod
    def compute_stage_limit_x_strip(
        x_min_um: float,
        x_max_um: float,
        y_um: float,
        calibration: CalibrationModel,
        overlap_ratio: float = 0.05,
        current_x_um: float | None = None,
    ) -> list[StagePoint]:
        """Generate a 1-row horizontal panorama strip covering [x_min, x_max] at fixed stage Y.

        Starts from whichever end (sx_lo or sx_hi) is closer to ``current_x_um`` to minimize travel.
        Every returned stage position is guaranteed to lie within [x_min_um, x_max_um].
        """
        if not (0.0 <= overlap_ratio < 1.0):
            raise ValueError(f"overlap_ratio must be in [0, 1), got {overlap_ratio}")
        layout = ScatterStitcher.estimate_stage_limit_x_layout(
            x_min_um, x_max_um, calibration, overlap_ratio=overlap_ratio
        )
        nx = int(layout["nx"])
        sx_lo = float(layout["sx_lo_um"])
        sx_hi = float(layout["sx_hi_um"])
        if nx <= 1:
            xs = [sx_lo]
        else:
            xs = [float(v) for v in np.linspace(sx_lo, sx_hi, nx)]
            if current_x_um is not None and abs(float(current_x_um) - sx_hi) < abs(float(current_x_um) - sx_lo):
                xs.reverse()
        y_fixed = float(y_um)
        return [StagePoint(x_um=x, y_um=y_fixed) for x in xs]

    @staticmethod
    def compute_adjacent_tile_grid(
        center_x_um: float,
        center_y_um: float,
        tiles_x: int,
        tiles_y: int,
        calibration: CalibrationModel,
        overlap_ratio: float = 0.10,
        anchor: str = "center",
    ) -> list[StagePoint]:
        """Generate exact adjacent edge-to-edge tiles (left->right, top->bottom in camera frame).

        ``anchor`` controls horizontal placement relative to current position:
          - "center": symmetric around current position
          - "right" : start at current position and step rightward (+u)
          - "left"  : start at current position and step leftward (-u)
        """
        nx = max(1, int(tiles_x))
        ny = max(1, int(tiles_y))
        if not (0.0 <= overlap_ratio < 1.0):
            raise ValueError(f"overlap_ratio must be in [0, 1), got {overlap_ratio}")

        m = np.array(calibration.pixel_to_stage_matrix, dtype=np.float64)
        w = float(calibration.image_width_px)
        h = float(calibration.image_height_px)
        step_u = w * (1.0 - float(overlap_ratio))
        step_v = h * (1.0 - float(overlap_ratio))

        # Stage displacement vectors that shift camera view by +1 adjacent frame in u (right) / v (down)
        vec_u = m @ np.array([step_u, 0.0], dtype=np.float64)
        vec_v = m @ np.array([0.0, step_v], dtype=np.float64)

        cx0 = float(center_x_um)
        cy0 = float(center_y_um)
        anc = str(anchor or "center").strip().lower()
        if anc == "right":
            ix_offsets = [float(i) for i in range(nx)]
        elif anc == "left":
            ix_offsets = [float(-i) for i in range(nx)]
        else:
            ix_offsets = [i - 0.5 * (nx - 1) for i in range(nx)]
        iy_offsets = [j - 0.5 * (ny - 1) for j in range(ny)]

        points: list[StagePoint] = []
        for row_idx, dy_idx in enumerate(iy_offsets):
            row_xs = ix_offsets if (row_idx % 2 == 0) else ix_offsets[::-1]
            for dx_idx in row_xs:
                sx = cx0 + dx_idx * float(vec_u[0]) + dy_idx * float(vec_v[0])
                sy = cy0 + dx_idx * float(vec_u[1]) + dy_idx * float(vec_v[1])
                points.append(StagePoint(x_um=float(sx), y_um=float(sy)))
        return points

    @staticmethod
    def compute_tile_grid(
        x_min_um: float,
        x_max_um: float,
        y_min_um: float,
        y_max_um: float,
        calibration: CalibrationModel,
        overlap_ratio: float = 0.2,
    ) -> list[StagePoint]:
        if not (0.0 <= overlap_ratio < 1.0):
            raise ValueError(f"overlap_ratio must be in [0, 1), got {overlap_ratio}")

        x0, x1 = (float(x_min_um), float(x_max_um))
        y0, y1 = (float(y_min_um), float(y_max_um))
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0

        fov_x, fov_y = ScatterStitcher._stage_axis_fov_um(calibration)
        if fov_x <= 0.0 or fov_y <= 0.0:
            raise ValueError("CalibrationModel has non-positive FOV.")

        step_x = fov_x * (1.0 - overlap_ratio)
        step_y = fov_y * (1.0 - overlap_ratio)
        span_x = x1 - x0
        span_y = y1 - y0

        if span_x <= fov_x:
            xs = np.array([0.5 * (x0 + x1)], dtype=np.float64)
        else:
            nx = int(math.ceil((span_x - fov_x) / step_x)) + 1
            xs = np.linspace(x0 + 0.5 * fov_x, x1 - 0.5 * fov_x, nx)

        if span_y <= fov_y:
            ys = np.array([0.5 * (y0 + y1)], dtype=np.float64)
        else:
            ny = int(math.ceil((span_y - fov_y) / step_y)) + 1
            ys = np.linspace(y0 + 0.5 * fov_y, y1 - 0.5 * fov_y, ny)

        cx_px = 0.5 * calibration.image_width_px
        cy_px = 0.5 * calibration.image_height_px
        offset_x, offset_y = calibration.pixel_to_stage_um(cx_px, cy_px, 0.0, 0.0)

        points: list[StagePoint] = []
        for row_idx, y_center in enumerate(ys):
            row_xs = xs if (row_idx % 2 == 0) else xs[::-1]
            for x_center in row_xs:
                points.append(
                    StagePoint(
                        x_um=float(x_center - offset_x),
                        y_um=float(y_center - offset_y),
                    )
                )
        return points

    @staticmethod
    def _build_feather_weight(height: int, width: int) -> np.ndarray:
        dy = np.minimum(
            np.arange(1, height + 1, dtype=np.float32),
            np.arange(height, 0, -1, dtype=np.float32),
        )
        dx = np.minimum(
            np.arange(1, width + 1, dtype=np.float32),
            np.arange(width, 0, -1, dtype=np.float32),
        )
        weight = np.minimum(dy[:, None], dx[None, :])
        max_w = float(weight.max())
        if max_w > 0.0:
            weight /= max_w
        return weight

    @staticmethod
    def stitch_frames(
        frames: Sequence[CameraFrame],
        calibration: CalibrationModel,
    ) -> StitchedMap:
        if not frames:
            raise ValueError("frames must contain at least one CameraFrame.")

        um_per_px = float(calibration.um_per_px())
        if um_per_px <= 0.0:
            raise ValueError("CalibrationModel um_per_px must be positive.")

        m = np.array(calibration.pixel_to_stage_matrix, dtype=np.float64)
        u_laser, v_laser = calibration.laser_center_px
        a_mat = m / um_per_px

        all_x: list[float] = []
        all_y: list[float] = []
        for frame in frames:
            h, w = frame.image.shape[:2]
            for u, v in ((0.0, 0.0), (w - 1.0, 0.0), (0.0, h - 1.0), (w - 1.0, h - 1.0)):
                sx, sy = calibration.pixel_to_stage_um(u, v, frame.stage_x_um, frame.stage_y_um)
                all_x.append(sx)
                all_y.append(sy)

        x_min_um = float(min(all_x))
        x_max_um = float(max(all_x))
        y_min_um = float(min(all_y))
        y_max_um = float(max(all_y))

        map_w = max(1, int(math.ceil((x_max_um - x_min_um) / um_per_px)) + 1)
        map_h = max(1, int(math.ceil((y_max_um - y_min_um) / um_per_px)) + 1)
        if map_w * map_h > _TARGET_STITCH_PIXELS:
            # Automatically downscale very large panoramas (e.g. high-mag 30mm strip) while preserving exact stage coords
            scale_up = math.sqrt((map_w * map_h) / float(_TARGET_STITCH_PIXELS))
            um_per_px *= scale_up
            a_mat = m / um_per_px
            map_w = max(1, int(math.ceil((x_max_um - x_min_um) / um_per_px)) + 1)
            map_h = max(1, int(math.ceil((y_max_um - y_min_um) / um_per_px)) + 1)
        if map_w * map_h > _MAX_STITCH_PIXELS:
            raise ValueError(
                f"Stitched map size {map_w}x{map_h} exceeds safety limit ({_MAX_STITCH_PIXELS} px); "
                f"check calibration um_per_px={um_per_px:.6g}."
            )

        bit_depths = [
            int(getattr(f, "bit_depth", 16))
            for f in frames
            if getattr(f, "bit_depth", None) is not None
        ]
        map_bit_depth = min(bit_depths) if bit_depths else 16

        accum_num = np.zeros((map_h, map_w), dtype=np.float32)
        accum_den = np.zeros((map_h, map_w), dtype=np.float32)
        weight_cache: dict[tuple[int, int], np.ndarray] = {}

        for frame in frames:
            img = frame.image
            if img.ndim == 3:
                img = img.mean(axis=2)
            h, w = img.shape[:2]

            weight = weight_cache.get((h, w))
            if weight is None:
                weight = ScatterStitcher._build_feather_weight(h, w)
                weight_cache[(h, w)] = weight

            t_x = (frame.stage_x_um - x_min_um) / um_per_px - (
                a_mat[0, 0] * u_laser + a_mat[0, 1] * v_laser
            )
            t_y = (frame.stage_y_um - y_min_um) / um_per_px - (
                a_mat[1, 0] * u_laser + a_mat[1, 1] * v_laser
            )

            corners_uv = np.array(
                [[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]],
                dtype=np.float64,
            )
            corners_map = corners_uv @ a_mat.T + np.array([t_x, t_y], dtype=np.float64)
            mx0 = max(0, int(math.floor(float(corners_map[:, 0].min()))) - 1)
            mx1 = min(map_w, int(math.ceil(float(corners_map[:, 0].max()))) + 2)
            my0 = max(0, int(math.floor(float(corners_map[:, 1].min()))) - 1)
            my1 = min(map_h, int(math.ceil(float(corners_map[:, 1].max()))) + 2)

            roi_w = mx1 - mx0
            roi_h = my1 - my0
            if roi_w <= 0 or roi_h <= 0:
                continue

            # Fast non-overlapping axis-aligned copy path (avoids heavy warpAffine when overlap=0% & unrotated)
            is_overlap = bool(np.any(accum_den[my0:my1, mx0:mx1] > 1e-6))
            is_axis_aligned_unit = (
                abs(a_mat[0, 1]) < 1e-5
                and abs(a_mat[1, 0]) < 1e-5
                and abs(abs(a_mat[0, 0]) - 1.0) < 1e-4
                and abs(abs(a_mat[1, 1]) - 1.0) < 1e-4
            )
            if not is_overlap and is_axis_aligned_unit:
                img_f32 = img.astype(np.float32, copy=False)
                aligned = img_f32
                if a_mat[0, 0] < 0.0 and a_mat[1, 1] < 0.0:
                    aligned = cv2.flip(aligned, -1)
                elif a_mat[0, 0] < 0.0:
                    aligned = cv2.flip(aligned, 1)
                elif a_mat[1, 1] < 0.0:
                    aligned = cv2.flip(aligned, 0)
                x_dst0 = int(round(float(corners_map[:, 0].min())))
                y_dst0 = int(round(float(corners_map[:, 1].min())))
                dx0 = max(0, x_dst0)
                dy0 = max(0, y_dst0)
                dx1 = min(map_w, x_dst0 + w)
                dy1 = min(map_h, y_dst0 + h)
                sx0 = dx0 - x_dst0
                sy0 = dy0 - y_dst0
                sx1 = sx0 + (dx1 - dx0)
                sy1 = sy0 + (dy1 - dy0)
                if dx1 > dx0 and dy1 > dy0:
                    w_slice = weight[sy0:sy1, sx0:sx1]
                    accum_num[dy0:dy1, dx0:dx1] += aligned[sy0:sy1, sx0:sx1] * w_slice
                    accum_den[dy0:dy1, dx0:dx1] += w_slice
                continue

            # Fine anti-ghosting registration on overlapping region when previous tiles already exist
            img_f32 = img.astype(np.float32, copy=False)
            reg_dx = 0.0
            reg_dy = 0.0
            probe_img: np.ndarray | None = None
            probe_warp: np.ndarray | None = None
            if is_overlap:
                probe_warp = np.array(
                    [
                        [a_mat[0, 0], a_mat[0, 1], t_x - mx0],
                        [a_mat[1, 0], a_mat[1, 1], t_y - my0],
                    ],
                    dtype=np.float64,
                )
                probe_img = cv2.warpAffine(
                    img_f32,
                    probe_warp,
                    (roi_w, roi_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                probe_mask = (
                    cv2.warpAffine(
                        np.ones((h, w), dtype=np.float32),
                        probe_warp,
                        (roi_w, roi_h),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    )
                    > 0.5
                )
                ov_mask = probe_mask & (accum_den[my0:my1, mx0:mx1] > 1e-6)
                ov_ys, ov_xs = np.nonzero(ov_mask)
                if ov_ys.size >= 400:
                    raw_oy0, raw_oy1 = int(ov_ys.min()), int(ov_ys.max()) + 1
                    raw_ox0, raw_ox1 = int(ov_xs.min()), int(ov_xs.max()) + 1
                    # Trim 1 px from overlap bounding edges so warpAffine zero-padding never triggers false shifts
                    oy0, oy1 = raw_oy0 + 1, raw_oy1 - 1
                    ox0, ox1 = raw_ox0 + 1, raw_ox1 - 1
                    if (oy1 - oy0) >= 24 and (ox1 - ox0) >= 24:
                        sub_den = accum_den[my0 + oy0 : my0 + oy1, mx0 + ox0 : mx0 + ox1]
                        sub_num = accum_num[my0 + oy0 : my0 + oy1, mx0 + ox0 : mx0 + ox1]
                        sub_valid = sub_den > 1e-6
                        if bool(np.all(sub_valid)) and bool(np.all(probe_mask[oy0:oy1, ox0:ox1])):
                            ref_patch = sub_num / sub_den
                            mov_patch = probe_img[oy0:oy1, ox0:ox1]
                            # Require genuine high-SNR signal (not pure background shot noise) in both overlap patches
                            ref_med = float(np.median(ref_patch))
                            mov_med = float(np.median(mov_patch))
                            ref_mad = 1.4826 * float(np.median(np.abs(ref_patch - np.float32(ref_med))))
                            mov_mad = 1.4826 * float(np.median(np.abs(mov_patch - np.float32(mov_med))))
                            ref_snr_ok = (float(np.max(ref_patch)) - ref_med) > max(6.0 * ref_mad, 15.0)
                            mov_snr_ok = (float(np.max(mov_patch)) - mov_med) > max(6.0 * mov_mad, 15.0)
                            if ref_snr_ok and mov_snr_ok:
                                from src.vision.auto_calibrator import AutoPixelCalibrator

                                ov_bg_sigma = min(35.0, max(4.0, 0.25 * float(min(mov_patch.shape[:2]))))
                                (sdx, sdy), resp = AutoPixelCalibrator.measure_overlap_shift(
                                    mov_patch, ref_patch, bg_sigma_px=ov_bg_sigma
                                )
                                max_corr = min(30.0, 0.22 * min(raw_ox1 - raw_ox0, raw_oy1 - raw_oy0))
                                if resp >= 0.50 and math.hypot(sdx, sdy) <= max_corr:
                                    reg_dx = float(sdx)
                                    reg_dy = float(sdy)

            # Reuse probe_img when zero drift so each overlapping tile is only image-warped once
            if probe_img is not None and probe_warp is not None and reg_dx == 0.0 and reg_dy == 0.0:
                warped_den = cv2.warpAffine(
                    weight,
                    probe_warp,
                    (roi_w, roi_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                warped_num = probe_img * warped_den
            else:
                # Expand ROI for anti-ghosting shift so edge pixels are not clipped inside the precomputed box
                if reg_dx != 0.0 or reg_dy != 0.0:
                    shifted_corners = corners_map + np.array([reg_dx, reg_dy], dtype=np.float64)
                    mx0 = max(0, int(math.floor(float(shifted_corners[:, 0].min()))) - 1)
                    mx1 = min(map_w, int(math.ceil(float(shifted_corners[:, 0].max()))) + 2)
                    my0 = max(0, int(math.floor(float(shifted_corners[:, 1].min()))) - 1)
                    my1 = min(map_h, int(math.ceil(float(shifted_corners[:, 1].max()))) + 2)
                    roi_w = mx1 - mx0
                    roi_h = my1 - my0
                    if roi_w <= 0 or roi_h <= 0:
                        continue

                warp_mat = np.array(
                    [
                        [a_mat[0, 0], a_mat[0, 1], t_x - mx0 + reg_dx],
                        [a_mat[1, 0], a_mat[1, 1], t_y - my0 + reg_dy],
                    ],
                    dtype=np.float64,
                )

                weighted_img = img_f32 * weight
                warped_num = cv2.warpAffine(
                    weighted_img,
                    warp_mat,
                    (roi_w, roi_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                warped_den = cv2.warpAffine(
                    weight,
                    warp_mat,
                    (roi_w, roi_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )

            accum_num[my0:my1, mx0:mx1] += warped_num
            accum_den[my0:my1, mx0:mx1] += warped_den

        valid = accum_den > 1e-6
        if np.any(valid):
            np.divide(accum_num, accum_den, out=accum_num, where=valid)
            if not np.all(valid):
                valid_vals = accum_num[valid]
                med_src = valid_vals[::8] if valid_vals.size >= 8192 else valid_vals
                accum_num[~valid] = np.float32(np.median(med_src))
        else:
            accum_num.fill(0.0)

        np.clip(accum_num, 0.0, 65535.0, out=accum_num)
        stitched_u16 = np.rint(accum_num).astype(np.uint16)

        return StitchedMap(
            image=stitched_u16,
            x_min_um=x_min_um,
            x_max_um=x_min_um + (map_w - 1) * um_per_px,
            y_min_um=y_min_um,
            y_max_um=y_min_um + (map_h - 1) * um_per_px,
            um_per_px=um_per_px,
            tile_count=len(frames),
            mode="red_scatter",
            bit_depth=map_bit_depth,
        )

    @staticmethod
    def estimate_horizontal_fiber_band(
        img: np.ndarray,
        half_px: int = 120,
        hint_y: float | None = None,
    ) -> tuple[int, int]:
        """Locate the horizontal nanofiber strip [y0, y1) in <1 ms via row-wise signal projection."""
        h, w = img.shape[:2]
        half = max(24, int(half_px))
        if h <= 2 * half + 16:
            return (0, h)
        sub = img[:, ::4].astype(np.float32, copy=False) if w >= 16 else img.astype(np.float32, copy=False)
        med = float(np.median(sub[::4, :] if sub.shape[0] >= 16 else sub))
        excess = np.maximum(sub - np.float32(med), 0.0)
        # Robust per-row fiber energy: blend 95th percentile and mean so bright spots + faint fiber both stand out
        row_energy = np.mean(excess, axis=1) + 0.5 * np.percentile(excess, 95.0, axis=1).astype(np.float32)
        k = min(21, h if (h % 2 == 1) else max(1, h - 1))
        if k >= 3:
            kernel = np.ones(k, dtype=np.float32) / float(k)
            row_smooth = np.convolve(row_energy, kernel, mode="same")
        else:
            row_smooth = row_energy
        peak_val = float(np.max(row_smooth))
        med_val = float(np.median(row_smooth))
        if peak_val > med_val + max(1.0, 2.0 * float(np.std(row_smooth))):
            y_center = int(np.argmax(row_smooth))
        elif hint_y is not None and math.isfinite(float(hint_y)):
            y_center = int(round(float(hint_y)))
        else:
            y_center = h // 2
        y_center = max(0, min(h - 1, y_center))
        y0 = max(0, y_center - half)
        y1 = min(h, y_center + half)
        return (y0, y1)

    @staticmethod
    def _estimate_fiber_centerline(
        img_f: np.ndarray,
        half_px: int,
        hint_y: float | None = None,
    ) -> tuple[int, int, float, float]:
        """Track horizontal (or gently tilted) fiber centerline y(x) = slope * x + intercept across wide panoramas."""
        h, w = img_f.shape[:2]
        half = max(24, int(half_px))
        if w <= 2048 or h <= 2 * half + 16:
            y0, y1 = ScatterStitcher.estimate_horizontal_fiber_band(img_f, half_px=half, hint_y=hint_y)
            return (y0, y1, 0.0, 0.5 * (y0 + y1))

        chunk_w = 1280
        xs_c: list[float] = []
        ys_c: list[float] = []
        for x0 in range(0, w, chunk_w):
            x1 = min(w, x0 + chunk_w)
            if x1 - x0 < 128:
                continue
            sub_col = img_f[:, x0:x1]
            sub = sub_col[:, ::4]
            med = float(np.median(sub[::4, :] if sub.shape[0] >= 16 else sub))
            excess = np.maximum(sub - np.float32(med), 0.0)
            row_energy = np.mean(excess, axis=1) + 0.5 * np.percentile(excess, 95.0, axis=1).astype(np.float32)
            k = min(21, h if (h % 2 == 1) else max(1, h - 1))
            if k >= 3:
                row_smooth = np.convolve(row_energy, np.ones(k, dtype=np.float32) / float(k), mode="same")
            else:
                row_smooth = row_energy
            if float(np.max(row_smooth)) > float(np.median(row_smooth)) + max(1.0, 2.0 * float(np.std(row_smooth))):
                xs_c.append(0.5 * (x0 + x1))
                ys_c.append(float(np.argmax(row_smooth)))

        if len(xs_c) >= 2:
            xa = np.asarray(xs_c, dtype=np.float64)
            ya = np.asarray(ys_c, dtype=np.float64)
            # Robust median-trimmed linear fit so isolated bright dust in one tile cannot tilt the fiber line
            ymed = float(np.median(ya))
            ymad = max(20.0, 1.4826 * float(np.median(np.abs(ya - ymed))))
            inliers = np.abs(ya - ymed) <= max(2.5 * ymad, float(half))
            if int(np.count_nonzero(inliers)) >= 2:
                slope, intercept = np.polyfit(xa[inliers], ya[inliers], 1)
                slope = float(slope)
                intercept = float(intercept)
            else:
                slope = 0.0
                intercept = ymed
        elif len(xs_c) == 1:
            slope = 0.0
            intercept = ys_c[0]
        else:
            slope = 0.0
            intercept = float(hint_y) if (hint_y is not None and math.isfinite(float(hint_y))) else 0.5 * h

        y_left = intercept
        y_right = slope * float(w - 1) + intercept
        y0 = max(0, int(math.floor(min(y_left, y_right))) - half)
        y1 = min(h, int(math.ceil(max(y_left, y_right))) + half)
        if y1 <= y0:
            y0, y1 = 0, h
        return (y0, y1, slope, intercept)

    @staticmethod
    def _refine_spot_gaussian(
        img: np.ndarray,
        py: int,
        px: int,
        um_per_px: float,
        global_bg_med: float | None = None,
        global_bg_sigma: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Fast analytical 2D sub-pixel centroid + Gaussian-width refinement (~0.03 ms/spot).

        When a wide/saturated blob fills the small local patch border, expands adaptively and
        computes the centroid/amplitude over the connected component referenced to global_bg_med.
        """
        h, w = img.shape
        r_px = max(5, min(20, int(round(3.0 / um_per_px))))
        y0 = max(0, py - r_px)
        y1 = min(h, py + r_px + 1)
        x0 = max(0, px - r_px)
        x1 = min(w, px + r_px + 1)

        patch = img[y0:y1, x0:x1]
        ph, pw = patch.shape

        if ph >= 3 and pw >= 3:
            border = np.concatenate(
                [patch[0, :], patch[-1, :], patch[1:-1, 0], patch[1:-1, -1]]
            )
            bg0 = float(np.median(border))
        else:
            bg0 = float(np.min(patch))

        # Wide / saturated blob detection: patch border is elevated above global background
        if (
            global_bg_med is not None
            and global_bg_sigma is not None
            and bg0 > global_bg_med + max(3.0 * global_bg_sigma, 1.5)
        ):
            wide_r = min(120, max(r_px * 4, 64))
            wy0 = max(0, py - wide_r)
            wy1 = min(h, py + wide_r + 1)
            wx0 = max(0, px - wide_r)
            wx1 = min(w, px + wide_r + 1)
            wpatch = img[wy0:wy1, wx0:wx1]
            # Confirm intensity actually decays outward (so compact spots on flat fiber ridges keep local bg0)
            w_border = (
                np.concatenate([wpatch[0, :], wpatch[-1, :], wpatch[1:-1, 0], wpatch[1:-1, -1]])
                if (wpatch.shape[0] >= 3 and wpatch.shape[1] >= 3)
                else wpatch.ravel()
            )
            bg_wide = float(np.median(w_border))
            if bg_wide < bg0 - 0.5:
                eff_bg = max(float(global_bg_med), bg_wide)
                wsub = np.maximum(wpatch - np.float32(eff_bg), 0.0)
                wamp = float(wsub.max())
                if wamp > 0.0:
                    thr = np.float32(max(0.35 * wamp, 3.0 * global_bg_sigma))
                    wmask = (wsub >= thr).astype(np.uint8)
                    n_cc, labels = cv2.connectedComponents(wmask)
                    if n_cc > 1:
                        ly = max(0, min(wmask.shape[0] - 1, py - wy0))
                        lx = max(0, min(wmask.shape[1] - 1, px - wx0))
                        lbl = int(labels[ly, lx])
                        comp = (labels == lbl) if lbl > 0 else (wmask > 0)
                        ys_c, xs_c = np.nonzero(comp)
                        if ys_c.size > 0:
                            wts = wsub[ys_c, xs_c].astype(np.float64, copy=False)
                            w_sum = float(wts.sum())
                            if w_sum > 0.0:
                                xs_abs = xs_c.astype(np.float64) + float(wx0)
                                ys_abs = ys_c.astype(np.float64) + float(wy0)
                                cx_w = float(np.dot(xs_abs, wts) / w_sum)
                                cy_w = float(np.dot(ys_abs, wts) / w_sum)
                                vx = float(np.dot((xs_abs - cx_w) ** 2, wts) / w_sum)
                                vy = float(np.dot((ys_abs - cy_w) ** 2, wts) / w_sum)
                                sig_w = float(max(math.sqrt(max(0.5 * (vx + vy) * 1.38, 0.5)), 0.7))
                                amp_w = float(wsub[ys_c, xs_c].max())
                                return (cx_w, cy_w, amp_w, sig_w)

        sub = np.maximum(patch - np.float32(bg0), 0.0)
        amp0 = float(sub.max())
        if amp0 <= 0.0:
            return (float(px), float(py), 0.0, max(1.0, 1.0 / um_per_px))

        # Thresholded intensity-weighted centroid in local window around peak
        mask = sub >= np.float32(0.25 * amp0)
        ys_m, xs_m = np.nonzero(mask)
        weights = sub[ys_m, xs_m].astype(np.float64, copy=False)
        w_sum = float(weights.sum())
        if w_sum > 0.0:
            xs_abs = xs_m.astype(np.float64) + float(x0)
            ys_abs = ys_m.astype(np.float64) + float(y0)
            cx0 = float(np.dot(xs_abs, weights) / w_sum)
            cy0 = float(np.dot(ys_abs, weights) / w_sum)
            var_x = float(np.dot((xs_abs - cx0) ** 2, weights) / w_sum)
            var_y = float(np.dot((ys_abs - cy0) ** 2, weights) / w_sum)
            # Compensate variance truncation at 25% threshold (~1.38x for 2D Gaussian)
            sigma0 = float(np.clip(math.sqrt(max(0.5 * (var_x + var_y) * 1.38, 0.5)), 0.7, float(r_px)))
        else:
            cx0, cy0 = float(px), float(py)
            sigma0 = max(1.0, 1.0 / um_per_px)

        return (cx0, cy0, amp0, sigma0)

    @staticmethod
    def _fast_gaussian_blur(img_f: np.ndarray, sigma_px: float) -> np.ndarray:
        """Use 4x-downsampled OpenCV C++ GaussianBlur for wide kernels (sigma >= 6 px)."""
        h, w = img_f.shape[:2]
        if sigma_px >= 6.0 and h >= 32 and w >= 32:
            dw = max(8, w // 4)
            dh = max(8, h // 4)
            small = cv2.resize(img_f, (dw, dh), interpolation=cv2.INTER_AREA)
            blurred = cv2.GaussianBlur(small, (0, 0), sigma_px * 0.25, borderType=cv2.BORDER_REFLECT)
            return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(img_f, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)

    @staticmethod
    def detect_scatter_spots(
        stitched_map: StitchedMap,
        sigma_threshold: float = 5.0,
        min_separation_um: float = 3.0,
        max_spots: int = 50,
        fiber_band_only: bool = False,
        fiber_band_half_px: int = 120,
        fiber_y_hint_px: float | None = None,
        sort_by_x: bool = False,
    ) -> list[ScatterSpot]:
        if max_spots <= 0:
            return []

        img = stitched_map.image
        if img.ndim == 3:
            img = img.mean(axis=2)
        img_f = img.astype(np.float32, copy=False)
        if img_f.size == 0:
            return []

        um_per_px = float(stitched_map.um_per_px)
        if not math.isfinite(um_per_px) or um_per_px <= 0.0:
            raise ValueError(f"StitchedMap um_per_px must be positive and finite, got {stitched_map.um_per_px}.")

        y_off = 0
        fiber_line: tuple[float, float] | None = None
        work = img_f
        if fiber_band_only:
            y0_band, y1_band, f_slope, f_intercept = ScatterStitcher._estimate_fiber_centerline(
                img_f, half_px=fiber_band_half_px, hint_y=fiber_y_hint_px
            )
            y_off = y0_band
            work = img_f[y0_band:y1_band, :]
            if img_f.shape[1] > 2048:
                fiber_line = (f_slope, f_intercept)

        wh, ww = work.shape[:2]
        sample = work[::4, ::4] if (wh >= 32 and ww >= 32) else work
        bg_med = float(np.median(sample))
        bg_mad = float(np.median(np.abs(sample - np.float32(bg_med))))
        bg_sigma = 1.4826 * bg_mad
        if bg_sigma < 1e-6:
            # Never fall back to global std(): a single bright spot inflates it 50x while dark noise collapses it to ~0.08 ADU
            q75, q25 = np.percentile(sample, [75.0, 25.0])
            iqr = float(q75 - q25)
            clipped = sample[np.abs(sample - np.float32(bg_med)) <= np.float32(max(4.0, 3.0 * iqr))]
            bg_sigma = float(np.std(clipped)) if clipped.size > 0 else 0.0
        is_int_camera = np.issubdtype(img.dtype, np.integer)
        map_bit_depth = int(getattr(stitched_map, "bit_depth", 16) or 16)
        if is_int_camera or map_bit_depth <= 8:
            bg_sigma = max(bg_sigma, 0.5)
        raw_bg_sub = work - np.float32(bg_med)
        bg_sub = raw_bg_sub
        sigma_small_px = max(1.0, 0.35 / um_per_px)
        sigma_large_px = max(sigma_small_px * 5.0, 4.0 / um_per_px)
        ridge_subtracted = False
        if fiber_band_only and ww >= 64:
            # Subtract local 1D horizontal ridge background (ksize_y=1) so even gently tilted glowing fibers vanish
            # while compact point QDs retain >85% peak amplitude.
            ridge_sigma = max(24.0, 2.5 * sigma_large_px)
            dw = max(16, ww // 4)
            row_small = cv2.resize(bg_sub, (dw, wh), interpolation=cv2.INTER_AREA)
            kx_half = max(3, int(math.ceil(3.0 * ridge_sigma * 0.25)))
            kx = cv2.getGaussianKernel(2 * kx_half + 1, ridge_sigma * 0.25, cv2.CV_32F)
            ky = np.ones((1, 1), dtype=np.float32)
            ridge_small = cv2.sepFilter2D(row_small, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REFLECT)
            ridge_bg = cv2.resize(ridge_small, (ww, wh), interpolation=cv2.INTER_LINEAR)
            bg_sub = bg_sub - ridge_bg
            ridge_subtracted = True

        small_blur = ScatterStitcher._fast_gaussian_blur(bg_sub, sigma_small_px)
        large_blur = ScatterStitcher._fast_gaussian_blur(bg_sub, sigma_large_px)
        dog = small_blur - large_blur

        dog_sample = dog[::4, ::4] if (wh >= 32 and ww >= 32) else dog
        dog_med = float(np.median(dog_sample))
        dog_mad = float(np.median(np.abs(dog_sample - np.float32(dog_med))))
        dog_sigma = 1.4826 * dog_mad
        if dog_sigma < 1e-6:
            dog_q75, dog_q25 = np.percentile(dog_sample, [75.0, 25.0])
            dog_iqr = float(dog_q75 - dog_q25)
            dog_clip = dog_sample[
                np.abs(dog_sample - np.float32(dog_med)) <= np.float32(max(2.0, 3.0 * dog_iqr))
            ]
            dog_sigma = max(float(np.std(dog_clip)) if dog_clip.size > 0 else 0.0, 1e-6)

        eff_sigma = float(sigma_threshold)
        n_pix = int(wh) * int(ww)
        if eff_sigma >= 3.5 and n_pix > 400_000:
            # Extreme-value guard: prevents pure Gaussian noise false spots on multi-megapixel panoramas
            eff_sigma = max(eff_sigma, math.sqrt(2.0 * math.log(float(n_pix))) + 0.35)
        dog_threshold = dog_med + eff_sigma * dog_sigma
        raw_min_amp = max(float(sigma_threshold) * bg_sigma * 0.5, 1e-3)
        smooth_min_amp = max(float(sigma_threshold) * bg_sigma * 0.45, 1e-3)
        if is_int_camera or map_bit_depth <= 8:
            # Suppress 8-bit/integer dark-frame quantization noise (e.g. 0..3 ADU, dog_max ~ 0.5)
            # while keeping genuine faint spots (e.g. max=6 / max=9 ADU, dog >= 1.2)
            dog_threshold = max(dog_threshold, dog_med + 1.2)
            raw_min_amp = max(raw_min_amp, 3.5)
            smooth_min_amp = max(smooth_min_amp, 2.0)

        min_sep_px = max(5, int(round(min_separation_um / um_per_px)))
        max_filt_size = max(5, min_sep_px)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max_filt_size, max_filt_size))
        # Explicit anchor matches scipy.ndimage.maximum_filter origin=0 for both odd and even sizes
        anchor = (max_filt_size // 2, max_filt_size // 2)
        local_max = cv2.dilate(dog, kernel, anchor=anchor, borderType=cv2.BORDER_REPLICATE)
        peak_mask = (dog == local_max) & (dog > np.float32(dog_threshold))

        ys, xs = np.nonzero(peak_mask)
        if ys.size == 0:
            return []
        if fiber_line is not None:
            f_slope, f_intercept = fiber_line
            y_expected = f_slope * xs.astype(np.float64) + f_intercept
            in_band = np.abs((ys.astype(np.float64) + float(y_off)) - y_expected) <= float(max(24, int(fiber_band_half_px)))
            ys = ys[in_band]
            xs = xs[in_band]
            if ys.size == 0:
                return []

        order = np.argsort(dog[ys, xs])[::-1]
        cand_limit = min(int(order.size), max(max_spots * 4, 200))

        # Reuse small_blur for candidate gating; use un-ridge-subtracted raw_smooth for saturated-blob valley merging
        smooth_profile = small_blur
        blob_profile = (
            ScatterStitcher._fast_gaussian_blur(raw_bg_sub, sigma_small_px)
            if ridge_subtracted
            else small_blur
        )
        eff_min_sep_um = max(float(min_separation_um), 5.0 * um_per_px)
        min_sep2 = eff_min_sep_um ** 2
        bright_floor = max(20.0 * bg_sigma, 15.0 if (is_int_camera or map_bit_depth <= 8) else 0.0)

        def _shares_bright_blob(x1: float, y1: float, x2: float, y2: float) -> bool:
            """2点間に暗い谷が存在せず同一の飽和・拡散ブロブ上にあるかを判定する。"""
            dist_px = math.hypot(x2 - x1, y2 - y1)
            if dist_px > 120.0:
                return False
            ix1 = int(np.clip(round(x1), 0, ww - 1))
            iy1 = int(np.clip(round(y1), 0, wh - 1))
            ix2 = int(np.clip(round(x2), 0, ww - 1))
            iy2 = int(np.clip(round(y2), 0, wh - 1))
            p1 = float(blob_profile[iy1, ix1])
            p2 = float(blob_profile[iy2, ix2])
            weaker = min(p1, p2)
            if weaker <= 0.0:
                return False
            n_pts = max(8, int(math.ceil(dist_px)) + 1)
            xs_line = np.clip(np.rint(np.linspace(x1, x2, n_pts)).astype(int), 0, ww - 1)
            ys_line = np.clip(np.rint(np.linspace(y1, y2, n_pts)).astype(int), 0, wh - 1)
            valley = float(np.min(blob_profile[ys_line, xs_line]))
            if valley >= 0.45 * weaker:
                return True
            if bright_floor > 0.0 and weaker >= bright_floor and valley >= max(0.30 * weaker, bright_floor):
                return True
            return False

        # Refine candidates (fast analytical refinement ~0.03ms each), then sort by peak amplitude
        refined: list[tuple[float, float, float, float, float, float, float]] = []
        for idx in order[:cand_limit]:
            py = int(ys[idx])
            px = int(xs[idx])
            if float(smooth_profile[py, px]) < smooth_min_amp:
                continue
            cx, cy_local, amp, sig_px = ScatterStitcher._refine_spot_gaussian(
                work,
                py,
                px,
                um_per_px,
                global_bg_med=bg_med,
                global_bg_sigma=bg_sigma,
            )
            if amp < raw_min_amp:
                continue
            cy_full = cy_local + float(y_off)
            sx, sy = stitched_map.map_px_to_stage(cx, cy_full)
            fwhm_um = float(_FWHM_FACTOR * sig_px * um_per_px)
            refined.append((amp, sx, sy, cx, cy_full, cy_local, fwhm_um))

        refined.sort(key=lambda item: item[0], reverse=True)
        accepted: list[ScatterSpot] = []
        accepted_local_xy: list[tuple[float, float]] = []
        for amp, sx, sy, cx, cy_full, cy_local, fwhm_um in refined:
            if any(
                ((sx - sp.stage_x_um) ** 2 + (sy - sp.stage_y_um) ** 2 < min_sep2)
                or _shares_bright_blob(cx, cy_local, lx, ly)
                for sp, (lx, ly) in zip(accepted, accepted_local_xy)
            ):
                continue
            accepted.append(
                ScatterSpot(
                    spot_id=len(accepted) + 1,
                    stage_x_um=float(sx),
                    stage_y_um=float(sy),
                    map_px_x=float(cx),
                    map_px_y=float(cy_full),
                    scatter_intensity=float(amp),
                    fwhm_um=float(fwhm_um),
                    status=SpotStatus.DETECTED,
                )
            )
            accepted_local_xy.append((cx, cy_local))
            if len(accepted) >= max_spots:
                break

        if sort_by_x and len(accepted) > 1:
            accepted.sort(key=lambda sp: sp.stage_x_um)
            for new_id, sp in enumerate(accepted, start=1):
                sp.spot_id = new_id

        return accepted

    @staticmethod
    def detect_spots_in_frame(
        frame: CameraFrame,
        calibration: CalibrationModel,
        *,
        sigma_threshold: float = 5.0,
        min_separation_um: float = 3.0,
        max_spots: int = 50,
        fiber_band_only: bool = True,
        fiber_band_half_px: int = 120,
    ) -> tuple[list[ScatterSpot], tuple[int, int] | None]:
        """Fast single-frame spot detection directly into FC-401 stage coordinates (~8-15 ms, zero stitching)."""
        img = frame.image
        if img.ndim == 3:
            img = img.mean(axis=2)
        img_f = img.astype(np.float32, copy=False)
        h, w = img_f.shape[:2]
        if h <= 0 or w <= 0:
            return ([], None)

        um_per_px = float(calibration.um_per_px())
        if not math.isfinite(um_per_px) or um_per_px <= 0.0:
            raise ValueError(f"CalibrationModel um_per_px must be positive, got {um_per_px}.")

        band: tuple[int, int] | None = None
        if fiber_band_only:
            hint_y = float(calibration.laser_center_px[1])
            band = ScatterStitcher.estimate_horizontal_fiber_band(img_f, half_px=fiber_band_half_px, hint_y=hint_y)

        # Build a lightweight pixel-indexed map wrapper (zero warp, zero copy) to reuse detection logic
        pseudo_map = StitchedMap(
            image=img_f,
            x_min_um=0.0,
            x_max_um=(w - 1) * um_per_px,
            y_min_um=0.0,
            y_max_um=(h - 1) * um_per_px,
            um_per_px=um_per_px,
            tile_count=1,
            mode="single_frame",
            bit_depth=int(getattr(frame, "bit_depth", 8 if img.dtype == np.uint8 else 16)),
        )
        raw_spots = ScatterStitcher.detect_scatter_spots(
            pseudo_map,
            sigma_threshold=sigma_threshold,
            min_separation_um=min_separation_um,
            max_spots=max_spots,
            fiber_band_only=fiber_band_only,
            fiber_band_half_px=fiber_band_half_px,
            fiber_y_hint_px=float(calibration.laser_center_px[1]),
        )
        # Convert detected camera (u, v) pixels directly to FC-401 stage coordinates via CalibrationModel
        out_spots: list[ScatterSpot] = []
        for sp in raw_spots:
            sx, sy = calibration.pixel_to_stage_um(
                sp.map_px_x, sp.map_px_y, frame.stage_x_um, frame.stage_y_um
            )
            out_spots.append(
                ScatterSpot(
                    spot_id=sp.spot_id,
                    stage_x_um=float(sx),
                    stage_y_um=float(sy),
                    map_px_x=float(sp.map_px_x),
                    map_px_y=float(sp.map_px_y),
                    scatter_intensity=float(sp.scatter_intensity),
                    fwhm_um=float(sp.fwhm_um),
                    status=SpotStatus.DETECTED,
                )
            )
        return (out_spots, band)

    @staticmethod
    def calibrate_affine_from_points(
        pixel_points: Sequence[tuple[float, float]],
        stage_points: Sequence[tuple[float, float]],
        laser_center_px: tuple[float, float],
        image_shape: tuple[int, int],
    ) -> CalibrationModel:
        """Solve least-squares 2x2 pixel-to-stage matrix from >= 3 correspondence pairs."""
        if len(pixel_points) < 3 or len(pixel_points) != len(stage_points):
            raise ValueError("At least 3 matching pixel_points and stage_points are required.")

        p_arr = np.asarray(pixel_points, dtype=np.float64)
        s_arr = np.asarray(stage_points, dtype=np.float64)

        # Center around mean so arbitrary reference offset cancels out
        dp = p_arr - p_arr.mean(axis=0, keepdims=True)
        ds = s_arr - s_arr.mean(axis=0, keepdims=True)

        # Solve dp @ M.T = ds  => M.T = lstsq(dp, ds)
        m_t, _, rank, _ = np.linalg.lstsq(dp, ds, rcond=None)
        if rank < 2:
            raise ValueError("Calibration points are collinear; cannot solve 2x2 affine matrix.")
        m = m_t.T

        img_h, img_w = int(image_shape[0]), int(image_shape[1])
        return CalibrationModel(
            laser_center_px=(float(laser_center_px[0]), float(laser_center_px[1])),
            pixel_to_stage_matrix=(
                (float(m[0, 0]), float(m[0, 1])),
                (float(m[1, 0]), float(m[1, 1])),
            ),
            image_width_px=img_w,
            image_height_px=img_h,
        )
