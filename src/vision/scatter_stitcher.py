from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares

from src.models import CalibrationModel, CameraFrame, ScatterSpot, SpotStatus, StagePoint, StitchedMap

_FWHM_FACTOR = 2.0 * math.sqrt(2.0 * math.log(2.0))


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

        accum_num = np.zeros((map_h, map_w), dtype=np.float64)
        accum_den = np.zeros((map_h, map_w), dtype=np.float64)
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

            # Fine anti-ghosting registration on overlapping region when previous tiles already exist
            reg_dx = 0.0
            reg_dy = 0.0
            if np.any(accum_den[my0:my1, mx0:mx1] > 1e-6):
                warp_probe = np.array(
                    [
                        [a_mat[0, 0], a_mat[0, 1], t_x - mx0],
                        [a_mat[1, 0], a_mat[1, 1], t_y - my0],
                    ],
                    dtype=np.float64,
                )
                probe_img = cv2.warpAffine(
                    img.astype(np.float32),
                    warp_probe,
                    (roi_w, roi_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                probe_mask = (
                    cv2.warpAffine(
                        np.ones((h, w), dtype=np.float32),
                        warp_probe,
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
                    oy0, oy1 = int(ov_ys.min()), int(ov_ys.max()) + 1
                    ox0, ox1 = int(ov_xs.min()), int(ov_xs.max()) + 1
                    if (oy1 - oy0) >= 24 and (ox1 - ox0) >= 24:
                        ref_patch = np.zeros((oy1 - oy0, ox1 - ox0), dtype=np.float64)
                        sub_den = accum_den[my0 + oy0 : my0 + oy1, mx0 + ox0 : mx0 + ox1]
                        sub_num = accum_num[my0 + oy0 : my0 + oy1, mx0 + ox0 : mx0 + ox1]
                        sub_valid = sub_den > 1e-6
                        ref_patch[sub_valid] = sub_num[sub_valid] / sub_den[sub_valid]
                        mov_patch = probe_img[oy0:oy1, ox0:ox1].astype(np.float64)
                        if float(np.std(ref_patch)) > 2.0 and float(np.std(mov_patch)) > 2.0:
                            from src.vision.auto_calibrator import AutoPixelCalibrator

                            (sdx, sdy), resp = AutoPixelCalibrator.measure_pixel_shift(mov_patch, ref_patch)
                            max_corr = min(30.0, 0.20 * min(ox1 - ox0, oy1 - oy0))
                            if resp >= 0.50 and math.hypot(sdx, sdy) <= max_corr:
                                reg_dx = float(sdx)
                                reg_dy = float(sdy)

            warp_mat = np.array(
                [
                    [a_mat[0, 0], a_mat[0, 1], t_x - mx0 + reg_dx],
                    [a_mat[1, 0], a_mat[1, 1], t_y - my0 + reg_dy],
                ],
                dtype=np.float64,
            )

            weighted_img = img.astype(np.float32) * weight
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
        stitched = np.zeros((map_h, map_w), dtype=np.float64)
        if np.any(valid):
            stitched[valid] = accum_num[valid] / accum_den[valid]
            if not np.all(valid):
                stitched[~valid] = float(np.median(stitched[valid]))

        stitched_u16 = np.clip(np.rint(stitched), 0.0, 65535.0).astype(np.uint16)

        return StitchedMap(
            image=stitched_u16,
            x_min_um=x_min_um,
            x_max_um=x_min_um + (map_w - 1) * um_per_px,
            y_min_um=y_min_um,
            y_max_um=y_min_um + (map_h - 1) * um_per_px,
            um_per_px=um_per_px,
            tile_count=len(frames),
            mode="red_scatter",
        )

    @staticmethod
    def _refine_spot_gaussian(
        img: np.ndarray,
        py: int,
        px: int,
        um_per_px: float,
    ) -> tuple[float, float, float, float]:
        h, w = img.shape
        r_px = max(6, int(round(3.5 / um_per_px)))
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

        sub = np.maximum(patch - bg0, 0.0)
        amp0 = float(sub.max())
        if amp0 <= 0.0:
            return (float(px), float(py), 0.0, max(1.0, 1.0 / um_per_px))

        yy_local, xx_local = np.mgrid[y0:y1, x0:x1]
        xx_flat = xx_local.ravel().astype(np.float64)
        yy_flat = yy_local.ravel().astype(np.float64)
        z_flat = patch.ravel().astype(np.float64)

        mask = sub >= (0.20 * amp0)
        weights = sub[mask]
        w_sum = float(weights.sum())
        if w_sum > 0.0:
            cx0 = float((xx_local[mask] * weights).sum() / w_sum)
            cy0 = float((yy_local[mask] * weights).sum() / w_sum)
            var_x = float((((xx_local[mask] - cx0) ** 2) * weights).sum() / w_sum)
            var_y = float((((yy_local[mask] - cy0) ** 2) * weights).sum() / w_sum)
            sigma0 = float(np.clip(math.sqrt(max(0.5 * (var_x + var_y), 0.5)), 0.8, r_px))
        else:
            cx0, cy0 = float(px), float(py)
            sigma0 = max(1.0, 1.0 / um_per_px)

        def residuals(p: np.ndarray) -> np.ndarray:
            amp, x_c, y_c, sig, bg = p
            dx = xx_flat - x_c
            dy = yy_flat - y_c
            r2 = dx * dx + dy * dy
            e = np.exp(-0.5 * r2 / (sig * sig))
            return amp * e + bg - z_flat

        def jacobian(p: np.ndarray) -> np.ndarray:
            amp, x_c, y_c, sig, _ = p
            dx = xx_flat - x_c
            dy = yy_flat - y_c
            r2 = dx * dx + dy * dy
            inv_s2 = 1.0 / (sig * sig)
            e = np.exp(-0.5 * r2 * inv_s2)
            ae = amp * e
            jac = np.empty((xx_flat.size, 5), dtype=np.float64)
            jac[:, 0] = e
            jac[:, 1] = ae * dx * inv_s2
            jac[:, 2] = ae * dy * inv_s2
            jac[:, 3] = ae * r2 * (inv_s2 / sig)
            jac[:, 4] = 1.0
            return jac

        p0 = np.array([amp0, cx0, cy0, sigma0, bg0], dtype=np.float64)
        lower = np.array([0.0, float(x0), float(y0), 0.5, -np.inf], dtype=np.float64)
        upper = np.array(
            [amp0 * 3.0 + 1.0, float(x1 - 1), float(y1 - 1), float(r_px * 2.0), np.inf],
            dtype=np.float64,
        )

        try:
            res = least_squares(
                residuals,
                p0,
                jac=jacobian,
                bounds=(lower, upper),
                max_nfev=40,
            )
            if res.success or res.cost < 0.5 * float(np.sum(residuals(p0) ** 2)):
                amp_fit, cx_fit, cy_fit, sig_fit, _ = res.x
                return (float(cx_fit), float(cy_fit), float(amp_fit), float(sig_fit))
        except Exception:
            pass

        return (cx0, cy0, amp0, sigma0)

    @staticmethod
    def detect_scatter_spots(
        stitched_map: StitchedMap,
        sigma_threshold: float = 5.0,
        min_separation_um: float = 3.0,
        max_spots: int = 50,
    ) -> list[ScatterSpot]:
        if max_spots <= 0:
            return []

        img = stitched_map.image
        if img.ndim == 3:
            img = img.mean(axis=2)
        img_f = img.astype(np.float64, copy=False)
        if img_f.size == 0:
            return []

        um_per_px = float(stitched_map.um_per_px)
        bg_med = float(np.median(img_f))
        bg_mad = float(np.median(np.abs(img_f - bg_med)))
        bg_sigma = 1.4826 * bg_mad
        if bg_sigma < 1e-6:
            bg_sigma = float(np.std(img_f))
        bg_sub = img_f - bg_med

        sigma_small_px = max(1.0, 0.35 / um_per_px)
        sigma_large_px = max(sigma_small_px * 5.0, 4.0 / um_per_px)
        dog = gaussian_filter(bg_sub, sigma=sigma_small_px) - gaussian_filter(
            bg_sub, sigma=sigma_large_px
        )

        dog_med = float(np.median(dog))
        dog_mad = float(np.median(np.abs(dog - dog_med)))
        dog_sigma = 1.4826 * dog_mad
        if dog_sigma < 1e-6:
            dog_sigma = max(float(np.std(dog)), 1e-6)

        dog_threshold = dog_med + float(sigma_threshold) * dog_sigma
        raw_min_amp = max(float(sigma_threshold) * bg_sigma * 0.5, 1e-3)

        min_sep_px = max(5, int(round(min_separation_um / um_per_px)))
        max_filt_size = max(5, min_sep_px)
        local_max = maximum_filter(dog, size=max_filt_size, mode="nearest")
        peak_mask = (dog == local_max) & (dog > dog_threshold)

        ys, xs = np.nonzero(peak_mask)
        if ys.size == 0:
            return []

        order = np.argsort(dog[ys, xs])[::-1]
        cand_limit = min(int(order.size), max(max_spots * 4, 200))

        refined: list[tuple[float, float, float, float, float, float]] = []
        for idx in order[:cand_limit]:
            py = int(ys[idx])
            px = int(xs[idx])
            cx, cy, amp, sig_px = ScatterStitcher._refine_spot_gaussian(img_f, py, px, um_per_px)
            if amp < raw_min_amp:
                continue
            sx, sy = stitched_map.map_px_to_stage(cx, cy)
            fwhm_um = float(_FWHM_FACTOR * sig_px * um_per_px)
            refined.append((amp, sx, sy, cx, cy, fwhm_um))

        refined.sort(key=lambda item: item[0], reverse=True)
        eff_min_sep_um = max(float(min_separation_um), 5.0 * um_per_px)
        min_sep2 = eff_min_sep_um ** 2
        smooth_profile = gaussian_filter(img_f, sigma=1.5)
        h_img, w_img = smooth_profile.shape

        def _shares_bright_blob(x1: float, y1: float, x2: float, y2: float) -> bool:
            """2点間に暗い谷が存在せず同一の飽和・拡散ブロブ上にあるかを判定する。"""
            dist_px = math.hypot(x2 - x1, y2 - y1)
            if dist_px > 120.0:
                return False
            ix1 = int(np.clip(round(x1), 0, w_img - 1))
            iy1 = int(np.clip(round(y1), 0, h_img - 1))
            ix2 = int(np.clip(round(x2), 0, w_img - 1))
            iy2 = int(np.clip(round(y2), 0, h_img - 1))
            p1 = float(smooth_profile[iy1, ix1]) - bg_med
            p2 = float(smooth_profile[iy2, ix2]) - bg_med
            weaker = min(p1, p2)
            if weaker <= 0.0:
                return False
            n_pts = max(8, int(math.ceil(dist_px)) + 1)
            xs_line = np.clip(np.rint(np.linspace(x1, x2, n_pts)).astype(int), 0, w_img - 1)
            ys_line = np.clip(np.rint(np.linspace(y1, y2, n_pts)).astype(int), 0, h_img - 1)
            valley = float(np.min(smooth_profile[ys_line, xs_line])) - bg_med
            return valley >= 0.45 * weaker

        accepted: list[ScatterSpot] = []
        for amp, sx, sy, cx, cy, fwhm_um in refined:
            if any(
                ((sx - sp.stage_x_um) ** 2 + (sy - sp.stage_y_um) ** 2 < min_sep2)
                or _shares_bright_blob(cx, cy, sp.map_px_x, sp.map_px_y)
                for sp in accepted
            ):
                continue
            accepted.append(
                ScatterSpot(
                    spot_id=len(accepted) + 1,
                    stage_x_um=float(sx),
                    stage_y_um=float(sy),
                    map_px_x=float(cx),
                    map_px_y=float(cy),
                    scatter_intensity=float(amp),
                    fwhm_um=float(fwhm_um),
                    status=SpotStatus.DETECTED,
                )
            )
            if len(accepted) >= max_spots:
                break

        return accepted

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
