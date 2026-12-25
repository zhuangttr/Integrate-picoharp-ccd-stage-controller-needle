from __future__ import annotations

import copy
import logging
import threading
from typing import Any, Callable

import numpy as np

from src.analysis.g2_analyzer import G2Analyzer
from src.config import AppConfig
from src.core.auto_align import AutoAligner
from src.models import (
    DispenseTarget,
    EmergencyStopError,
    ExcitationMode,
    G2Result,
    ScatterSpot,
    SpotStatus,
    StitchedMap,
    WorkflowPhase,
    WorkflowProgress,
)
from src.vision.auto_calibrator import AutoPixelCalibrator
from src.vision.scatter_stitcher import ScatterStitcher

logger = logging.getLogger(__name__)


class WorkflowEngine:
    """Orchestrates the 4-step quantum-dot single-photon finder pipeline.

    Step 1: Automated needle dispensing (SC-210 + FC-401)
    Step 2: Red-laser scatter scanning & large stitched map generation (ThorCam + FC-401)
    Step 3: Move each scatter spot to excitation laser center + 50 nm fine alignment
    Step 4: Sequential 2-stage PicoHarp 300 g(2)(tau) screening & single-photon marking
    """

    def __init__(
        self,
        config: AppConfig,
        stage: Any,
        dispenser: Any,
        camera: Any,
        picoharp: Any,
        session_store: Any = None,
        on_progress: Callable[[WorkflowProgress], None] | None = None,
        on_map_updated: Callable[[StitchedMap | None, list[ScatterSpot]], None] | None = None,
        on_g2_updated: Callable[[ScatterSpot, G2Result], None] | None = None,
        on_frame_captured: Callable[[np.ndarray, str], None] | None = None,
        counter: Any = None,
    ) -> None:
        self.config = config
        self.stage = stage
        self.dispenser = dispenser
        self.camera = camera
        self.picoharp = picoharp
        self.counter = counter
        self.session_store = session_store
        self.on_progress = on_progress
        self.on_map_updated = on_map_updated
        self.on_g2_updated = on_g2_updated
        self.on_frame_captured = on_frame_captured

        self._lock = threading.Lock()
        self._hw_op_lock = threading.Lock()
        self._stop_gen = 0
        self._stop_event = threading.Event()
        self._emergency_stop = False
        self.calibration_verified: bool = False

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def reset_stop(self) -> None:
        with self._hw_op_lock:
            with self._lock:
                self._stop_gen += 1
                self._emergency_stop = False
                self._stop_event.clear()
            for hw in (self.stage, self.dispenser):
                if hw is not None and hasattr(hw, "reset_stop"):
                    try:
                        hw.reset_stop()
                    except Exception:
                        logger.exception("Failed resetting stop flag on %r", hw)

    def request_stop(self, emergency: bool = False) -> None:
        with self._lock:
            self._stop_gen += 1
            gen = self._stop_gen
            self._emergency_stop = self._emergency_stop or emergency
            self._stop_event.set()
        with self._hw_op_lock:
            with self._lock:
                if gen != self._stop_gen or not self._stop_event.is_set():
                    return
            for hw in (self.stage, self.dispenser, self.counter):
                if hw is not None and hasattr(hw, "stop"):
                    try:
                        hw.stop(emergency=emergency)
                    except TypeError:
                        hw.stop()
                    except Exception:
                        logger.exception("Failed stopping hardware %r", hw)

    def _check_stop(self, context: str = "") -> None:
        with self._lock:
            stopped = self._stop_event.is_set() or self._emergency_stop
        if stopped:
            raise EmergencyStopError(f"Workflow aborted ({context or 'stop requested'}).")

    def _emit_progress(
        self,
        phase: WorkflowPhase,
        message: str,
        current_index: int = 0,
        total_items: int = 0,
        ch0_cps: float = 0.0,
        ch1_cps: float = 0.0,
        single_photon_count: int = 0,
    ) -> None:
        if self.on_progress is None:
            return
        sx, sy = self._get_stage_xy()
        prog = WorkflowProgress(
            phase=phase,
            message=message,
            current_index=current_index,
            total_items=total_items,
            stage_x_um=sx,
            stage_y_um=sy,
            ch0_cps=ch0_cps,
            ch1_cps=ch1_cps,
            single_photon_count=single_photon_count,
        )
        try:
            self.on_progress(prog)
        except Exception:
            logger.exception("on_progress callback failed")

    def _get_stage_xy(self) -> tuple[float, float]:
        try:
            if hasattr(self.stage, "get_position_um") and getattr(self.stage, "is_connected", True):
                return self.stage.get_position_um()
        except Exception:
            pass
        return (0.0, 0.0)

    def _move_stage(self, x_um: float, y_um: float) -> tuple[float, float]:
        self._check_stop("before stage move")
        return self.stage.move_abs_um(x_um, y_um, wait=True, stop_event=self._stop_event)

    @staticmethod
    def order_spots_nearest_neighbor(
        spots: list[ScatterSpot],
        start_xy: tuple[float, float],
    ) -> list[ScatterSpot]:
        remaining = list(spots)
        ordered: list[ScatterSpot] = []
        cx, cy = float(start_xy[0]), float(start_xy[1])
        while remaining:
            best_idx = min(
                range(len(remaining)),
                key=lambda i: (remaining[i].stage_x_um - cx) ** 2 + (remaining[i].stage_y_um - cy) ** 2,
            )
            chosen = remaining.pop(best_idx)
            ordered.append(chosen)
            cx, cy = chosen.stage_x_um, chosen.stage_y_um
        return ordered

    def generate_dispense_targets(self) -> list[DispenseTarget]:
        wf = self.config.workflow
        disp = self.config.dispenser
        targets: list[DispenseTarget] = []
        idx = 1
        for r in range(wf.dispense_rows):
            cols = range(wf.dispense_cols) if (r % 2 == 0) else range(wf.dispense_cols - 1, -1, -1)
            for c in cols:
                targets.append(
                    DispenseTarget(
                        index=idx,
                        x_um=wf.dispense_origin_x_um + c * wf.dispense_pitch_x_um,
                        y_um=wf.dispense_origin_y_um + r * wf.dispense_pitch_y_um,
                        drop_um=disp.default_drop_um,
                        dwell_ms=disp.default_dwell_ms,
                        drops=disp.default_drops,
                        label=f"D{idx}",
                    )
                )
                idx += 1
        return targets

    def run_dispense_only(self) -> list[DispenseTarget]:
        self._check_stop("dispense start")
        targets = self.generate_dispense_targets()
        if self.dispenser is None or not self.config.dispenser.enabled:
            return targets

        self.dispenser.retract_needle(stop_event=self._stop_event)
        for i, tgt in enumerate(targets, start=1):
            self._check_stop(f"dispense target {i}")
            self._emit_progress(
                WorkflowPhase.DISPENSING,
                f"Dispensing {i}/{len(targets)} at ({tgt.x_um:.1f}, {tgt.y_um:.1f}) um",
                current_index=i,
                total_items=len(targets),
            )
            self.dispenser.retract_needle(stop_event=self._stop_event)
            self._move_stage(tgt.x_um, tgt.y_um)
            self.dispenser.dispense_once(
                drop_um=tgt.drop_um,
                dwell_ms=tgt.dwell_ms,
                drops=tgt.drops,
                stop_event=self._stop_event,
            )
            tgt.status = "done"
        return targets

    def run_scatter_scan_only(self) -> tuple[StitchedMap, list[ScatterSpot]]:
        self._check_stop("scatter scan start")
        try:
            return self._run_scatter_scan_impl()
        except Exception as exc:
            self._log_session_error(exc, WorkflowPhase.SCATTER_SCANNING)
            raise

    def _log_session_error(self, exc: Exception, phase: WorkflowPhase | str) -> None:
        if self.session_store is not None and hasattr(self.session_store, "save_error_log"):
            try:
                self.session_store.save_error_log(f"{type(exc).__name__}: {exc}", phase=phase)
            except Exception:
                logger.exception("Failed saving session error log")

    def _run_scatter_scan_impl(self) -> tuple[StitchedMap, list[ScatterSpot]]:
        if self.dispenser is not None and getattr(self.dispenser, "is_connected", False):
            self.dispenser.retract_needle(stop_event=self._stop_event)

        wf = self.config.workflow
        if wf.auto_calibrate_before_scan and not self.calibration_verified:
            self._emit_progress(
                WorkflowPhase.SCATTER_SCANNING,
                f"未校正のため自動視野校正を実行中 (初期テスト移動 ±{wf.cal_step_um:.1f} µm)...",
            )
            cal_res = AutoPixelCalibrator.calibrate_live(
                self.stage,
                self.camera,
                self.config.calibration,
                step_um=wf.cal_step_um,
                stop_event=self._stop_event,
                on_frame=self.on_frame_captured,
            )
            self.config.calibration = cal_res.calibration
            self.config.camera.width_px = int(cal_res.calibration.image_width_px)
            self.config.camera.height_px = int(cal_res.calibration.image_height_px)
            if hasattr(self.camera, "calibration"):
                self.camera.calibration = cal_res.calibration
            self.calibration_verified = True
            self._emit_progress(
                WorkflowPhase.SCATTER_SCANNING,
                f"自動視野校正完了: 1視野 {cal_res.fov_x_um:.1f}×{cal_res.fov_y_um:.1f} µm "
                f"({cal_res.calibration.um_per_px():.4f} µm/px)",
            )

        cal = self.config.calibration
        scan_mode = str(getattr(wf, "scan_mode", "bounds")).lower()
        if scan_mode == "auto_full_x":
            cur_x, cur_y = self._get_stage_xy()
            st_cfg = self.config.stage
            y_lo, y_hi = sorted((float(st_cfg.y_min_um), float(st_cfg.y_max_um)))
            y_scan = min(y_hi, max(y_lo, float(cur_y)))
            layout = ScatterStitcher.estimate_stage_limit_x_layout(
                st_cfg.x_min_um,
                st_cfg.x_max_um,
                cal,
                overlap_ratio=self.config.camera.overlap_ratio,
            )
            tiles = ScatterStitcher.compute_stage_limit_x_strip(
                st_cfg.x_min_um,
                st_cfg.x_max_um,
                y_scan,
                cal,
                overlap_ratio=self.config.camera.overlap_ratio,
                current_x_um=cur_x,
            )
            self._emit_progress(
                WorkflowPhase.SCATTER_SCANNING,
                f"自動フルスキャン計画: 1視野 A={layout['fov_x_um']:.1f} µm / "
                f"ステージX範囲 B={layout['span_x_um']:.0f} µm → {len(tiles)} 枚撮影開始 (Y={y_scan:.1f} µm 固定)",
                current_index=0,
                total_items=len(tiles),
            )
        elif scan_mode == "tile_grid":
            cx, cy = self._get_stage_xy()
            tiles = ScatterStitcher.compute_adjacent_tile_grid(
                cx,
                cy,
                wf.scan_tiles_x,
                wf.scan_tiles_y,
                cal,
                overlap_ratio=self.config.camera.overlap_ratio,
                anchor=str(getattr(wf, "scan_anchor", "center")),
            )
        else:
            tiles = ScatterStitcher.compute_tile_grid(
                wf.scan_x_min_um,
                wf.scan_x_max_um,
                wf.scan_y_min_um,
                wf.scan_y_max_um,
                cal,
                overlap_ratio=self.config.camera.overlap_ratio,
            )

        frames = []
        for i, pt in enumerate(tiles, start=1):
            self._check_stop(f"scatter tile {i}")
            self._emit_progress(
                WorkflowPhase.SCATTER_SCANNING,
                f"Capturing red-laser scatter tile {i}/{len(tiles)} at ({pt.x_um:.1f}, {pt.y_um:.1f}) um",
                current_index=i,
                total_items=len(tiles),
            )
            sx, sy = self._move_stage(pt.x_um, pt.y_um)
            frame = self.camera.capture_frame(sx, sy)
            fh, fw = frame.image.shape[:2]
            if (fw, fh) != (cal.image_width_px, cal.image_height_px):
                logger.warning(
                    "Captured frame size %dx%d differs from calibration %dx%d; invalidating calibration_verified and scaling laser_center_px.",
                    fw,
                    fh,
                    cal.image_width_px,
                    cal.image_height_px,
                )
                sx_ratio = fw / max(1, cal.image_width_px)
                sy_ratio = fh / max(1, cal.image_height_px)
                cal.laser_center_px = (
                    float(cal.laser_center_px[0] * sx_ratio),
                    float(cal.laser_center_px[1] * sy_ratio),
                )
                cal.image_width_px = int(fw)
                cal.image_height_px = int(fh)
                self.config.camera.width_px = int(fw)
                self.config.camera.height_px = int(fh)
                self.calibration_verified = False
            if self.on_frame_captured is not None:
                self.on_frame_captured(
                    frame.image,
                    f"散乱スキャン タイル {i}/{len(tiles)} ({sx:.1f}, {sy:.1f}) µm",
                )
            frames.append(frame)

        self._emit_progress(WorkflowPhase.SPOT_DETECTION, "Stitching scatter map and detecting QD candidates...")
        stitched_map = ScatterStitcher.stitch_frames(frames, cal)
        spots = ScatterStitcher.detect_scatter_spots(
            stitched_map,
            sigma_threshold=wf.spot_sigma_threshold,
            min_separation_um=wf.min_spot_separation_um,
            max_spots=wf.max_candidates,
            fiber_band_only=bool(getattr(wf, "fiber_band_only", False)),
            fiber_band_half_px=int(getattr(wf, "fiber_band_half_px", 120)),
            fiber_y_hint_px=float(cal.laser_center_px[1]),
            sort_by_x=(scan_mode == "auto_full_x"),
        )

        if self.on_map_updated is not None:
            self.on_map_updated(stitched_map, [copy.deepcopy(s) for s in spots])
        if self.session_store is not None:
            self.session_store.save_summary_csv(spots)
            self.session_store.save_stitched_map_async(stitched_map, spots)
            self.session_store.save_checkpoint(spots, WorkflowPhase.SPOT_DETECTION)

        return stitched_map, spots

    def run_single_photon_search_only(
        self,
        spots: list[ScatterSpot],
        stitched_map: StitchedMap | None = None,
    ) -> list[ScatterSpot]:
        self._check_stop("single photon search start")
        if self.dispenser is not None and getattr(self.dispenser, "is_connected", False):
            self.dispenser.retract_needle(stop_event=self._stop_event)

        wf = self.config.workflow
        ph_cfg = self.config.picoharp
        mode = ExcitationMode.PULSED if str(ph_cfg.excitation_mode).lower() == "pulsed" else ExcitationMode.CW

        ordered = self.order_spots_nearest_neighbor(spots, self._get_stage_xy())
        sp_hits = 0

        for idx, spot in enumerate(ordered, start=1):
            self._check_stop(f"spot #{spot.spot_id}")
            spot.status = SpotStatus.ALIGNING
            self._emit_progress(
                WorkflowPhase.ALIGNING,
                f"Spot #{spot.spot_id} ({idx}/{len(ordered)}): moving to excitation laser center & aligning",
                current_index=idx,
                total_items=len(ordered),
                single_photon_count=sp_hits,
            )

            align_detector = (
                self.counter
                if (
                    self.config.counter.enabled
                    and self.config.counter.use_for_alignment
                    and self.counter is not None
                    and getattr(self.counter, "is_connected", False)
                )
                else self.picoharp
            )
            align = AutoAligner.align_spot(
                self.stage,
                align_detector,
                spot.stage_x_um,
                spot.stage_y_um,
                search_radius_um=wf.align_search_radius_um,
                coarse_step_um=wf.align_coarse_step_um,
                fine_step_um=wf.align_fine_step_um,
                min_signal_cps=wf.min_signal_cps,
                stop_event=self._stop_event,
            )
            spot.aligned_x_um = align.aligned_x_um
            spot.aligned_y_um = align.aligned_y_um
            spot.peak_count_rate_cps = align.peak_cps

            if not align.success:
                spot.status = SpotStatus.LOW_SIGNAL
                spot.notes = align.reason
                if self.on_map_updated is not None:
                    self.on_map_updated(stitched_map, [copy.deepcopy(s) for s in ordered])
                if self.session_store is not None:
                    self.session_store.save_checkpoint(ordered, WorkflowPhase.ALIGNING)
                continue

            # Sequential 2-stage g(2) screening
            spot.status = SpotStatus.SCREENING
            cum_counts: np.ndarray | None = None
            tau_ns: np.ndarray | None = None
            elapsed_acq = 0.0
            ch0_time_sum = 0.0
            ch1_time_sum = 0.0
            g2_res: G2Result | None = None

            if wf.screen_max_s > 0.0 and wf.screen_chunk_s <= 0.0:
                raise ValueError(f"screen_chunk_s must be positive, got {wf.screen_chunk_s}")

            while elapsed_acq < wf.screen_max_s - 1e-6:
                self._check_stop(f"g2 screening spot #{spot.spot_id}")
                chunk_s = min(wf.screen_chunk_s, wf.screen_max_s - elapsed_acq)
                tau_chunk, counts_chunk, r0, r1 = self.picoharp.acquire_histogram(
                    chunk_s, stop_event=self._stop_event
                )
                tau_ns = tau_chunk
                cum_counts = counts_chunk.astype(np.int64) if cum_counts is None else (cum_counts + counts_chunk)
                elapsed_acq += chunk_s
                ch0_time_sum += float(r0) * chunk_s
                ch1_time_sum += float(r1) * chunk_s

                g2_res = G2Analyzer.analyze_histogram(
                    tau_ns,
                    cum_counts,
                    ch0_time_sum / elapsed_acq,
                    ch1_time_sum / elapsed_acq,
                    elapsed_acq,
                    excitation_mode=mode,
                    pulse_period_ns=ph_cfg.pulse_period_ns,
                    single_photon_threshold=wf.single_photon_threshold,
                    early_reject_threshold=wf.early_reject_threshold,
                    confidence_z=wf.confidence_z,
                )
                spot.g2_result = g2_res
                self._emit_progress(
                    WorkflowPhase.G2_SCREENING,
                    f"Spot #{spot.spot_id}: g2(0)={g2_res.g2_zero:.2f}±{g2_res.g2_zero_err:.2f} ({g2_res.decision})",
                    current_index=idx,
                    total_items=len(ordered),
                    ch0_cps=g2_res.ch0_cps,
                    ch1_cps=g2_res.ch1_cps,
                    single_photon_count=sp_hits,
                )
                if self.on_g2_updated is not None:
                    self.on_g2_updated(spot, g2_res)

                if g2_res.decision in ("multi_photon", "single_photon"):
                    break

            # Optional deep measurement for confirmed single-photon candidates
            if g2_res is not None and (
                g2_res.decision == "single_photon"
                or (g2_res.decision == "inconclusive" and g2_res.g2_zero < wf.single_photon_threshold)
            ):
                if wf.deep_measure_s > elapsed_acq:
                    extra_s = wf.deep_measure_s - elapsed_acq
                    self._emit_progress(
                        WorkflowPhase.G2_DEEP_MEASURE,
                        f"Spot #{spot.spot_id}: promising single photon — running deep integration (+{extra_s:.1f}s)",
                        current_index=idx,
                        total_items=len(ordered),
                        ch0_cps=g2_res.ch0_cps,
                        ch1_cps=g2_res.ch1_cps,
                        single_photon_count=sp_hits,
                    )
                    tau_extra, counts_extra, r0_e, r1_e = self.picoharp.acquire_histogram(
                        extra_s, stop_event=self._stop_event
                    )
                    tau_ns = tau_extra
                    cum_counts = cum_counts + counts_extra if cum_counts is not None else counts_extra
                    prev_elapsed = elapsed_acq
                    elapsed_acq += extra_s
                    ch0_avg = (g2_res.ch0_cps * prev_elapsed + r0_e * extra_s) / elapsed_acq
                    ch1_avg = (g2_res.ch1_cps * prev_elapsed + r1_e * extra_s) / elapsed_acq
                    g2_res = G2Analyzer.analyze_histogram(
                        tau_ns,
                        cum_counts,
                        ch0_avg,
                        ch1_avg,
                        elapsed_acq,
                        excitation_mode=mode,
                        pulse_period_ns=ph_cfg.pulse_period_ns,
                        single_photon_threshold=wf.single_photon_threshold,
                        early_reject_threshold=wf.early_reject_threshold,
                        confidence_z=wf.confidence_z,
                    )
                    spot.g2_result = g2_res
                    if self.on_g2_updated is not None:
                        self.on_g2_updated(spot, g2_res)

            if g2_res is None:
                spot.status = SpotStatus.SKIPPED
                spot.notes = "g(2) screening skipped (screen_max_s <= 0)."
            elif (
                g2_res.decision == "single_photon"
                and g2_res.is_single_photon
                and g2_res.g2_zero < wf.single_photon_threshold
            ):
                spot.status = SpotStatus.SINGLE_PHOTON
                sp_hits += 1
            elif g2_res.decision == "low_signal":
                spot.status = SpotStatus.LOW_SIGNAL
            elif g2_res.decision == "inconclusive":
                spot.status = SpotStatus.SKIPPED
                spot.notes = (
                    f"Inconclusive g2(0)={g2_res.g2_zero:.2f}±{g2_res.g2_zero_err:.2f} "
                    f"(upper bound >= {wf.single_photon_threshold:.2f})"
                )
            elif g2_res.decision == "multi_photon":
                spot.status = SpotStatus.MULTI_PHOTON
            else:
                spot.status = SpotStatus.SKIPPED
                spot.notes = f"Unclassified g2(0) decision: {g2_res.decision}"

            if self.on_map_updated is not None:
                self.on_map_updated(stitched_map, [copy.deepcopy(s) for s in ordered])
            if self.session_store is not None:
                self.session_store.save_spot_result_async(spot, spot.g2_result)
                self.session_store.save_checkpoint(ordered, WorkflowPhase.G2_SCREENING)

        if self.session_store is not None:
            self.session_store.save_summary_csv(ordered)
            if stitched_map is not None:
                self.session_store.save_stitched_map_async(stitched_map, ordered)
            self.session_store.save_checkpoint(ordered, WorkflowPhase.COMPLETED)

        self._emit_progress(
            WorkflowPhase.COMPLETED,
            f"Completed: {sp_hits} single-photon emitter(s) found out of {len(ordered)} spots.",
            current_index=len(ordered),
            total_items=len(ordered),
            single_photon_count=sp_hits,
        )
        return ordered

    def run_full_pipeline(
        self,
        wait_for_resume: Callable[[WorkflowPhase, str], bool] | None = None,
    ) -> tuple[StitchedMap, list[ScatterSpot]]:
        self._check_stop("full pipeline start")
        wf = self.config.workflow
        try:
            if wf.enable_dispense_step and self.dispenser is not None and self.config.dispenser.enabled:
                self.run_dispense_only()

            if wf.pause_for_red_laser and wait_for_resume is not None:
                self._emit_progress(WorkflowPhase.WAIT_RED_LASER, "Switch ON red scattering laser, then resume.")
                if not wait_for_resume(
                    WorkflowPhase.WAIT_RED_LASER,
                    "赤色散乱レーザーを入射し、ThorCam 観察光路にセットしたら「続行」を押してください。",
                ):
                    raise EmergencyStopError("User cancelled at red-laser switch pause.")

            stitched_map, spots = self.run_scatter_scan_only()

            if wf.pause_for_excitation_laser and wait_for_resume is not None:
                self._emit_progress(
                    WorkflowPhase.WAIT_EXCITATION_LASER,
                    f"Detected {len(spots)} scatter spots. Switch to excitation laser & SPCM, then resume.",
                )
                if not wait_for_resume(
                    WorkflowPhase.WAIT_EXCITATION_LASER,
                    f"{len(spots)} 個の散乱スポットを検出しました。励起レーザーと SPCM/PicoHarp 光路に切り替えたら「続行」を押してください。",
                ):
                    raise EmergencyStopError("User cancelled at excitation-laser switch pause.")

            final_spots = self.run_single_photon_search_only(spots, stitched_map=stitched_map)
            return stitched_map, final_spots
        except Exception as exc:
            self._log_session_error(exc, WorkflowPhase.ERROR)
            raise
