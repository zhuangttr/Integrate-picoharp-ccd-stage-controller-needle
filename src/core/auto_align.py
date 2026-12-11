from __future__ import annotations

import math
import threading
import time
from typing import Any

from src.models import AlignResult, EmergencyStopError


def _check_stop(stop_event: threading.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise EmergencyStopError("Auto-alignment aborted by stop event.")


def _move_stage(stage: Any, x_um: float, y_um: float, stop_event: threading.Event | None = None) -> None:
    if hasattr(stage, "move_abs_um"):
        stage.move_abs_um(x_um, y_um, wait=True, stop_event=stop_event)
    elif hasattr(stage, "move_xy"):
        stage.move_xy(x_um, y_um)
    elif hasattr(stage, "move_to"):
        stage.move_to(x_um, y_um)
    else:
        raise AttributeError("Stage object must implement 'move_abs_um', 'move_xy', or 'move_to'.")


def _read_count_rates(picoharp: Any) -> tuple[float, float]:
    raw = picoharp.get_count_rates()
    return (float(raw[0]), float(raw[1]))


def _parabolic_peak(coords: list[float], values: list[float], step_um: float) -> float:
    if not coords:
        return 0.0
    best_idx = max(range(len(values)), key=lambda i: values[i])
    if 0 < best_idx < len(values) - 1:
        y_left = values[best_idx - 1]
        y_mid = values[best_idx]
        y_right = values[best_idx + 1]
        denom = y_left - 2.0 * y_mid + y_right
        if denom < -1e-12:
            delta = 0.5 * (y_left - y_right) / denom
            delta = max(-0.5, min(0.5, delta))
            return coords[best_idx] + delta * step_um
    return coords[best_idx]


class AutoAligner:
    """Two-stage coarse-to-fine confocal auto-alignment on SPCM count rates."""

    @staticmethod
    def _generate_coarse_points(
        init_x_um: float,
        init_y_um: float,
        search_radius_um: float,
        coarse_step_um: float,
    ) -> list[tuple[float, float]]:
        if search_radius_um <= 0.0 or coarse_step_um <= 0.0:
            return [(init_x_um, init_y_um)]

        n_steps = int(math.floor(search_radius_um / coarse_step_um + 1e-9))
        r2_max = search_radius_um * search_radius_um + 1e-9

        points: list[tuple[float, float]] = []
        for iy in range(-n_steps, n_steps + 1):
            dy = iy * coarse_step_um
            ix_range = range(-n_steps, n_steps + 1) if (iy % 2 == 0) else range(n_steps, -n_steps - 1, -1)
            for ix in ix_range:
                dx = ix * coarse_step_um
                if dx * dx + dy * dy <= r2_max:
                    points.append((init_x_um + dx, init_y_um + dy))

        center = (init_x_um, init_y_um)
        points = [p for p in points if abs(p[0] - center[0]) > 1e-12 or abs(p[1] - center[1]) > 1e-12]
        points.insert(0, center)
        return points

    @staticmethod
    def align_spot(
        stage: Any,
        picoharp: Any,
        init_x_um: float,
        init_y_um: float,
        search_radius_um: float = 1.5,
        coarse_step_um: float = 0.25,
        fine_step_um: float = 0.05,
        min_signal_cps: float = 1500.0,
        stop_event: threading.Event | None = None,
    ) -> AlignResult:
        t_start = time.monotonic()
        samples_taken = 0

        def sample_at(x_um: float, y_um: float) -> tuple[float, float, float]:
            nonlocal samples_taken
            _check_stop(stop_event)
            _move_stage(stage, x_um, y_um, stop_event=stop_event)
            _check_stop(stop_event)
            ch0, ch1 = _read_count_rates(picoharp)
            samples_taken += 1
            return ch0, ch1, ch0 + ch1

        coarse_points = AutoAligner._generate_coarse_points(
            init_x_um, init_y_um, search_radius_um, coarse_step_um
        )

        best_x = init_x_um
        best_y = init_y_um
        best_total = -1.0

        for px, py in coarse_points:
            _, _, total = sample_at(px, py)
            if total > best_total:
                best_total = total
                best_x = px
                best_y = py

        if fine_step_um > 0.0:
            x_coords = [best_x + k * fine_step_um for k in (-2, -1, 0, 1, 2)]
            x_totals = [sample_at(x_pos, best_y)[2] for x_pos in x_coords]
            best_x = _parabolic_peak(x_coords, x_totals, fine_step_um)

            y_coords = [best_y + k * fine_step_um for k in (-2, -1, 0, 1, 2)]
            y_totals = [sample_at(best_x, y_pos)[2] for y_pos in y_coords]
            best_y = _parabolic_peak(y_coords, y_totals, fine_step_um)

        _, _, peak_cps = sample_at(best_x, best_y)
        elapsed_s = time.monotonic() - t_start
        ok = peak_cps >= min_signal_cps
        return AlignResult(
            success=ok,
            initial_x_um=float(init_x_um),
            initial_y_um=float(init_y_um),
            aligned_x_um=float(best_x),
            aligned_y_um=float(best_y),
            peak_cps=float(peak_cps),
            samples_taken=samples_taken,
            elapsed_s=float(elapsed_s),
            reason="" if ok else f"Peak {peak_cps:.0f} cps < threshold {min_signal_cps:.0f} cps",
        )
