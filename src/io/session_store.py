from __future__ import annotations

import copy
import csv
import dataclasses
import io
import json
import os
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from src.io.map_renderer import render_annotated_map, render_g2_plot
from src.models import G2Result, ScatterSpot, SpotStatus, StitchedMap, WorkflowPhase

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

SUMMARY_CSV_HEADER: tuple[str, ...] = (
    "spot_id",
    "status",
    "x_um",
    "y_um",
    "scatter_intensity",
    "peak_cps",
    "g2_zero",
    "g2_zero_err",
    "lifetime_ns",
    "notes",
)


def _to_uint16(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint16:
        return arr
    if arr.dtype == np.uint8:
        return (arr.astype(np.uint16)) * 257
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.nan_to_num(arr, nan=0.0, posinf=65535.0, neginf=0.0)
        if finite.size > 0 and float(np.min(finite)) >= 0.0 and float(np.max(finite)) <= 1.0:
            return np.round(finite * 65535.0).astype(np.uint16)
        return np.clip(np.round(finite), 0, 65535).astype(np.uint16)
    return np.clip(arr, 0, 65535).astype(np.uint16)


def _atomic_replace(tmp_path: Path, dst_path: Path, retries: int = 5) -> None:
    """Replace dst_path with tmp_path, retrying brief OneDrive/Windows sharing locks."""
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(tmp_path, dst_path)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.02 * (attempt + 1))
    try:
        if tmp_path.exists():
            tmp_path.unlink()
    except OSError:
        pass
    if last_exc is not None:
        raise last_exc


def _atomic_write_bytes(output_path: Path, payload: bytes) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_path.parent),
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
        _atomic_replace(tmp_path, output_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return output_path


def _atomic_write_text(output_path: Path, content: str, encoding: str = "utf-8") -> Path:
    return _atomic_write_bytes(output_path, content.encode(encoding))


def _save_tiff_16bit(image: np.ndarray, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr_u16 = _to_uint16(image)
    if cv2 is not None:
        # Use imencode + Path bytes write so Windows non-ASCII/Japanese paths never get ANSI-mangled by cv2.imwrite
        ok, buf = cv2.imencode(".tif", arr_u16)
        if ok:
            return _atomic_write_bytes(output_path, buf.tobytes())
    if arr_u16.ndim != 2:
        raise RuntimeError(
            f"Cannot save {arr_u16.ndim}D uint16 TIFF without OpenCV imencode support: {output_path}"
        )
    bio = io.BytesIO()
    Image.fromarray(arr_u16).save(bio, format="TIFF")
    return _atomic_write_bytes(output_path, bio.getvalue())


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _spot_summary_row(spot: ScatterSpot) -> list[Any]:
    status_val = spot.status.value if isinstance(spot.status, Enum) else str(spot.status)
    peak_cps = f"{spot.peak_count_rate_cps:.2f}" if spot.peak_count_rate_cps is not None else ""
    if spot.g2_result is not None:
        g2_zero = f"{float(spot.g2_result.g2_zero):.4f}"
        g2_zero_err = f"{float(spot.g2_result.g2_zero_err):.4f}"
        lifetime_val = getattr(spot.g2_result, "lifetime_ns", None)
        lifetime_ns = f"{float(lifetime_val):.4f}" if lifetime_val is not None else ""
    else:
        g2_zero = ""
        g2_zero_err = ""
        lifetime_ns = ""

    return [
        spot.spot_id,
        status_val,
        f"{spot.best_x_um:.4f}",
        f"{spot.best_y_um:.4f}",
        f"{spot.scatter_intensity:.4f}",
        peak_cps,
        g2_zero,
        g2_zero_err,
        lifetime_ns,
        spot.notes or "",
    ]


class SessionStore:
    """Asynchronous session storage for maps, per-spot g(2) artifacts, CSVs, and checkpoints."""

    def __init__(self, output_root: Path | str, session_name: str | None = None) -> None:
        self.output_root = Path(output_root)
        if session_name:
            name = session_name
        else:
            base = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            name = base
            suffix = 1
            while (self.output_root / name).exists():
                name = f"{base}_{suffix:02d}"
                suffix += 1
        self.session_dir = self.output_root / name
        self.maps_dir = self.session_dir / "maps"
        self.spots_dir = self.session_dir / "spots"

        # Defer mkdir until first actual artifact write so aborted preflights never leave empty folders
        # Single worker preserves write ordering and prevents concurrent overwrites on shared map/spot paths
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="session_io")
        self._lock = threading.Lock()
        self._file_lock = threading.Lock()
        self._futures: list[Future[Any]] = []
        self._closed = False

    def __enter__(self) -> SessionStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _submit(self, fn: Any, *args: Any, **kwargs: Any) -> Future[Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("SessionStore is already closed.")
            fut = self._executor.submit(fn, *args, **kwargs)
            self._futures.append(fut)
            return fut

    def save_stitched_map_async(
        self,
        stitched_map: StitchedMap,
        spots: Sequence[ScatterSpot],
    ) -> Future[tuple[Path, Path]]:
        image_copy = np.array(stitched_map.image, copy=True)
        if dataclasses.is_dataclass(stitched_map):
            map_snapshot = dataclasses.replace(stitched_map, image=image_copy)
        else:
            map_snapshot = StitchedMap(
                image=image_copy,
                x_min_um=stitched_map.x_min_um,
                x_max_um=stitched_map.x_max_um,
                y_min_um=stitched_map.y_min_um,
                y_max_um=stitched_map.y_max_um,
                um_per_px=stitched_map.um_per_px,
                tile_count=stitched_map.tile_count,
                mode=stitched_map.mode,
            )
        spots_snapshot = [copy.deepcopy(s) for s in spots]

        def _worker() -> tuple[Path, Path]:
            self.maps_dir.mkdir(parents=True, exist_ok=True)
            tiff_path = _save_tiff_16bit(map_snapshot.image, self.maps_dir / "stitched_map.tif")
            png_target = self.maps_dir / "annotated_single_photon_map.png"
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self.maps_dir),
                prefix=".annotated_single_photon_map.",
                suffix=".png",
            )
            os.close(fd)
            tmp_png = Path(tmp_name)
            try:
                render_annotated_map(map_snapshot, spots_snapshot, tmp_png)
                _atomic_replace(tmp_png, png_target)
            except Exception:
                try:
                    if tmp_png.exists():
                        tmp_png.unlink()
                except OSError:
                    pass
                raise
            return tiff_path, png_target

        return self._submit(_worker)

    def save_spot_result_async(
        self,
        spot: ScatterSpot,
        g2: G2Result | None,
    ) -> Future[tuple[Path, Path] | None]:
        spot_snapshot = copy.deepcopy(spot)
        g2_snapshot = copy.deepcopy(g2)

        def _worker() -> tuple[Path, Path] | None:
            if g2_snapshot is None:
                return None

            csv_path = self.spots_dir / f"spot_{spot_snapshot.spot_id:03d}_g2.csv"
            png_path = self.spots_dir / f"spot_{spot_snapshot.spot_id:03d}_g2.png"
            self.spots_dir.mkdir(parents=True, exist_ok=True)

            tau_ns = np.asarray(g2_snapshot.tau_ns, dtype=np.float64)
            g2_vals = np.asarray(g2_snapshot.g2_values, dtype=np.float64)
            g2_fit = np.asarray(g2_snapshot.g2_fit, dtype=np.float64) if g2_snapshot.g2_fit is not None else None

            csv_buf = io.StringIO(newline="")
            writer = csv.writer(csv_buf)
            writer.writerow(["tau_ns", "g2_value", "g2_fit"])
            for idx in range(len(tau_ns)):
                fit_cell = (
                    f"{float(g2_fit[idx]):.6f}"
                    if g2_fit is not None and idx < len(g2_fit)
                    else ""
                )
                writer.writerow(
                    [f"{float(tau_ns[idx]):.6f}", f"{float(g2_vals[idx]):.6f}", fit_cell]
                )
            _atomic_write_text(csv_path, csv_buf.getvalue(), encoding="utf-8-sig")

            fd, tmp_name = tempfile.mkstemp(
                dir=str(self.spots_dir),
                prefix=f".spot_{spot_snapshot.spot_id:03d}_g2.",
                suffix=".png",
            )
            os.close(fd)
            tmp_png = Path(tmp_name)
            try:
                render_g2_plot(spot_snapshot, g2_snapshot, tmp_png)
                _atomic_replace(tmp_png, png_path)
            except Exception:
                try:
                    if tmp_png.exists():
                        tmp_png.unlink()
                except OSError:
                    pass
                raise
            return csv_path, png_path

        return self._submit(_worker)

    def save_summary_csv(self, spots: Sequence[ScatterSpot]) -> Path:
        all_path = self.session_dir / "all_spots.csv"
        candidates_path = self.session_dir / "single_photon_candidates.csv"

        all_buf = io.StringIO(newline="")
        all_writer = csv.writer(all_buf)
        all_writer.writerow(SUMMARY_CSV_HEADER)
        cand_buf = io.StringIO(newline="")
        cand_writer = csv.writer(cand_buf)
        cand_writer.writerow(SUMMARY_CSV_HEADER)
        for spot in spots:
            row = _spot_summary_row(spot)
            all_writer.writerow(row)
            if spot.status == SpotStatus.SINGLE_PHOTON:
                cand_writer.writerow(row)

        with self._file_lock:
            _atomic_write_text(all_path, all_buf.getvalue(), encoding="utf-8-sig")
            _atomic_write_text(candidates_path, cand_buf.getvalue(), encoding="utf-8-sig")

        return candidates_path

    def save_checkpoint(self, spots: Sequence[ScatterSpot], phase: WorkflowPhase) -> Path:
        checkpoint_path = self.session_dir / "checkpoint.json"

        payload = {
            "schema_version": 1,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "session_name": self.session_dir.name,
            "phase": phase.value if isinstance(phase, Enum) else str(phase),
            "spot_count": len(spots),
            "single_photon_count": sum(1 for s in spots if s.status == SpotStatus.SINGLE_PHOTON),
            "spots": [_json_safe(s.to_dict()) for s in spots],
        }
        serialized = json.dumps(payload, indent=2, ensure_ascii=False)
        with self._file_lock:
            _atomic_write_text(checkpoint_path, serialized, encoding="utf-8")
        return checkpoint_path

    def save_error_log(self, message: str, phase: WorkflowPhase | str = "error") -> Path:
        error_path = self.session_dir / "error.log"
        phase_str = phase.value if isinstance(phase, Enum) else str(phase)
        ts = datetime.now(timezone.utc).isoformat()
        line = f"[{ts}] [{phase_str}] {message}\n"
        with self._file_lock:
            prev = error_path.read_text(encoding="utf-8", errors="replace") if error_path.is_file() else ""
            _atomic_write_text(error_path, prev + line, encoding="utf-8")
        return error_path

    @staticmethod
    def load_checkpoint(path: Path | str) -> dict[str, Any]:
        checkpoint_path = Path(path)
        with checkpoint_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid checkpoint payload in {checkpoint_path}")
        return data

    def flush(self, timeout: float = 15.0) -> None:
        with self._lock:
            pending = list(self._futures)
            self._futures.clear()

        if not pending:
            return

        done, not_done = wait(pending, timeout=timeout)
        if not_done:
            with self._lock:
                self._futures.extend(not_done)
            raise TimeoutError(
                f"Timed out after {timeout:.1f}s waiting for {len(not_done)} background I/O task(s)."
            )

        for fut in done:
            fut.result()

    def close(self, timeout: float = 15.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._futures)
            self._futures.clear()

        timed_out = False
        first_exc: Exception | None = None
        try:
            if pending:
                done, not_done = wait(pending, timeout=timeout)
                if not_done:
                    timed_out = True
                    first_exc = TimeoutError(
                        f"Timed out after {timeout:.1f}s waiting for {len(not_done)} background I/O task(s)."
                    )
                for fut in done:
                    try:
                        fut.result()
                    except Exception as exc:
                        if first_exc is None:
                            first_exc = exc
        finally:
            self._executor.shutdown(wait=not timed_out, cancel_futures=timed_out)

        if first_exc is not None:
            raise first_exc
