"""Thread-safe persistent store for user-registered stage points (synced between mobile and PC)."""

from __future__ import annotations

import csv
import datetime
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Optional

from src.models import RegisteredPoint


class RegisteredPointStore:
    """Manages registered XY waypoints with atomic JSON persistence and CSV export."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._path: Optional[Path] = Path(path) if path is not None else None
        self._points: list[RegisteredPoint] = []
        self._next_id: int = 1
        if self._path is not None and self._path.is_file():
            self.load()

    @property
    def path(self) -> Optional[Path]:
        return self._path

    def list_points(self) -> list[RegisteredPoint]:
        with self._lock:
            return [RegisteredPoint(**p.to_dict()) for p in self._points]

    def get(self, point_id: int) -> Optional[RegisteredPoint]:
        with self._lock:
            for p in self._points:
                if p.point_id == int(point_id):
                    return RegisteredPoint(**p.to_dict())
            return None

    def add(
        self,
        x_um: float,
        y_um: float,
        label: str = "",
        note: str = "",
        source: str = "mobile",
    ) -> RegisteredPoint:
        with self._lock:
            pid = self._next_id
            self._next_id += 1
            clean_label = str(label or "").strip() or f"P{pid}"
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            pt = RegisteredPoint(
                point_id=pid,
                label=clean_label,
                x_um=round(float(x_um), 4),
                y_um=round(float(y_um), 4),
                note=str(note or "").strip(),
                source=str(source or "mobile"),
                created_at=now_str,
            )
            self._points.append(pt)
            self.save()
            return RegisteredPoint(**pt.to_dict())

    def update(
        self,
        point_id: int,
        *,
        label: Optional[str] = None,
        note: Optional[str] = None,
        x_um: Optional[float] = None,
        y_um: Optional[float] = None,
    ) -> Optional[RegisteredPoint]:
        with self._lock:
            for p in self._points:
                if p.point_id == int(point_id):
                    if label is not None and str(label).strip():
                        p.label = str(label).strip()
                    if note is not None:
                        p.note = str(note).strip()
                    if x_um is not None:
                        p.x_um = round(float(x_um), 4)
                    if y_um is not None:
                        p.y_um = round(float(y_um), 4)
                    self.save()
                    return RegisteredPoint(**p.to_dict())
            return None

    def delete(self, point_id: int) -> bool:
        with self._lock:
            before = len(self._points)
            self._points = [p for p in self._points if p.point_id != int(point_id)]
            changed = len(self._points) != before
            if changed:
                self.save()
            return changed

    def clear(self) -> None:
        with self._lock:
            self._points.clear()
            self._next_id = 1
            self.save()

    def load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        with self._lock:
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8-sig"))
                items = raw.get("points", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
                loaded = [RegisteredPoint.from_dict(item) for item in items if isinstance(item, dict)]
                self._points = loaded
                self._next_id = max((p.point_id for p in loaded), default=0) + 1
            except Exception:
                self._points = []
                self._next_id = 1

    def save(self) -> None:
        if self._path is None:
            return
        with self._lock:
            payload = json.dumps({"points": [p.to_dict() for p in self._points]}, indent=2, ensure_ascii=False)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self._path.parent,
                    prefix=f".{self._path.stem}_",
                    suffix=".tmp",
                    delete=False,
                ) as f:
                    tmp_path = Path(f.name)
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, self._path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

    def export_csv(self, csv_path: Path) -> None:
        with self._lock:
            pts = list(self._points)
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["point_id", "label", "x_um", "y_um", "note", "source", "created_at"])
            for p in pts:
                writer.writerow([p.point_id, p.label, f"{p.x_um:.4f}", f"{p.y_um:.4f}", p.note, p.source, p.created_at])
