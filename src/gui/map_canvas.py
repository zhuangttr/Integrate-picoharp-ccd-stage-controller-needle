from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from src.io.map_renderer import compute_display_contrast_bounds, downsample_max_for_display
from src.models import RegisteredPoint, ScatterSpot, SpotStatus, StitchedMap


class MapCanvas(QWidget):
    """Interactive XY stage scatter map with prominent RED single-photon markers."""

    spot_selected = Signal(int)
    coord_clicked = Signal(float, float)

    BG_FIG = "#12161c"
    BG_AX = "#0d1117"
    FG_TEXT = "#d0d7de"
    GRID_COLOR = "#262c36"
    RED_MARKER = "#ff2a2a"
    CYAN_MARKER = "#4cc9f0"
    GRAY_MARKER = "#8b949e"
    STAGE_GREEN = "#22c55e"
    SELECT_GOLD = "#f59e0b"

    def __init__(self, parent: Optional[QWidget] = None, show_toolbar: bool = True) -> None:
        super().__init__(parent)
        self._stitched_map: Optional[StitchedMap] = None
        self._spots: list[ScatterSpot] = []
        self._registered_points: list[RegisteredPoint] = []
        self._stage_xy: tuple[float, float] = (0.0, 0.0)
        self._selected_spot_id: Optional[int] = None
        self._single_photon_count: int = 0
        self._cached_img_limits: Optional[tuple[float, float]] = None
        self._im_artist: Any = None
        self._im_extent: Optional[tuple[float, float, float, float]] = None
        self._other_scatter: Any = None
        self._cand_scatter: Any = None
        self._sp_ring_scatter: Any = None
        self._sp_cross_scatter: Any = None
        self._reg_star_scatter: Any = None
        self._sp_annotations: list[Any] = []
        self._sp_label_sig: tuple[tuple[str, float, float], ...] = ()
        self._reg_annotations: list[Any] = []
        self._reg_label_sig: tuple[tuple[str, float, float], ...] = ()
        self._stage_vline: Any = None
        self._stage_hline: Any = None
        self._stage_marker: Any = None
        self._selected_ring: Any = None
        self._title_obj: Any = None
        self._legend: Any = None
        self._legend_sig: tuple[bool, bool, bool, bool] = (False, False, False, False)
        self._bg_bbox: Any = None
        self._blit_size: Optional[tuple[int, int]] = None
        self._in_blit: bool = False
        self._axes_ready: bool = False
        self._force_equal_aspect: bool = False

        self.figure = Figure(figsize=(6.5, 5.2), dpi=100, facecolor=self.BG_FIG)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.toolbar: Optional[NavigationToolbar2QT] = None
        self.aspect_btn: Optional[QPushButton] = None
        if show_toolbar:
            tb_row = QHBoxLayout()
            tb_row.setContentsMargins(0, 0, 0, 0)
            tb_row.setSpacing(4)
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            self.toolbar.setStyleSheet("QToolBar { background: #cfd6de; border: none; color: #0d1117; border-radius: 4px; }")
            self.aspect_btn = QPushButton("等倍 1:1")
            self.aspect_btn.setCheckable(True)
            self.aspect_btn.setChecked(False)
            self.aspect_btn.setToolTip(
                "横長パノラマ表示（自動フィット）と実寸比率（1:1）を切り替えます。"
            )
            self.aspect_btn.toggled.connect(self._on_aspect_toggled)
            tb_row.addWidget(self.toolbar, stretch=1)
            tb_row.addWidget(self.aspect_btn)
            layout.addLayout(tb_row)
        layout.addWidget(self.canvas, stretch=1)

        self._cid_click = self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self._cid_draw = self.canvas.mpl_connect("draw_event", self._on_draw_event)
        self._cid_resize = self.canvas.mpl_connect("resize_event", self._on_resize_event)
        self.redraw()

    @property
    def spots(self) -> list[ScatterSpot]:
        return list(self._spots)

    @property
    def single_photon_count(self) -> int:
        return self._single_photon_count

    @staticmethod
    def _compute_image_limits(img: np.ndarray, bit_depth: Optional[int] = None) -> tuple[float, float]:
        return compute_display_contrast_bounds(img, bit_depth=bit_depth)

    def _dynamic_artists(self) -> tuple[Any, ...]:
        return (self._stage_vline, self._stage_hline, self._selected_ring, self._stage_marker)

    def _on_aspect_toggled(self, equal_forced: bool) -> None:
        self._force_equal_aspect = bool(equal_forced)
        self.redraw()

    def _on_resize_event(self, _event: Any) -> None:
        self._bg_bbox = None
        self._blit_size = None

    def _on_draw_event(self, event: Any) -> None:
        if self._in_blit or event.canvas is not self.canvas or not self._axes_ready:
            return
        if not getattr(self.canvas, "supports_blit", False):
            return
        self._in_blit = True
        try:
            self._bg_bbox = self.canvas.copy_from_bbox(self.ax.bbox)
            self._blit_size = self.canvas.get_width_height()
            for artist in self._dynamic_artists():
                if artist is not None and artist.get_visible():
                    self.ax.draw_artist(artist)
        except Exception:
            self._bg_bbox = None
            self._blit_size = None
        finally:
            self._in_blit = False

    def _blit_dynamic(self) -> bool:
        if (
            self._bg_bbox is None
            or not getattr(self.canvas, "supports_blit", False)
            or self._blit_size != self.canvas.get_width_height()
        ):
            return False
        self._in_blit = True
        try:
            self.canvas.restore_region(self._bg_bbox)
            for artist in self._dynamic_artists():
                if artist is not None and artist.get_visible():
                    self.ax.draw_artist(artist)
            self.canvas.blit(self.ax.bbox)
            return True
        except Exception:
            self._bg_bbox = None
            return False
        finally:
            self._in_blit = False

    def set_map(
        self,
        stitched_map: Optional[StitchedMap],
        spots: Optional[Sequence[ScatterSpot]] = None,
    ) -> None:
        map_changed = stitched_map is not self._stitched_map
        if map_changed:
            self._stitched_map = stitched_map
            if stitched_map is not None and stitched_map.image.size > 0:
                self._cached_img_limits = self._compute_image_limits(
                    stitched_map.image,
                    bit_depth=getattr(stitched_map, "bit_depth", None),
                )
            else:
                self._cached_img_limits = None
        if spots is not None:
            self._spots = list(spots)
        if not map_changed and self._axes_ready:
            self._update_spot_artists()
            self._bg_bbox = None
            self.canvas.draw_idle()
            return
        self.redraw()

    def set_spots(self, spots: Sequence[ScatterSpot]) -> None:
        self._spots = list(spots)
        if self._axes_ready:
            self._update_spot_artists()
            self._bg_bbox = None
            self.canvas.draw_idle()
            return
        self.redraw()

    def set_registered_points(self, points: Sequence[RegisteredPoint]) -> None:
        self._registered_points = list(points)
        if self._axes_ready:
            self._update_spot_artists()
            self._bg_bbox = None
            self.canvas.draw_idle()
            return
        self.redraw()

    def update_stage_position(self, x_um: float, y_um: float) -> None:
        self._stage_xy = (float(x_um), float(y_um))
        if (
            self._stage_vline is not None
            and self._stage_hline is not None
            and self._stage_marker is not None
        ):
            stx, sty = self._stage_xy
            self._stage_vline.set_xdata([stx, stx])
            self._stage_hline.set_ydata([sty, sty])
            self._stage_marker.set_offsets(np.array([[stx, sty]], dtype=np.float64))
            if self._blit_dynamic():
                return
            self.canvas.draw_idle()
            return
        self.redraw()

    def set_selected_spot(self, spot_id: Optional[int]) -> None:
        if spot_id == self._selected_spot_id:
            return
        self._selected_spot_id = spot_id
        if self._selected_ring is not None:
            pt = self._find_selected_xy()
            if pt is not None:
                self._selected_ring.set_offsets(np.array([pt], dtype=np.float64))
                self._selected_ring.set_visible(True)
            else:
                self._selected_ring.set_visible(False)
            if self._blit_dynamic():
                return
            self.canvas.draw_idle()
            return
        self.redraw()

    def _find_selected_xy(self) -> Optional[tuple[float, float]]:
        if self._selected_spot_id is None:
            return None
        for spot in self._spots:
            if spot.spot_id == self._selected_spot_id:
                return (spot.best_x_um, spot.best_y_um)
        return None

    def save_figure(self, path: str | Path, dpi: int = 200) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dyn = [a for a in self._dynamic_artists() if a is not None]
        prev = [a.get_animated() for a in dyn]
        for a in dyn:
            a.set_animated(False)
        try:
            self.figure.savefig(out_path, dpi=dpi, facecolor=self.BG_FIG, bbox_inches="tight")
        finally:
            for a, flag in zip(dyn, prev):
                a.set_animated(flag)
        return out_path

    def _ensure_axes_initialized(self) -> None:
        ax = self.ax
        ax.clear()
        ax.set_facecolor(self.BG_AX)
        ax.tick_params(colors=self.FG_TEXT, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.grid(True, color=self.GRID_COLOR, linestyle=":", linewidth=0.7, alpha=0.7)
        ax.set_xlabel("Stage X (\u00b5m)", color=self.FG_TEXT, fontsize=10)
        ax.set_ylabel("Stage Y (\u00b5m)", color=self.FG_TEXT, fontsize=10)

        empty = np.empty((0, 2), dtype=np.float64)
        self._im_artist = None
        self._im_extent = None
        self._other_scatter = ax.scatter(
            empty[:, 0], empty[:, 1], s=36, facecolors="none", edgecolors=self.GRAY_MARKER,
            linewidths=1.0, alpha=0.6, label="Multi / Low", zorder=3,
        )
        self._cand_scatter = ax.scatter(
            empty[:, 0], empty[:, 1], s=48, facecolors="none", edgecolors=self.CYAN_MARKER,
            linewidths=1.1, alpha=0.75, label="Candidate", zorder=4,
        )
        self._sp_ring_scatter = ax.scatter(
            empty[:, 0], empty[:, 1], s=220, facecolors="none", edgecolors=self.RED_MARKER,
            linewidths=2.3, label="Single-Photon Emitter", zorder=6,
        )
        self._sp_cross_scatter = ax.scatter(
            empty[:, 0], empty[:, 1], s=115, marker="+", c=self.RED_MARKER, linewidths=1.8, zorder=7,
        )
        self._reg_star_scatter = ax.scatter(
            empty[:, 0], empty[:, 1], s=150, marker="*", facecolors="#fbbf24", edgecolors="#78350f",
            linewidths=1.0, label="Registered Point", zorder=7,
        )
        self._sp_annotations = []
        self._sp_label_sig = ()
        self._reg_annotations = []
        self._reg_label_sig = ()
        self._legend = None
        self._legend_sig = (False, False, False, False)

        self._selected_ring = ax.scatter(
            [0.0], [0.0], s=340, facecolors="none", edgecolors=self.SELECT_GOLD,
            linewidths=2.0, linestyles="--", zorder=9, animated=True,
        )
        self._selected_ring.set_visible(False)

        stx, sty = self._stage_xy
        self._stage_vline = ax.axvline(
            stx, color=self.STAGE_GREEN, linestyle="--", linewidth=0.8, alpha=0.5, zorder=5, animated=True
        )
        self._stage_hline = ax.axhline(
            sty, color=self.STAGE_GREEN, linestyle="--", linewidth=0.8, alpha=0.5, zorder=5, animated=True
        )
        self._stage_marker = ax.scatter(
            [stx], [sty], s=140, marker="+", c=self.STAGE_GREEN, linewidths=2.0,
            label="Stage Position", zorder=10, animated=True,
        )
        self._title_obj = ax.set_title("", color=self.FG_TEXT, fontsize=11, fontweight="bold", pad=8)
        self._axes_ready = True

    @staticmethod
    def _set_scatter_xy(artist: Any, xs: list[float], ys: list[float]) -> None:
        if xs:
            artist.set_offsets(np.column_stack((xs, ys)))
            artist.set_visible(True)
        else:
            artist.set_offsets(np.empty((0, 2), dtype=np.float64))
            artist.set_visible(False)

    def _update_spot_artists(self) -> tuple[bool, list[float], list[float], list[float], list[float], list[float], list[float]]:
        sp_xs: list[float] = []
        sp_ys: list[float] = []
        sp_labels: list[str] = []
        cand_xs: list[float] = []
        cand_ys: list[float] = []
        other_xs: list[float] = []
        other_ys: list[float] = []

        for spot in self._spots:
            sx, sy = spot.best_x_um, spot.best_y_um
            if spot.status == SpotStatus.SINGLE_PHOTON:
                sp_xs.append(sx)
                sp_ys.append(sy)
                lbl = f"#{spot.spot_id}"
                if spot.g2_result is not None:
                    lbl += f" ({spot.g2_result.g2_zero:.2f})"
                sp_labels.append(lbl)
            elif spot.status in (SpotStatus.DETECTED, SpotStatus.ALIGNING, SpotStatus.SCREENING):
                cand_xs.append(sx)
                cand_ys.append(sy)
            else:
                other_xs.append(sx)
                other_ys.append(sy)

        self._single_photon_count = len(sp_xs)
        self._set_scatter_xy(self._other_scatter, other_xs, other_ys)
        self._set_scatter_xy(self._cand_scatter, cand_xs, cand_ys)
        self._set_scatter_xy(self._sp_ring_scatter, sp_xs, sp_ys)
        self._set_scatter_xy(self._sp_cross_scatter, sp_xs, sp_ys)

        reg_xs = [float(p.x_um) for p in self._registered_points]
        reg_ys = [float(p.y_um) for p in self._registered_points]
        reg_labels = [str(p.label or f"P{p.point_id}") for p in self._registered_points]
        if self._reg_star_scatter is not None:
            self._set_scatter_xy(self._reg_star_scatter, reg_xs, reg_ys)

        reg_sig = tuple(zip(reg_labels, reg_xs, reg_ys))
        if reg_sig != self._reg_label_sig:
            for ann in self._reg_annotations:
                ann.remove()
            self._reg_annotations = []
            for lbl, rx, ry in reg_sig:
                ann = self.ax.annotate(
                    f"★ {lbl}",
                    xy=(rx, ry),
                    xytext=(7, -12),
                    textcoords="offset points",
                    color="#fef3c7",
                    fontsize=8.0,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "#78350f", "edgecolor": "#f59e0b", "alpha": 0.9, "linewidth": 0.8},
                    zorder=8,
                )
                self._reg_annotations.append(ann)
            self._reg_label_sig = reg_sig

        sig = tuple(zip(sp_labels, sp_xs, sp_ys))
        if sig != self._sp_label_sig:
            for ann in self._sp_annotations:
                ann.remove()
            self._sp_annotations = []
            for lbl, sx, sy in sig:
                ann = self.ax.annotate(
                    lbl,
                    xy=(sx, sy),
                    xytext=(8, 8),
                    textcoords="offset points",
                    color="#ffffff",
                    fontsize=8.5,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#c62828", "edgecolor": self.RED_MARKER, "alpha": 0.92, "linewidth": 0.9},
                    zorder=8,
                )
                self._sp_annotations.append(ann)
            self._sp_label_sig = sig

        sel_pt = self._find_selected_xy()
        if sel_pt is not None:
            self._selected_ring.set_offsets(np.array([sel_pt], dtype=np.float64))
            self._selected_ring.set_visible(True)
        else:
            self._selected_ring.set_visible(False)

        reg_suffix = f" / {len(self._registered_points)} Saved Points" if self._registered_points else ""
        self._title_obj.set_text(
            f"Stitched Scatter Map — {len(self._spots)} Spots ({self._single_photon_count} Single-Photon){reg_suffix}"
        )

        leg_sig = (bool(other_xs), bool(cand_xs), bool(sp_xs), bool(reg_xs))
        if leg_sig != self._legend_sig or self._legend is None:
            handles = [
                h for h, show in (
                    (self._other_scatter, bool(other_xs)),
                    (self._cand_scatter, bool(cand_xs)),
                    (self._sp_ring_scatter, bool(sp_xs)),
                    (self._reg_star_scatter, bool(reg_xs)),
                    (self._stage_marker, True),
                )
                if show and h is not None
            ]
            labels = [h.get_label() for h in handles]
            if self._legend is not None:
                self._legend.remove()
            self._legend = self.ax.legend(
                handles, labels, loc="upper right", facecolor="#161b22", edgecolor="#30363d", fontsize=8, framealpha=0.88
            )
            for text in self._legend.get_texts():
                text.set_color(self.FG_TEXT)
            self._legend_sig = leg_sig

        return (self._im_artist is not None, sp_xs, sp_ys, cand_xs, cand_ys, other_xs, other_ys)

    def redraw(self) -> None:
        self._ensure_axes_initialized()
        ax = self.ax

        has_image = False
        if self._stitched_map is not None and self._stitched_map.image.size > 0:
            raw_img = self._stitched_map.image
            if self._cached_img_limits is None:
                self._cached_img_limits = self._compute_image_limits(
                    raw_img,
                    bit_depth=getattr(self._stitched_map, "bit_depth", None),
                )
            vmin, vmax = self._cached_img_limits
            disp_img = downsample_max_for_display(raw_img, max_dim=4096)
            extent = (
                self._stitched_map.x_min_um,
                self._stitched_map.x_max_um,
                self._stitched_map.y_min_um,
                self._stitched_map.y_max_um,
            )
            span_x = max(abs(extent[1] - extent[0]), 1e-6)
            span_y = max(abs(extent[3] - extent[2]), 1e-6)
            use_auto_aspect = (not self._force_equal_aspect) and ((span_x / span_y) > 6.0)
            self._im_artist = ax.imshow(
                disp_img,
                extent=extent,
                origin="lower",
                cmap="gray",
                vmin=vmin,
                vmax=vmax,
                aspect="auto" if use_auto_aspect else "equal",
                interpolation="nearest",
                zorder=1,
            )
            self._im_extent = extent
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            has_image = True

        _, sp_xs, sp_ys, cand_xs, cand_ys, other_xs, other_ys = self._update_spot_artists()
        stx, sty = self._stage_xy

        if not has_image:
            reg_xs = [float(p.x_um) for p in self._registered_points]
            reg_ys = [float(p.y_um) for p in self._registered_points]
            all_x = [stx] + sp_xs + cand_xs + other_xs + reg_xs
            all_y = [sty] + sp_ys + cand_ys + other_ys + reg_ys
            xmin, xmax = min(all_x), max(all_x)
            ymin, ymax = min(all_y), max(all_y)
            pad_x = max((xmax - xmin) * 0.15, 20.0)
            pad_y = max((ymax - ymin) * 0.15, 20.0)
            ax.set_xlim(xmin - pad_x, xmax + pad_x)
            ax.set_ylim(ymin - pad_y, ymax + pad_y)
            ax.set_aspect("equal", adjustable="box")

        self._bg_bbox = None
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def pick_nearest_spot(self, x_um: float, y_um: float, max_dist_px: float = 24.0) -> Optional[int]:
        if not self._spots:
            return None
        click_disp = self.ax.transData.transform((x_um, y_um))
        best_id: Optional[int] = None
        best_px = float("inf")
        for spot in self._spots:
            spot_disp = self.ax.transData.transform((spot.best_x_um, spot.best_y_um))
            dist = float(np.hypot(click_disp[0] - spot_disp[0], click_disp[1] - spot_disp[1]))
            if dist < best_px:
                best_px = dist
                best_id = spot.spot_id
        if best_id is not None and best_px <= max_dist_px:
            return best_id
        return None

    def _on_canvas_click(self, event: Any) -> None:
        if getattr(event, "button", None) != 1:
            return
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        if self.toolbar is not None and getattr(self.toolbar, "mode", ""):
            return
        nearest_id = self.pick_nearest_spot(float(event.xdata), float(event.ydata))
        if nearest_id is not None:
            self.set_selected_spot(nearest_id)
            self.spot_selected.emit(nearest_id)
        else:
            self.coord_clicked.emit(float(event.xdata), float(event.ydata))
