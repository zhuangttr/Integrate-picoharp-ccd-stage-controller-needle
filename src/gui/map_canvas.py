from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.models import ScatterSpot, SpotStatus, StitchedMap


class MapCanvas(QWidget):
    """Interactive XY stage scatter map with prominent RED single-photon markers."""

    spot_selected = Signal(int)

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
        self._stage_xy: tuple[float, float] = (0.0, 0.0)
        self._selected_spot_id: Optional[int] = None
        self._single_photon_count: int = 0

        self.figure = Figure(figsize=(6.5, 5.2), dpi=100, facecolor=self.BG_FIG)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.toolbar: Optional[NavigationToolbar2QT] = None
        if show_toolbar:
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            self.toolbar.setStyleSheet("QToolBar { background: #3b424c; border: none; color: #f0f6fc; border-radius: 4px; }")
            layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

        self._cid_click = self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.redraw()

    @property
    def spots(self) -> list[ScatterSpot]:
        return list(self._spots)

    @property
    def single_photon_count(self) -> int:
        return self._single_photon_count

    def set_map(
        self,
        stitched_map: Optional[StitchedMap],
        spots: Optional[Sequence[ScatterSpot]] = None,
    ) -> None:
        self._stitched_map = stitched_map
        if spots is not None:
            self._spots = list(spots)
        self.redraw()

    def set_spots(self, spots: Sequence[ScatterSpot]) -> None:
        self._spots = list(spots)
        self.redraw()

    def update_stage_position(self, x_um: float, y_um: float) -> None:
        self._stage_xy = (float(x_um), float(y_um))
        self.redraw()

    def set_selected_spot(self, spot_id: Optional[int]) -> None:
        self._selected_spot_id = spot_id
        self.redraw()

    def save_figure(self, path: str | Path, dpi: int = 200) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(out_path, dpi=dpi, facecolor=self.BG_FIG, bbox_inches="tight")
        return out_path

    def redraw(self) -> None:
        ax = self.ax
        ax.clear()
        ax.set_facecolor(self.BG_AX)
        ax.tick_params(colors=self.FG_TEXT, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.grid(True, color=self.GRID_COLOR, linestyle=":", linewidth=0.7, alpha=0.7)
        ax.set_xlabel("Stage X (\u00b5m)", color=self.FG_TEXT, fontsize=10)
        ax.set_ylabel("Stage Y (\u00b5m)", color=self.FG_TEXT, fontsize=10)

        has_image = False
        if self._stitched_map is not None and self._stitched_map.image.size > 0:
            img = self._stitched_map.image
            vmin, vmax = np.percentile(img, [1.0, 99.5])
            if vmax <= vmin:
                vmin, vmax = float(np.min(img)), float(np.max(img)) + 1.0
            extent = (
                self._stitched_map.x_min_um,
                self._stitched_map.x_max_um,
                self._stitched_map.y_min_um,
                self._stitched_map.y_max_um,
            )
            ax.imshow(
                img,
                extent=extent,
                origin="lower",
                cmap="gray",
                vmin=vmin,
                vmax=vmax,
                aspect="equal",
                interpolation="nearest",
                zorder=1,
            )
            has_image = True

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

        if other_xs:
            ax.scatter(other_xs, other_ys, s=36, facecolors="none", edgecolors=self.GRAY_MARKER, linewidths=1.0, alpha=0.6, label="Multi / Low", zorder=3)
        if cand_xs:
            ax.scatter(cand_xs, cand_ys, s=48, facecolors="none", edgecolors=self.CYAN_MARKER, linewidths=1.1, alpha=0.75, label="Candidate", zorder=4)
        if sp_xs:
            ax.scatter(sp_xs, sp_ys, s=220, facecolors="none", edgecolors=self.RED_MARKER, linewidths=2.3, label="Single-Photon Emitter", zorder=6)
            ax.scatter(sp_xs, sp_ys, s=115, marker="+", c=self.RED_MARKER, linewidths=1.8, zorder=7)
            for lbl, sx, sy in zip(sp_labels, sp_xs, sp_ys):
                ax.annotate(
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

        if self._selected_spot_id is not None:
            for spot in self._spots:
                if spot.spot_id == self._selected_spot_id:
                    ax.scatter([spot.best_x_um], [spot.best_y_um], s=340, facecolors="none", edgecolors=self.SELECT_GOLD, linewidths=2.0, linestyles="--", zorder=9)
                    break

        stx, sty = self._stage_xy
        ax.axvline(stx, color=self.STAGE_GREEN, linestyle="--", linewidth=0.8, alpha=0.5, zorder=5)
        ax.axhline(sty, color=self.STAGE_GREEN, linestyle="--", linewidth=0.8, alpha=0.5, zorder=5)
        ax.scatter([stx], [sty], s=140, marker="+", c=self.STAGE_GREEN, linewidths=2.0, label="Stage Position", zorder=10)

        if not has_image:
            all_x = [stx] + sp_xs + cand_xs + other_xs
            all_y = [sty] + sp_ys + cand_ys + other_ys
            xmin, xmax = min(all_x), max(all_x)
            ymin, ymax = min(all_y), max(all_y)
            pad_x = max((xmax - xmin) * 0.15, 20.0)
            pad_y = max((ymax - ymin) * 0.15, 20.0)
            ax.set_xlim(xmin - pad_x, xmax + pad_x)
            ax.set_ylim(ymin - pad_y, ymax + pad_y)
            ax.set_aspect("equal", adjustable="box")

        ax.set_title(
            f"Stitched Scatter Map — {len(self._spots)} Spots ({self._single_photon_count} Single-Photon)",
            color=self.FG_TEXT,
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            leg = ax.legend(loc="upper right", facecolor="#161b22", edgecolor="#30363d", fontsize=8, framealpha=0.88)
            for text in leg.get_texts():
                text.set_color(self.FG_TEXT)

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

        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        span = max(abs(xlim[1] - xlim[0]), abs(ylim[1] - ylim[0]), 1.0)
        best_d = float("inf")
        best_d_id: Optional[int] = None
        for spot in self._spots:
            d = float(np.hypot(x_um - spot.best_x_um, y_um - spot.best_y_um))
            if d < best_d:
                best_d = d
                best_d_id = spot.spot_id
        return best_d_id if (best_d_id is not None and best_d <= span * 0.05) else None

    def _on_canvas_click(self, event: Any) -> None:
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        if self.toolbar is not None and getattr(self.toolbar, "mode", ""):
            return
        nearest_id = self.pick_nearest_spot(float(event.xdata), float(event.ydata))
        if nearest_id is not None:
            self._selected_spot_id = nearest_id
            self.redraw()
            self.spot_selected.emit(nearest_id)
