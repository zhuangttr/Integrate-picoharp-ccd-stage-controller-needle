from __future__ import annotations

from typing import Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.models import G2Result


class G2Canvas(QWidget):
    """Live g(2)(tau) coincidence histogram and fit viewer with g(2)=0.5 threshold."""

    BG_FIG = "#12161c"
    BG_AX = "#0d1117"
    FG_TEXT = "#d0d7de"
    GRID_COLOR = "#262c36"
    DATA_CYAN = "#38bdf8"
    FIT_AMBER = "#f59e0b"
    THRESH_RED = "#ff3b3b"

    def __init__(self, parent: Optional[QWidget] = None, threshold: float = 0.5) -> None:
        super().__init__(parent)
        self._result: Optional[G2Result] = None
        self._threshold: float = float(threshold)

        self.figure = Figure(figsize=(6.5, 2.8), dpi=100, facecolor=self.BG_FIG)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self._init_axes()
        self.redraw()

    def _init_axes(self) -> None:
        ax = self.ax
        ax.set_facecolor(self.BG_AX)
        ax.tick_params(colors=self.FG_TEXT, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.grid(True, color=self.GRID_COLOR, linestyle=":", linewidth=0.7, alpha=0.7)
        ax.set_xlabel("Delay \u03c4 (ns)", color=self.FG_TEXT, fontsize=10)
        ax.set_ylabel("g(2)(\u03c4)", color=self.FG_TEXT, fontsize=10)

        self._thresh_line = ax.axhline(
            self._threshold,
            color=self.THRESH_RED,
            linestyle="--",
            linewidth=1.6,
            label=f"g(2) = {self._threshold:.2f} threshold",
            zorder=4,
        )
        self._zero_line = ax.axvline(0.0, color="#484f58", linestyle=":", linewidth=0.9, zorder=1)
        (self._data_line,) = ax.plot(
            [], [], color=self.DATA_CYAN, linewidth=1.3, alpha=0.9, label="Measured g(2)(\u03c4)", zorder=3
        )
        (self._fit_line,) = ax.plot([], [], color=self.FIT_AMBER, linewidth=2.0, label="Fit", zorder=5)
        self._data_line.set_visible(False)
        self._fit_line.set_visible(False)

        self._title_obj = ax.set_title("", color=self.FG_TEXT, fontsize=10.5, fontweight="bold", pad=6)
        self._legend = None
        self._legend_sig: tuple[float, bool, bool] = (-1.0, False, False)
        self._last_xlim: Optional[tuple[float, float]] = None
        self.figure.tight_layout()

    def set_threshold(self, threshold: float) -> None:
        self._threshold = float(threshold)
        self.redraw()

    def update_g2(self, result: Optional[G2Result]) -> None:
        self._result = result
        self.redraw()

    def clear(self) -> None:
        self._result = None
        self.redraw()

    def redraw(self) -> None:
        ax = self.ax
        self._thresh_line.set_ydata([self._threshold, self._threshold])
        self._thresh_line.set_label(f"g(2) = {self._threshold:.2f} threshold")

        title = "Live g(2)(\u03c4) — Waiting for PicoHarp 300 data"
        title_color = self.FG_TEXT
        y_min = 0.0
        y_max = 1.35
        has_data = False
        has_fit = False

        if self._result is not None:
            tau = np.asarray(self._result.tau_ns, dtype=float)
            g2 = np.asarray(self._result.g2_values, dtype=float)
            fit = np.asarray(self._result.g2_fit, dtype=float) if self._result.g2_fit is not None else None

            if tau.size > 0 and g2.size == tau.size:
                self._data_line.set_data(tau, g2)
                self._data_line.set_visible(True)
                has_data = True
                finite = g2[np.isfinite(g2)]
                if finite.size > 0:
                    y_min = min(0.0, float(np.min(finite)) * 1.15)
                    y_max = max(y_max, float(np.max(finite)) * 1.15)
                tau_finite = tau[np.isfinite(tau)]
                if tau_finite.size > 0:
                    x0, x1 = float(np.min(tau_finite)), float(np.max(tau_finite))
                    if x1 <= x0:
                        x0, x1 = x0 - 1.0, x1 + 1.0
                    if self._last_xlim != (x0, x1):
                        ax.set_xlim(x0, x1)
                        self._last_xlim = (x0, x1)
            else:
                self._data_line.set_data([], [])
                self._data_line.set_visible(False)

            if fit is not None and fit.size == tau.size and tau.size > 0:
                self._fit_line.set_data(tau, fit)
                self._fit_line.set_visible(True)
                has_fit = True
            else:
                self._fit_line.set_data([], [])
                self._fit_line.set_visible(False)

            decision = str(getattr(self._result, "decision", "")).lower()
            if decision == "single_photon" or (not decision and self._result.is_single_photon):
                verdict, title_color = "SINGLE PHOTON", "#ff5c5c"
            elif decision == "multi_photon":
                verdict, title_color = "MULTI-PHOTON", self.FG_TEXT
            elif decision == "inconclusive":
                verdict, title_color = "INCONCLUSIVE", self.FIT_AMBER
            elif decision == "low_signal":
                verdict, title_color = "LOW SIGNAL", "#8b949e"
            else:
                verdict, title_color = (decision.upper() if decision else "UNKNOWN"), self.FG_TEXT

            g0 = float(self._result.g2_zero)
            g0_err = float(self._result.g2_zero_err)
            val_txt = f"{g0:.3f} \u00b1 {g0_err:.3f}" if (np.isfinite(g0) and np.isfinite(g0_err)) else "N/A"
            title = f"g(2)(0) = {val_txt} [{self._result.excitation_mode.value.upper()}]  \u2022  {verdict}"
        else:
            self._data_line.set_data([], [])
            self._data_line.set_visible(False)
            self._fit_line.set_data([], [])
            self._fit_line.set_visible(False)

        ax.set_ylim(y_min, y_max)
        self._title_obj.set_text(title)
        self._title_obj.set_color(title_color)

        leg_sig = (round(self._threshold, 4), has_data, has_fit)
        if leg_sig != self._legend_sig or self._legend is None:
            handles = [h for h, show in ((self._data_line, has_data), (self._thresh_line, True), (self._fit_line, has_fit)) if show]
            labels = [h.get_label() for h in handles]
            if self._legend is not None:
                self._legend.remove()
            self._legend = ax.legend(
                handles, labels, loc="upper right", facecolor="#161b22", edgecolor="#30363d", fontsize=8, framealpha=0.88
            )
            for text in self._legend.get_texts():
                text.set_color(self.FG_TEXT)
            self._legend_sig = leg_sig

        self.canvas.draw_idle()
