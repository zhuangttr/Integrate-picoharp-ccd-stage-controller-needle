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
        self.redraw()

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
        ax.clear()
        ax.set_facecolor(self.BG_AX)
        ax.tick_params(colors=self.FG_TEXT, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.grid(True, color=self.GRID_COLOR, linestyle=":", linewidth=0.7, alpha=0.7)
        ax.set_xlabel("Delay \u03c4 (ns)", color=self.FG_TEXT, fontsize=10)
        ax.set_ylabel("g(2)(\u03c4)", color=self.FG_TEXT, fontsize=10)

        ax.axhline(self._threshold, color=self.THRESH_RED, linestyle="--", linewidth=1.6, label=f"g(2) = {self._threshold:.2f} threshold", zorder=4)
        ax.axvline(0.0, color="#484f58", linestyle=":", linewidth=0.9, zorder=1)

        title = "Live g(2)(\u03c4) — Waiting for PicoHarp 300 data"
        title_color = self.FG_TEXT
        y_max = 1.35

        if self._result is not None:
            tau = np.asarray(self._result.tau_ns, dtype=float)
            g2 = np.asarray(self._result.g2_values, dtype=float)
            fit = np.asarray(self._result.g2_fit, dtype=float) if self._result.g2_fit is not None else None

            if tau.size > 0 and g2.size == tau.size:
                ax.plot(tau, g2, color=self.DATA_CYAN, linewidth=1.3, alpha=0.9, label="Measured g(2)(\u03c4)", zorder=3)
                finite = g2[np.isfinite(g2)]
                if finite.size > 0:
                    y_max = max(y_max, float(np.max(finite)) * 1.15)
            if fit is not None and fit.size == tau.size and tau.size > 0:
                ax.plot(tau, fit, color=self.FIT_AMBER, linewidth=2.0, label="Fit", zorder=5)

            verdict = "SINGLE PHOTON" if self._result.is_single_photon else "MULTI-PHOTON"
            title_color = "#ff5c5c" if self._result.is_single_photon else self.FG_TEXT
            title = (
                f"g(2)(0) = {self._result.g2_zero:.3f} \u00b1 {self._result.g2_zero_err:.3f} "
                f"[{self._result.excitation_mode.value.upper()}]  \u2022  {verdict}"
            )

        ax.set_ylim(0.0, y_max)
        ax.set_title(title, color=title_color, fontsize=10.5, fontweight="bold", pad=6)
        leg = ax.legend(loc="upper right", facecolor="#161b22", edgecolor="#30363d", fontsize=8, framealpha=0.88)
        for text in leg.get_texts():
            text.set_color(self.FG_TEXT)

        self.figure.tight_layout()
        self.canvas.draw_idle()
