from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np


@dataclass
class VirtualEmitter:
    """A simulated quantum-dot droplet/emitter on the sample plane."""

    x_um: float
    y_um: float
    scatter_amplitude: float = 18000.0  # Red-laser scattering signal (16-bit ADU)
    scatter_sigma_um: float = 1.2
    pl_peak_cps: float = 45000.0  # Total SPCM count rate (Ch0 + Ch1) at exact center
    pl_offset_x_um: float = 0.0  # Slight offset between scatter center & actual QD
    pl_offset_y_um: float = 0.0
    pl_sigma_um: float = 0.35  # Confocal PSF width
    g2_zero_true: float = 0.12  # < 0.5 => single photon, >= 0.5 => multi-photon
    lifetime_ns: float = 3.5
    label: str = ""


class VirtualSampleWorld:
    """Shared physically-coherent virtual bench for SimStage, SimDispenser, SimThorCam, SimPicoHarp."""

    def __init__(self, seed: int = 42) -> None:
        self._lock = threading.RLock()
        self._rng = np.random.default_rng(seed)
        self.stage_x_um: float = 0.0
        self.stage_y_um: float = 0.0
        self.needle_retracted: bool = True
        self.emitters: list[VirtualEmitter] = []
        self.dark_count_cps: float = 120.0
        self.background_pl_cps: float = 400.0

    def populate_default_sample(self) -> None:
        """Populate a realistic mix of single-photon QDs, multi-QD clusters, and non-emitting debris."""
        with self._lock:
            self.emitters = [
                # True single-photon emitters (g2(0) < 0.5)
                VirtualEmitter(0.0, 0.0, 22000.0, 1.1, 52000.0, 0.15, -0.10, 0.35, 0.08, 3.2, "SP-1"),
                VirtualEmitter(40.0, 0.0, 19500.0, 1.3, 46000.0, -0.20, 0.15, 0.35, 0.18, 4.1, "SP-2"),
                VirtualEmitter(80.0, 40.0, 24000.0, 1.0, 60000.0, 0.10, 0.25, 0.35, 0.05, 2.8, "SP-3"),
                # Multi-photon QD clusters (g2(0) >= 0.75)
                VirtualEmitter(80.0, 0.0, 28000.0, 1.5, 85000.0, 0.05, -0.05, 0.40, 0.88, 3.0, "MP-1"),
                VirtualEmitter(0.0, 40.0, 26000.0, 1.4, 72000.0, -0.10, 0.10, 0.40, 0.95, 2.5, "MP-2"),
                # Dust / dried solvent with bright red scatter but no PL
                VirtualEmitter(40.0, 40.0, 21000.0, 1.2, 200.0, 0.0, 0.0, 0.40, 1.00, 3.0, "DUST-1"),
            ]

    def add_dispensed_droplet(self, x_um: float, y_um: float) -> VirtualEmitter:
        """Called by SimDispenser when a droplet is deposited at (x_um, y_um)."""
        with self._lock:
            # Avoid duplicating an already-present emitter at the same spot
            for em in self.emitters:
                if np.hypot(em.x_um - x_um, em.y_um - y_um) < 2.0:
                    return em
            is_single = bool(self._rng.random() < 0.45)
            em = VirtualEmitter(
                x_um=float(x_um),
                y_um=float(y_um),
                scatter_amplitude=float(self._rng.uniform(16000.0, 26000.0)),
                scatter_sigma_um=float(self._rng.uniform(0.9, 1.4)),
                pl_peak_cps=float(self._rng.uniform(35000.0, 65000.0)),
                pl_offset_x_um=float(self._rng.uniform(-0.35, 0.35)),
                pl_offset_y_um=float(self._rng.uniform(-0.35, 0.35)),
                pl_sigma_um=0.35,
                g2_zero_true=float(self._rng.uniform(0.05, 0.28) if is_single else self._rng.uniform(0.80, 0.99)),
                lifetime_ns=float(self._rng.uniform(2.2, 5.0)),
                label=f"DROP-{len(self.emitters) + 1}",
            )
            self.emitters.append(em)
            return em

    def set_stage_position(self, x_um: float, y_um: float) -> None:
        with self._lock:
            self.stage_x_um = float(x_um)
            self.stage_y_um = float(y_um)

    def get_stage_position(self) -> tuple[float, float]:
        with self._lock:
            return (self.stage_x_um, self.stage_y_um)

    def sample_pl_at(self, x_um: float, y_um: float) -> tuple[float, float, float]:
        """Return (total_cps, effective_g2_zero, effective_lifetime_ns) at stage position (x_um, y_um)."""
        with self._lock:
            total_sig = 0.0
            weighted_g2 = 0.0
            weighted_tau = 0.0
            for em in self.emitters:
                dx = x_um - (em.x_um + em.pl_offset_x_um)
                dy = y_um - (em.y_um + em.pl_offset_y_um)
                r2 = dx * dx + dy * dy
                s2 = em.pl_sigma_um * em.pl_sigma_um
                if r2 < 25.0 * s2:
                    contrib = em.pl_peak_cps * float(np.exp(-0.5 * r2 / s2))
                    total_sig += contrib
                    weighted_g2 += contrib * em.g2_zero_true
                    weighted_tau += contrib * em.lifetime_ns
            bg = self.dark_count_cps * 2.0 + self.background_pl_cps
            total = total_sig + bg
            if total_sig <= 1.0:
                return (total, 1.0, 3.0)
            # Background dilutes antibunching: g2_eff(0) = 1 - (S/(S+B))^2 * (1 - g2_true)
            sbr = total_sig / total
            g2_sig = weighted_g2 / total_sig
            g2_eff = 1.0 - (sbr * sbr) * (1.0 - g2_sig)
            tau_eff = weighted_tau / total_sig
            return (total, float(np.clip(g2_eff, 0.0, 1.2)), float(tau_eff))

    def get_emitters_snapshot(self) -> list[VirtualEmitter]:
        with self._lock:
            return list(self.emitters)
