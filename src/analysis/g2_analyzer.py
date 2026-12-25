from __future__ import annotations

import math

import numpy as np
from scipy.optimize import curve_fit

from src.models import ExcitationMode, G2Result

_MIN_TOTAL_COINCIDENCES = 30


def _normalize_excitation_mode(mode: ExcitationMode | str) -> ExcitationMode:
    if isinstance(mode, ExcitationMode):
        return mode
    normalized = str(mode).strip().lower()
    if normalized == "pulsed":
        return ExcitationMode.PULSED
    return ExcitationMode.CW


def _cw_g2_model(tau: np.ndarray, amplitude: float, tau0: float, lifetime: float) -> np.ndarray:
    return 1.0 - amplitude * np.exp(-np.abs(tau - tau0) / lifetime)


class G2Analyzer:
    """Fast vectorized analyzer for CW and Pulsed HBT g^(2)(tau) histograms."""

    @staticmethod
    def analyze_histogram(
        tau_ns: np.ndarray,
        counts: np.ndarray,
        ch0_cps: float,
        ch1_cps: float,
        acquisition_time_s: float,
        excitation_mode: ExcitationMode | str = ExcitationMode.CW,
        pulse_period_ns: float = 12.5,
        single_photon_threshold: float = 0.50,
        early_reject_threshold: float = 0.72,
        confidence_z: float = 2.0,
    ) -> G2Result:
        mode = _normalize_excitation_mode(excitation_mode)
        tau = np.asarray(tau_ns, dtype=np.float64)
        hist = np.asarray(counts, dtype=np.float64)

        if tau.ndim != 1 or hist.ndim != 1 or tau.size != hist.size:
            raise ValueError("tau_ns and counts must be 1D arrays of equal length.")

        finite_tau = bool(np.all(np.isfinite(tau))) if tau.size > 0 else True
        finite_hist = bool(np.all(np.isfinite(hist))) if hist.size > 0 else True
        finite_period = math.isfinite(float(pulse_period_ns))
        if not (finite_tau and finite_hist and finite_period) or (hist.size > 0 and float(np.min(hist)) < 0.0):
            safe_tau = np.nan_to_num(tau, nan=0.0, posinf=0.0, neginf=0.0)
            safe_hist = np.maximum(np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
            zeros = np.zeros_like(safe_tau, dtype=np.float64)
            return G2Result(
                tau_ns=safe_tau,
                g2_values=zeros,
                g2_fit=zeros.copy(),
                g2_zero=1.0,
                g2_zero_err=1.0,
                lifetime_ns=0.0,
                is_single_photon=False,
                decision="low_signal",
                acquisition_time_s=float(acquisition_time_s),
                total_coincidences=0,
                ch0_cps=float(ch0_cps),
                ch1_cps=float(ch1_cps),
                excitation_mode=mode,
                histogram_counts=safe_hist,
            )

        total_coincidences = int(round(float(np.sum(hist)))) if hist.size > 0 else 0

        if tau.size == 0 or total_coincidences < _MIN_TOTAL_COINCIDENCES:
            zeros = np.zeros_like(tau, dtype=np.float64)
            return G2Result(
                tau_ns=tau,
                g2_values=zeros,
                g2_fit=zeros.copy(),
                g2_zero=1.0,
                g2_zero_err=1.0,
                lifetime_ns=0.0,
                is_single_photon=False,
                decision="low_signal",
                acquisition_time_s=float(acquisition_time_s),
                total_coincidences=total_coincidences,
                ch0_cps=float(ch0_cps),
                ch1_cps=float(ch1_cps),
                excitation_mode=mode,
                histogram_counts=hist.copy(),
            )

        if mode == ExcitationMode.PULSED:
            g2_values, g2_fit, g2_zero, g2_zero_err, lifetime_ns, baseline = (
                G2Analyzer._analyze_pulsed(tau, hist, float(pulse_period_ns))
            )
        else:
            g2_values, g2_fit, g2_zero, g2_zero_err, lifetime_ns, baseline = (
                G2Analyzer._analyze_cw(tau, hist)
            )

        decision, is_single_photon = G2Analyzer._classify(
            total_coincidences=total_coincidences,
            baseline=baseline,
            g2_zero=g2_zero,
            g2_zero_err=g2_zero_err,
            single_photon_threshold=float(single_photon_threshold),
            early_reject_threshold=float(early_reject_threshold),
            confidence_z=float(confidence_z),
        )

        return G2Result(
            tau_ns=tau,
            g2_values=g2_values,
            g2_fit=g2_fit,
            g2_zero=float(g2_zero),
            g2_zero_err=float(g2_zero_err),
            lifetime_ns=float(lifetime_ns),
            is_single_photon=is_single_photon,
            decision=decision,
            acquisition_time_s=float(acquisition_time_s),
            total_coincidences=total_coincidences,
            ch0_cps=float(ch0_cps),
            ch1_cps=float(ch1_cps),
            excitation_mode=mode,
            histogram_counts=hist.copy(),
        )

    @staticmethod
    def _classify(
        total_coincidences: int,
        baseline: float,
        g2_zero: float,
        g2_zero_err: float,
        single_photon_threshold: float,
        early_reject_threshold: float,
        confidence_z: float,
    ) -> tuple[str, bool]:
        if total_coincidences < _MIN_TOTAL_COINCIDENCES or baseline <= 0.0:
            return ("low_signal", False)
        if g2_zero + confidence_z * g2_zero_err < single_photon_threshold:
            return ("single_photon", True)
        if g2_zero - confidence_z * g2_zero_err > early_reject_threshold:
            return ("multi_photon", False)
        return ("inconclusive", False)

    @staticmethod
    def _analyze_cw(
        tau: np.ndarray,
        hist: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        max_abs_tau = float(np.max(np.abs(tau)))
        wing_mask = np.abs(tau) > 0.6 * max_abs_tau
        if not np.any(wing_mask):
            wing_mask = np.abs(tau) >= 0.5 * max_abs_tau
        if not np.any(wing_mask):
            wing_mask = np.ones_like(tau, dtype=bool)

        baseline = float(np.mean(hist[wing_mask]))
        if baseline <= 0.0:
            zeros = np.zeros_like(tau, dtype=np.float64)
            return (zeros, zeros.copy(), 1.0, 1.0, 0.0, 0.0)

        g2_values = hist / baseline
        dt_ns = float(np.median(np.abs(np.diff(tau)))) if tau.size > 1 else 0.256
        dt_ns = max(dt_ns, 1e-3)

        center_half_width = max(0.25, 0.5 * dt_ns)
        center_mask = np.abs(tau) <= center_half_width
        if not np.any(center_mask):
            center_idx = int(np.argmin(np.abs(tau)))
            center_mask = np.zeros_like(tau, dtype=bool)
            center_mask[center_idx] = True

        n_center = int(np.sum(center_mask))
        center_counts = float(np.sum(hist[center_mask]))
        expected_center = baseline * n_center
        wing_counts = float(np.sum(hist[wing_mask]))
        baseline_rel_err = 1.0 / math.sqrt(max(wing_counts, 1.0))

        direct_g2_zero = center_counts / expected_center
        direct_err = math.hypot(
            math.sqrt(max(center_counts, 1.0)) / expected_center,
            direct_g2_zero * baseline_rel_err,
        )

        sigma = np.sqrt(np.maximum(hist, 1.0)) / baseline
        a0 = float(np.clip(1.0 - direct_g2_zero, -0.2, 1.0))
        tau0_bound = min(5.0, max(0.5, 4.0 * dt_ns, 0.05 * max_abs_tau))
        life_min = max(0.25, 0.4 * dt_ns)
        life_max = max(20.0, 0.5 * max_abs_tau, life_min * 2.0)
        dip_bins = int(np.sum((np.abs(tau) <= 0.25 * max_abs_tau) & (g2_values < 0.75)))
        init_life = max(1.0, 0.5 * dip_bins * dt_ns) if dip_bins >= 2 else (3.0 if max_abs_tau >= 200.0 else 1.5)
        life_p0 = min(max(init_life, life_min * 1.05), life_max * 0.95)
        p0 = [a0, 0.0, life_p0]
        bounds = ([-0.5, -tau0_bound, life_min], [1.05, tau0_bound, life_max])

        try:
            popt, pcov = curve_fit(
                _cw_g2_model,
                tau,
                g2_values,
                p0=p0,
                sigma=sigma,
                absolute_sigma=True,
                bounds=bounds,
                maxfev=4000,
            )
            a_fit = float(popt[0])
            tau0_fit = float(popt[1])
            lifetime_fit = float(popt[2])
            cov_var = float(pcov[0, 0]) if pcov.shape == (3, 3) else float("nan")
            fit_err = math.sqrt(cov_var) if (math.isfinite(cov_var) and cov_var >= 0.0) else float("nan")

            is_degenerate = (
                (not math.isfinite(fit_err))
                or fit_err > 0.5
                or (abs(a_fit) >= 0.05 and lifetime_fit <= life_min * 1.05)
            )
            if not is_degenerate:
                g2_zero = float(np.clip(1.0 - a_fit, 0.0, 2.0))
                g2_zero_err = float(math.hypot(fit_err, g2_zero * baseline_rel_err))
                g2_fit = _cw_g2_model(tau, a_fit, tau0_fit, lifetime_fit)
                return (g2_values, g2_fit, g2_zero, g2_zero_err, lifetime_fit, baseline)
        except Exception:
            pass

        # Fallback 2-parameter fit with tau0 fixed at dip minimum (avoids |tau-tau0| cusp singularity for narrow dips)
        try:
            search_mask = np.abs(tau) <= tau0_bound
            if np.any(search_mask):
                sub_idx = np.flatnonzero(search_mask)
                tau0_fixed = float(tau[sub_idx[int(np.argmin(g2_values[sub_idx]))]])
            else:
                tau0_fixed = 0.0

            def _fixed_tau0_model(t: np.ndarray, amp: float, life: float) -> np.ndarray:
                return _cw_g2_model(t, amp, tau0_fixed, life)

            popt2, pcov2 = curve_fit(
                _fixed_tau0_model,
                tau,
                g2_values,
                p0=[a0, life_p0],
                sigma=sigma,
                absolute_sigma=True,
                bounds=([-0.5, life_min], [1.05, life_max]),
                maxfev=2000,
            )
            a2 = float(popt2[0])
            life2 = float(popt2[1])
            cov2 = float(pcov2[0, 0]) if pcov2.shape == (2, 2) else float("nan")
            err2 = math.sqrt(cov2) if (math.isfinite(cov2) and cov2 >= 0.0) else float("nan")
            if math.isfinite(err2) and err2 <= 0.5 and (abs(a2) < 0.05 or life2 > life_min * 1.05):
                g2_zero = float(np.clip(1.0 - a2, 0.0, 2.0))
                g2_zero_err = float(math.hypot(err2, g2_zero * baseline_rel_err))
                g2_fit = _cw_g2_model(tau, a2, tau0_fixed, life2)
                return (g2_values, g2_fit, g2_zero, g2_zero_err, life2, baseline)
        except Exception:
            pass

        g2_zero = float(np.clip(direct_g2_zero, 0.0, 2.0))
        g2_zero_err = float(max(direct_err, 1e-4))
        g2_fit = _cw_g2_model(tau, 1.0 - g2_zero, 0.0, 3.0)
        return (g2_values, g2_fit, g2_zero, g2_zero_err, 3.0, baseline)

    @staticmethod
    def _analyze_pulsed(
        tau: np.ndarray,
        hist: np.ndarray,
        pulse_period_ns: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        period = max(1.0, float(pulse_period_ns))
        half_win = 0.35 * period
        tau_min = float(np.min(tau))
        tau_max = float(np.max(tau))
        max_abs_tau = max(abs(tau_min), abs(tau_max))
        k_max = int(math.floor((max_abs_tau - half_win) / period))

        center_mask = np.abs(tau) <= half_win
        center_area = float(np.sum(hist[center_mask])) if np.any(center_mask) else 0.0

        side_areas: list[float] = []
        for k in range(-k_max, k_max + 1):
            if k == 0:
                continue
            center_k = k * period
            # Require full peak window coverage so asymmetric tau axes do not clip edge side-peaks
            if center_k - half_win < tau_min - 1e-9 or center_k + half_win > tau_max + 1e-9:
                continue
            mask_k = np.abs(tau - center_k) <= half_win
            if np.any(mask_k):
                side_areas.append(float(np.sum(hist[mask_k])))

        if not side_areas or float(np.mean(side_areas)) <= 0.0:
            zeros = np.zeros_like(tau, dtype=np.float64)
            return (zeros, zeros.copy(), 1.0, 1.0, 0.0, 0.0)

        n_side = len(side_areas)
        side_total = float(np.sum(side_areas))
        side_mean = side_total / n_side

        g2_zero = float(np.clip(center_area / side_mean, 0.0, 2.5))
        rel_s = math.sqrt(max(side_total, 1.0)) / side_total
        g2_zero_err = float(
            math.hypot(math.sqrt(max(center_area, 1.0)) / side_mean, g2_zero * rel_s)
        )

        # Normalize curve by side-peak max so plot y-axis is intuitive (~1.0 at side peaks)
        side_peak_height = max(float(np.max(hist[~center_mask])) if np.any(~center_mask) else 1.0, 1.0)
        g2_values = hist / side_peak_height
        g2_fit = g2_values.copy()
        return (g2_values, g2_fit, g2_zero, g2_zero_err, 0.25 * period, side_mean)
