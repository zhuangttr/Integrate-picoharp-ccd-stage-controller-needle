"""TCSPC fluorescence lifetime (tau / FWHM) and two-level antibunching g^(2)(tau) analysis.

Unifies the analysis algorithms from PicoHarpEasyUI and PicoHarpG2Viewer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class LifetimeStats:
    """Summary statistics and optional single-exponential decay fit for a TCSPC curve."""

    total_counts: int
    peak_counts: float
    peak_time_ns: float
    fwhm_ps: Optional[float]
    tau_ns: Optional[float]
    fit_time_ns: Optional[np.ndarray]
    fit_counts: Optional[np.ndarray]
    r_squared: Optional[float]


@dataclass
class AntibunchingFitResult:
    """Result of two-level antibunching fit: g^(2)(tau) = 1 - (1 - g0) * exp(-|tau - tau0| / tau_c)."""

    g2_zero: float
    tau0_ns: float
    tau_c_ns: float
    r_squared: float
    tau_fit_ns: np.ndarray
    g2_fit: np.ndarray


def normalize_by_baseline(counts: np.ndarray, wing_fraction: float = 0.2) -> np.ndarray:
    """Normalize coincidence counts by median of outer wings (far from tau=0)."""
    y = np.asarray(counts, dtype=np.float64)
    n = y.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    w = max(5, int(n * wing_fraction))
    if 2 * w < n:
        wings = np.concatenate((y[:w], y[-w:]))
    else:
        wings = y
    nz = wings[wings > 0]
    base = float(np.median(nz)) if nz.size >= 3 else float(np.mean(wings))
    if base <= 0.0:
        return np.zeros_like(y)
    return y / base


def normalize_histogram_g2(
    counts: np.ndarray,
    resolution_ps: float,
    elapsed_s: float,
    r0_hz: float,
    r1_hz: float,
    use_baseline: bool = False,
) -> np.ndarray:
    """Normalize Histogram-mode coincidence counts to g^(2)(tau)."""
    y = np.asarray(counts, dtype=np.float64)
    if y.size == 0:
        return np.empty(0, dtype=np.float64)
    if use_baseline:
        return normalize_by_baseline(y)

    dt_s = float(resolution_ps) * 1e-12
    expected = float(r0_hz) * float(r1_hz) * dt_s * float(elapsed_s)
    if expected <= 0.0:
        return normalize_by_baseline(y)
    return y / expected


def rebin_histogram(
    x_ns: np.ndarray,
    counts: np.ndarray,
    factor: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rebin a 1-D histogram by integer `factor` (summing counts, averaging time axis)."""
    f = max(1, int(factor))
    if f <= 1 or counts.size < f:
        return x_ns, counts
    n_out = counts.size // f
    trimmed_len = n_out * f
    t_out = x_ns[:trimmed_len].reshape(n_out, f).mean(axis=1)
    c_out = counts[:trimmed_len].reshape(n_out, f).sum(axis=1)
    return t_out, c_out


def _antibunching_model(tau: np.ndarray, g0: float, tau0: float, tau_c: float) -> np.ndarray:
    return 1.0 - (1.0 - g0) * np.exp(-np.abs(tau - tau0) / tau_c)


def fit_antibunching(
    tau_ns: np.ndarray,
    g2: np.ndarray,
    tau_min_ns: Optional[float] = None,
    tau_max_ns: Optional[float] = None,
) -> Optional[AntibunchingFitResult]:
    """Fit two-level antibunching g^(2)(tau) = 1 - (1 - g^(2)(0)) * exp(-|tau - tau0| / tau_c)."""
    t = np.asarray(tau_ns, dtype=np.float64)
    y = np.asarray(g2, dtype=np.float64)
    if t.size < 7 or y.size != t.size:
        return None

    mask = np.isfinite(t) & np.isfinite(y)
    if tau_min_ns is not None:
        mask &= t >= float(tau_min_ns)
    if tau_max_ns is not None:
        mask &= t <= float(tau_max_ns)

    t_fit = t[mask]
    y_fit = y[mask]
    if t_fit.size < 7 or float(np.max(y_fit)) <= 0.0:
        return None

    span = float(t_fit[-1] - t_fit[0])
    if span <= 0.0:
        return None

    if y_fit.size >= 9:
        kernel = np.ones(3, dtype=np.float64) / 3.0
        y_smooth = np.convolve(y_fit, kernel, mode="same")
        y_smooth[0] = y_fit[0]
        y_smooth[-1] = y_fit[-1]
    else:
        y_smooth = y_fit

    min_idx = int(np.argmin(y_smooth))
    tau0_init = float(t_fit[min_idx])
    g0_init = float(np.clip(y_smooth[min_idx], 0.0, 1.5))

    half_lvl = g0_init + 0.5 * (1.0 - g0_init)
    if g0_init < 0.85:
        below = np.flatnonzero(y_smooth < half_lvl)
        if below.size >= 2:
            fwhm_est = float(t_fit[below[-1]] - t_fit[below[0]])
            tau_c_init = max(span * 0.005, fwhm_est / (2.0 * np.log(2.0)))
        else:
            tau_c_init = max(0.5, span * 0.05)
    else:
        tau_c_init = max(0.5, span * 0.05)

    dt_min = max(1e-3, float(np.median(np.diff(t_fit))) * 0.25)
    tau_c_init = float(np.clip(tau_c_init, dt_min * 2.0, span * 2.0))

    try:
        popt, _ = curve_fit(
            _antibunching_model,
            t_fit,
            y_fit,
            p0=[g0_init, tau0_init, tau_c_init],
            bounds=(
                [0.0, float(t_fit[0]), dt_min],
                [3.0, float(t_fit[-1]), max(span * 5.0, 100.0)],
            ),
            maxfev=4000,
        )
    except Exception:
        return None

    g0_opt, tau0_opt, tau_c_opt = float(popt[0]), float(popt[1]), float(popt[2])
    y_pred = _antibunching_model(t_fit, g0_opt, tau0_opt, tau_c_opt)

    ss_res = float(np.sum((y_fit - y_pred) ** 2))
    ss_tot = float(np.sum((y_fit - float(np.mean(y_fit))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    r2 = float(np.clip(r2, -1.0, 1.0))

    n_plot = min(1200, max(300, t_fit.size))
    t_curve = np.linspace(float(t_fit[0]), float(t_fit[-1]), n_plot)
    g2_curve = _antibunching_model(t_curve, g0_opt, tau0_opt, tau_c_opt)

    return AntibunchingFitResult(
        g2_zero=g0_opt,
        tau0_ns=tau0_opt,
        tau_c_ns=tau_c_opt,
        r_squared=r2,
        tau_fit_ns=t_curve,
        g2_fit=g2_curve,
    )


def _single_exp(t: np.ndarray, amp: float, tau: float, bg: float) -> np.ndarray:
    return amp * np.exp(-t / tau) + bg


def _estimate_background(y: np.ndarray, peak_idx: int) -> float:
    peak_val = float(y[peak_idx])
    if peak_idx >= 30:
        pre = y[: max(10, int(peak_idx * 0.75))]
        nz_pre = pre[pre > 0]
        if len(nz_pre) >= 10:
            bg = float(np.median(nz_pre))
            if bg < 0.25 * peak_val:
                return bg
        return float(np.percentile(pre, 20))

    nz = y[y > 0]
    if len(nz) >= 10:
        bg = float(np.percentile(nz, 5))
        if bg < 0.25 * peak_val:
            return bg
    return 0.0


def _compute_fwhm_ps(
    t: np.ndarray, y: np.ndarray, peak_idx: int, bg: float
) -> tuple[Optional[float], int]:
    peak_val = float(y[peak_idx])
    if peak_val <= bg or len(y) < 3:
        return None, 1

    half = bg + 0.5 * (peak_val - bg)

    left_t: Optional[float] = None
    left_idx = peak_idx
    for i in range(peak_idx, 0, -1):
        if y[i - 1] <= half:
            y0, y1 = float(y[i - 1]), float(y[i])
            t0, t1 = float(t[i - 1]), float(t[i])
            frac = (half - y0) / (y1 - y0) if y1 != y0 else 0.5
            left_t = t0 + frac * (t1 - t0)
            left_idx = i - 1
            break

    right_t: Optional[float] = None
    right_idx = peak_idx
    n = len(y)
    for i in range(peak_idx, n - 1):
        if y[i + 1] <= half:
            y0, y1 = float(y[i]), float(y[i + 1])
            t0, t1 = float(t[i]), float(t[i + 1])
            frac = (y0 - half) / (y0 - y1) if y0 != y1 else 0.5
            right_t = t0 + frac * (t1 - t0)
            right_idx = i + 1
            break

    if left_t is None or right_t is None or right_t <= left_t:
        return None, max(1, right_idx - left_idx)

    return (right_t - left_t) * 1000.0, max(1, right_idx - left_idx)


def _find_tail_window(
    y: np.ndarray,
    peak_idx: int,
    bg: float,
    fwhm_bins: int,
) -> tuple[int, int]:
    n = len(y)
    peak_val = float(y[peak_idx])

    thresh_start = bg + 0.85 * (peak_val - bg)
    start_idx = peak_idx + 1
    for i in range(peak_idx + 1, min(n, peak_idx + max(20, 4 * fwhm_bins))):
        if y[i] <= thresh_start:
            start_idx = i
            break
    else:
        start_idx = min(n - 1, peak_idx + max(1, fwhm_bins // 2))

    end_idx = n
    zero_run = 0
    zero_run_limit = max(25, fwhm_bins * 2)
    stop_floor = max(bg + 2.0, 0.001 * peak_val)
    below_floor_run = 0
    below_floor_limit = max(80, fwhm_bins * 4)

    for i in range(start_idx, n):
        val = float(y[i])
        if val <= 0.0:
            zero_run += 1
            if zero_run >= zero_run_limit:
                end_idx = i - zero_run + 1
                break
        else:
            zero_run = 0

        if val <= stop_floor:
            below_floor_run += 1
            if below_floor_run >= below_floor_limit:
                end_idx = i - below_floor_run + 1
                break
        else:
            below_floor_run = 0

    if end_idx - start_idx > 20:
        tail_y = y[start_idx:end_idx]
        win = max(5, min(25, len(tail_y) // 40))
        running_min = peak_val
        for k in range(win, len(tail_y) - win):
            local_mean = float(np.mean(tail_y[k : k + win]))
            if local_mean < running_min:
                running_min = local_mean
            elif local_mean > max(running_min * 4.0, bg + 0.08 * peak_val):
                end_idx = start_idx + k
                break

    return start_idx, max(start_idx, end_idx)


def _fit_single_exponential(
    t_tail: np.ndarray, y_tail: np.ndarray, bg_init: float
) -> tuple[Optional[float], Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
    if len(t_tail) < 6:
        return None, None, None, None

    t0 = float(t_tail[0])
    dt = t_tail - t0
    span = float(dt[-1] - dt[0])
    if span <= 0.0:
        return None, None, None, None

    y_net = y_tail - bg_init
    pos_mask = y_net > max(2.0, 0.02 * float(np.max(y_tail)))
    if int(np.sum(pos_mask)) < 4:
        pos_mask = y_tail > 0.0
    if int(np.sum(pos_mask)) < 4:
        return None, None, None, None

    dt_pos = dt[pos_mask]
    log_y = np.log(np.maximum(y_tail[pos_mask] - bg_init, 1e-6))
    try:
        slope, intercept = np.polyfit(dt_pos, log_y, 1, w=np.sqrt(np.maximum(y_tail[pos_mask], 1.0)))
    except Exception:
        slope, intercept = -1.0 / max(span * 0.25, 0.1), float(np.log(max(float(y_tail[0]), 1.0)))

    if slope < -1e-6:
        tau0 = float(np.clip(-1.0 / slope, 1e-3, max(span * 10.0, 1000.0)))
    else:
        tau0 = max(span * 0.2, 0.5)
    amp0 = float(np.clip(np.exp(intercept), 1.0, float(np.max(y_tail)) * 5.0))
    bg0 = float(max(0.0, bg_init))

    if len(dt) > 2500:
        idx = np.linspace(0, len(dt) - 1, 2500, dtype=int)
        dt_fit = dt[idx]
        y_fit = y_tail[idx]
    else:
        dt_fit = dt
        y_fit = y_tail

    sigma_w = np.sqrt(np.maximum(y_fit, 1.0))

    amp_f, tau_f, bg_f = amp0, tau0, bg0
    try:
        popt, _ = curve_fit(
            _single_exp,
            dt_fit,
            y_fit,
            p0=[amp0, tau0, bg0],
            sigma=sigma_w,
            absolute_sigma=False,
            bounds=(
                [0.0, 1e-3, 0.0],
                [float(np.max(y_tail)) * 20.0 + 1.0, max(span * 20.0, 1e4), float(np.max(y_tail)) + 1.0],
            ),
            maxfev=2500,
        )
        amp_f, tau_f, bg_f = float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        if slope >= -1e-6:
            return None, None, None, None

    if len(t_tail) > 1000:
        plot_idx = np.linspace(0, len(t_tail) - 1, 1000, dtype=int)
        fit_t = t_tail[plot_idx]
    else:
        fit_t = t_tail.copy()
    fit_y = _single_exp(fit_t - t0, amp_f, tau_f, bg_f)

    y_pred_all = _single_exp(dt, amp_f, tau_f, bg_f)
    ss_res = float(np.sum((y_tail - y_pred_all) ** 2))
    ss_tot = float(np.sum((y_tail - float(np.mean(y_tail))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    r2 = float(np.clip(r2, -1.0, 1.0))

    return tau_f, fit_t, fit_y, r2


def analyze_lifetime_histogram(
    time_ns: np.ndarray,
    counts: np.ndarray,
    t_min_ns: float | None = None,
    t_max_ns: float | None = None,
    do_fit: bool = True,
) -> LifetimeStats:
    """Analyze a TCSPC histogram curve within optional ROI `[t_min_ns, t_max_ns]`."""
    t_all = np.asarray(time_ns, dtype=np.float64)
    y_all = np.asarray(counts, dtype=np.float64)

    if len(t_all) == 0 or len(y_all) == 0 or len(t_all) != len(y_all):
        return LifetimeStats(0, 0.0, 0.0, None, None, None, None, None)

    mask = np.ones(len(t_all), dtype=bool)
    if t_min_ns is not None:
        mask &= t_all >= float(t_min_ns)
    if t_max_ns is not None:
        mask &= t_all <= float(t_max_ns)

    t = t_all[mask]
    y = y_all[mask]
    if len(y) == 0 or float(np.max(y)) <= 0.0:
        return LifetimeStats(0, 0.0, float(t[0]) if len(t) else 0.0, None, None, None, None, None)

    total_counts = int(round(float(np.sum(y))))
    peak_idx = int(np.argmax(y))
    peak_counts = float(y[peak_idx])
    peak_time_ns = float(t[peak_idx])

    bg = _estimate_background(y, peak_idx)
    fwhm_ps, fwhm_bins = _compute_fwhm_ps(t, y, peak_idx, bg)

    tau_ns: Optional[float] = None
    fit_t: Optional[np.ndarray] = None
    fit_y: Optional[np.ndarray] = None
    r_squared: Optional[float] = None

    if do_fit and peak_counts >= 10.0:
        start_idx, end_idx = _find_tail_window(y, peak_idx, bg, fwhm_bins)
        if end_idx - start_idx >= 6:
            tau_ns, fit_t, fit_y, r_squared = _fit_single_exponential(
                t[start_idx:end_idx], y[start_idx:end_idx], bg
            )

    return LifetimeStats(
        total_counts=total_counts,
        peak_counts=peak_counts,
        peak_time_ns=peak_time_ns,
        fwhm_ps=fwhm_ps,
        tau_ns=tau_ns,
        fit_time_ns=fit_t,
        fit_counts=fit_y,
        r_squared=r_squared,
    )
