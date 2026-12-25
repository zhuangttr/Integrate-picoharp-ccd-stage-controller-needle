from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from src.models import G2Result, ScatterSpot, SpotStatus, StitchedMap

_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "Yu Gothic",
    "Meiryo",
    "MS Gothic",
    "Noto Sans CJK JP",
    "IPAGothic",
    "Hiragino Sans",
)


@lru_cache(maxsize=1)
def _find_cjk_font_family() -> str | None:
    installed = {f.name for f in fontManager.ttflist}
    for candidate in _CJK_FONT_CANDIDATES:
        if candidate in installed:
            return candidate
    return None


def _text_fontproperties(text: str) -> FontProperties | None:
    if any(ord(ch) > 0x7F for ch in text):
        fam = _find_cjk_font_family()
        if fam is not None:
            return FontProperties(family=fam)
    return None

_SCALEBAR_CANDIDATES_UM: tuple[float, ...] = (
    0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0,
)


def compute_display_contrast_bounds(
    image: np.ndarray,
    bit_depth: int | None = None,
) -> tuple[float, float]:
    """Compute sparse-signal-aware display contrast bounds (prevents 8-bit dark-field whiteout)."""
    raw = np.asarray(image)
    if raw.ndim == 3:
        raw = raw.mean(axis=2)
    h, w = raw.shape[:2]
    if raw.size == 0:
        return 0.0, 1.0
    is_int = np.issubdtype(raw.dtype, np.integer)
    sample = raw[::4, ::4] if (h >= 64 and w >= 64) else raw
    arr = np.asarray(sample, dtype=np.float32)
    finite = arr if is_int else arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0, 1.0
    vmin, p995 = (float(v) for v in np.percentile(finite, [1.0, 99.5]))
    if not np.isfinite(vmin) or not np.isfinite(p995):
        vmin = float(np.min(finite))
        p995 = float(np.max(finite))

    # Full-frame max catches sparse 1-3 px spots missed by 4x4 subsampling
    if is_int:
        img_max = float(np.max(raw))
    else:
        full_fin = raw[np.isfinite(raw)]
        img_max = float(np.max(full_fin)) if full_fin.size > 0 else p995

    vmax = p995
    low_bit = bit_depth is not None and int(bit_depth) <= 8
    sparse_threshold = 12.0 if low_bit else 8.0
    if (vmax - vmin) < sparse_threshold:
        if img_max <= vmin + 5.0:
            # Pure dark frame (e.g. 0..3 ADU noise): avoid stretching 1-ADU quantization into white snow
            vmax = max(vmax, vmin + 16.0)
        else:
            # Dark background + sparse bright spots: keep noise dark, show faint 6-9 ADU spots AND 255 blobs
            vmax = min(img_max, max(vmin + 24.0, vmin + 0.15 * (img_max - vmin)))

    if vmax <= vmin:
        return vmin - 1.0, vmin + 1.0
    return float(vmin), float(vmax)


def _compute_contrast_bounds(image: np.ndarray) -> tuple[float, float]:
    return compute_display_contrast_bounds(image)


def downsample_max_for_display(image: np.ndarray, max_dim: int = 4096) -> np.ndarray:
    """Block-max downsample oversized panoramas so bright QD spots stay visible without 1GB matplotlib spikes."""
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    h, w = arr.shape[:2]
    if h <= max_dim and w <= max_dim:
        return arr
    fx = max(1, int(np.ceil(w / float(max_dim))))
    fy = max(1, int(np.ceil(h / float(max_dim))))
    pad_h = (fy - (h % fy)) % fy
    pad_w = (fx - (w % fx)) % fx
    if pad_h > 0 or pad_w > 0:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")
    nh = arr.shape[0] // fy
    nw = arr.shape[1] // fx
    return arr.reshape(nh, fy, nw, fx).max(axis=(1, 3))


def _choose_scalebar_um(width_um: float) -> float:
    if width_um <= 0.0 or not np.isfinite(width_um):
        return 10.0
    target = 0.18 * width_um
    best = min(_SCALEBAR_CANDIDATES_UM, key=lambda c: abs(c - target))
    if best >= 0.45 * width_um:
        return round(target, 2) if target < 1.0 else round(target, 1)
    return best


def _format_scalebar_label(length_um: float) -> str:
    if length_um >= 1.0 and abs(length_um - round(length_um)) < 1e-6:
        return f"{int(round(length_um))} \u00b5m"
    return f"{length_um:g} \u00b5m"


def _status_name(status: SpotStatus | str) -> str:
    if isinstance(status, Enum):
        return status.name
    return str(status).upper()


def _g2_decision_text(spot: ScatterSpot, g2: G2Result) -> tuple[str, bool]:
    decision_attr = getattr(g2, "decision", None)
    is_sp_attr = getattr(g2, "is_single_photon", None)
    is_single_photon = (
        bool(is_sp_attr)
        if is_sp_attr is not None
        else (spot.status == SpotStatus.SINGLE_PHOTON or float(g2.g2_zero) < 0.5)
    )
    if isinstance(decision_attr, Enum):
        label = decision_attr.value.replace("_", " ").upper()
    elif isinstance(decision_attr, str) and decision_attr.strip():
        label = decision_attr.strip()
    elif is_single_photon:
        label = "SINGLE PHOTON"
    else:
        label = _status_name(spot.status).replace("_", " ")
    return label, is_single_photon


def render_annotated_map(
    stitched_map: StitchedMap,
    spots: Sequence[ScatterSpot],
    output_path: Path | str,
    title: str = "QD Single-Photon Map",
) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_img = np.asarray(stitched_map.image)
    if raw_img.ndim == 3:
        raw_img = raw_img.mean(axis=2)
    vmin, vmax = compute_display_contrast_bounds(
        raw_img, bit_depth=getattr(stitched_map, "bit_depth", None)
    )
    img = downsample_max_for_display(raw_img, max_dim=4096)

    x_min = float(stitched_map.x_min_um)
    x_max = float(stitched_map.x_max_um)
    y_min = float(stitched_map.y_min_um)
    y_max = float(stitched_map.y_max_um)
    width_um = max(abs(x_max - x_min), 1e-6)
    height_um = max(abs(y_max - y_min), 1e-6)
    min_span = min(width_um, height_um)
    is_wide_strip = (width_um / height_um) > 6.0

    fig = Figure(figsize=(13.5, 5.2) if is_wide_strip else (10.5, 8.5), dpi=180, facecolor="#101318")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor="#0b0d11")

    ax.imshow(
        img,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        extent=[x_min, x_max, y_min, y_max],
        interpolation="nearest",
        aspect="auto" if is_wide_strip else "equal",
    )

    single_photon_spots: list[ScatterSpot] = []
    multi_photon_spots: list[ScatterSpot] = []
    low_signal_spots: list[ScatterSpot] = []
    other_spots: list[ScatterSpot] = []

    for spot in spots:
        if spot.status == SpotStatus.SINGLE_PHOTON:
            single_photon_spots.append(spot)
        elif spot.status == SpotStatus.MULTI_PHOTON:
            multi_photon_spots.append(spot)
        elif spot.status == SpotStatus.LOW_SIGNAL:
            low_signal_spots.append(spot)
        else:
            other_spots.append(spot)

    if other_spots:
        ax.scatter(
            [s.best_x_um for s in other_spots],
            [s.best_y_um for s in other_spots],
            s=36,
            facecolors="none",
            edgecolors="#d4b84a",
            linewidths=1.0,
            alpha=0.70,
            zorder=3,
        )

    if low_signal_spots:
        ax.scatter(
            [s.best_x_um for s in low_signal_spots],
            [s.best_y_um for s in low_signal_spots],
            s=32,
            c="#9aa0a6",
            marker="x",
            linewidths=1.0,
            alpha=0.65,
            zorder=4,
        )

    if multi_photon_spots:
        ax.scatter(
            [s.best_x_um for s in multi_photon_spots],
            [s.best_y_um for s in multi_photon_spots],
            s=46,
            facecolors="none",
            edgecolors="#38bdf8",
            linewidths=1.1,
            alpha=0.78,
            zorder=5,
        )

    circle_radius = max(0.018 * min_span, float(stitched_map.um_per_px) * 4.0)
    cross_half = circle_radius * 1.45

    for spot in single_photon_spots:
        sx = float(spot.best_x_um)
        sy = float(spot.best_y_um)

        if is_wide_strip:
            # Display-space marker stays circular when aspect="auto" stretches wide panorama strips
            ax.plot(
                [sx],
                [sy],
                marker="o",
                markersize=14,
                markerfacecolor="none",
                markeredgecolor="#ff1744",
                markeredgewidth=2.2,
                linestyle="none",
                zorder=10,
            )
            ax.plot(
                [sx],
                [sy],
                marker="+",
                markersize=18,
                color="#ff1744",
                markeredgewidth=1.5,
                linestyle="none",
                zorder=11,
            )
        else:
            ring = Circle(
                (sx, sy),
                radius=circle_radius,
                facecolor="none",
                edgecolor="#ff1744",
                linewidth=2.3,
                zorder=10,
            )
            ax.add_patch(ring)

            ax.plot([sx - cross_half, sx + cross_half], [sy, sy], color="#ff1744", linewidth=1.5, alpha=0.95, zorder=11)
            ax.plot([sx, sx], [sy - cross_half, sy + cross_half], color="#ff1744", linewidth=1.5, alpha=0.95, zorder=11)

        if spot.g2_result is not None:
            label_text = f"#{spot.spot_id} g2(0)={spot.g2_result.g2_zero:.2f}"
        else:
            label_text = f"#{spot.spot_id}"

        x_frac = (sx - x_min) / width_um
        y_frac = (sy - y_min) / height_um
        dx_pt = -10 if x_frac > 0.78 else 10
        dy_pt = -14 if y_frac > 0.85 else 10
        ha = "right" if x_frac > 0.78 else "left"
        va = "top" if y_frac > 0.85 else "bottom"

        ax.annotate(
            label_text,
            xy=(sx, sy),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.5,
            fontweight="bold",
            color="#ffffff",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#d50000",
                "edgecolor": "#ff8a80",
                "linewidth": 1.0,
                "alpha": 0.94,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "#ff1744",
                "linewidth": 1.0,
                "shrinkA": 0,
                "shrinkB": 4,
            },
            zorder=12,
        )

    bar_um = _choose_scalebar_um(width_um)
    margin_x = 0.04 * width_um
    margin_y = 0.045 * height_um
    bar_height = 0.012 * height_um
    bar_x0 = x_max - margin_x - bar_um
    bar_y0 = y_min + margin_y

    ax.add_patch(
        Rectangle(
            (bar_x0 - 0.01 * width_um, bar_y0 - 0.012 * height_um),
            bar_um + 0.02 * width_um,
            bar_height + 0.048 * height_um,
            facecolor="#0b0d11",
            edgecolor="none",
            alpha=0.72,
            zorder=13,
        )
    )
    ax.add_patch(
        Rectangle(
            (bar_x0, bar_y0),
            bar_um,
            bar_height,
            facecolor="#ffffff",
            edgecolor="#101318",
            linewidth=0.6,
            zorder=14,
        )
    )
    ax.text(
        bar_x0 + bar_um * 0.5,
        bar_y0 + bar_height + 0.008 * height_um,
        _format_scalebar_label(bar_um),
        color="#ffffff",
        fontsize=8.5,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=15,
    )

    total_count = len(spots)
    sp_count = len(single_photon_spots)
    summary_text = f"Single Photon: {sp_count} / Total: {total_count}"
    ax.text(
        0.02,
        0.98,
        summary_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#ffffff",
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "#181c24",
            "edgecolor": "#ff1744" if sp_count > 0 else "#525866",
            "linewidth": 1.3,
            "alpha": 0.90,
        },
        zorder=16,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="#ff1744", markerfacecolor="none", markeredgecolor="#ff1744", markeredgewidth=2.0, markersize=9, linestyle="-", linewidth=1.2, label="Single Photon"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#38bdf8", markeredgewidth=1.2, markersize=6.5, label="Multi-Photon"),
        Line2D([0], [0], marker="x", color="none", markeredgecolor="#9aa0a6", markeredgewidth=1.2, markersize=6.0, label="Low Signal"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#d4b84a", markeredgewidth=1.1, markersize=6.0, label="Detected / Other"),
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="#181c24",
        edgecolor="#3a404d",
        framealpha=0.88,
        fontsize=8.2,
        labelcolor="#f1f5f9",
    )
    legend.set_zorder(16)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("X Stage Position (\u00b5m)", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Y Stage Position (\u00b5m)", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    title_fp = _text_fontproperties(title)
    ax.set_title(
        title,
        color="#ffffff",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
        fontproperties=title_fp,
    )
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#475569")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    fig.clear()
    return out_path


def render_g2_plot(
    spot: ScatterSpot,
    g2: G2Result,
    output_path: Path | str,
) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tau_ns = np.asarray(g2.tau_ns, dtype=np.float64)
    g2_vals = np.asarray(g2.g2_values, dtype=np.float64)
    g2_fit = np.asarray(g2.g2_fit, dtype=np.float64) if g2.g2_fit is not None else None

    fig = Figure(figsize=(7.2, 4.8), dpi=160, facecolor="#ffffff")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor="#ffffff")

    ax.plot(tau_ns, g2_vals, marker="o", markersize=3.2, linestyle="-", linewidth=0.9, color="#1e3a8a", alpha=0.78, label="Measured $g^{(2)}(\\tau)$", zorder=3)
    if g2_fit is not None and g2_fit.shape == tau_ns.shape and g2_fit.size > 0:
        ax.plot(tau_ns, g2_fit, linestyle="-", linewidth=2.0, color="#dc2626", label="Exponential Fit", zorder=4)

    ax.axhline(0.5, color="#e11d48", linestyle="--", linewidth=1.5, label="Threshold $g^{(2)}(0) = 0.5$", zorder=2)
    ax.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=1)

    decision_label, is_sp = _g2_decision_text(spot, g2)
    lifetime_ns = getattr(g2, "lifetime_ns", float("nan"))
    lifetime_str = f"{float(lifetime_ns):.2f} ns" if np.isfinite(lifetime_ns) else "N/A"

    metrics_text = (
        f"$g^{{(2)}}(0) = {float(g2.g2_zero):.3f} \\pm {float(g2.g2_zero_err):.3f}$\n"
        f"Lifetime: {lifetime_str}\n"
        f"Decision: {decision_label}\n"
        f"Pos: ({spot.best_x_um:.2f}, {spot.best_y_um:.2f}) \u00b5m"
    )
    badge_edge = "#dc2626" if is_sp else "#64748b"
    badge_bg = "#fef2f2" if is_sp else "#f8fafc"

    ax.text(
        0.97,
        0.05,
        metrics_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": badge_bg, "edgecolor": badge_edge, "linewidth": 1.2, "alpha": 0.94},
        zorder=6,
    )

    y_max = 1.35
    if g2_vals.size > 0 and np.any(np.isfinite(g2_vals)):
        y_max = max(1.35, float(np.nanmax(g2_vals)) * 1.15)
    ax.set_ylim(0.0, y_max)
    ax.set_xlabel("Delay $\\tau$ (ns)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.set_ylabel("$g^{(2)}(\\tau)$", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.set_title(f"Spot #{spot.spot_id} — Second-Order Correlation $g^{{(2)}}(\\tau)$", fontsize=11.5, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color="#94a3b8")
    ax.legend(loc="upper right", frameon=True, fontsize=8.3, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    fig.clear()
    return out_path
