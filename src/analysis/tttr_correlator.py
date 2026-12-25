from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

# PicoHarp 300 T2 wraparound constant (official PicoQuant specification, 4 ps base ticks)
PH_T2_WRAPAROUND = 210698240
PH_T2_BASE_RES_PS = 4


def decode_picoharp_t2_records(
    raw_records: np.ndarray,
    base_resolution_ps: int = PH_T2_BASE_RES_PS,
    initial_overflow: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Decode PicoHarp 300 32-bit T2 TTTR records into (ch0_ps, ch1_ps, final_overflow).

    Each 32-bit T2 record packs:
      - bits [31:28]: channel (0 or 1 for detectors, 0xF for special/overflow/marker)
      - bits [27:0] : 28-bit arrival time in base_resolution_ps (4 ps) ticks
    When channel == 0xF and (time & 0xF) == 0, the record signals a T2 timer wraparound
    (+210,698,240 ticks).
    """
    recs = np.asarray(raw_records, dtype=np.uint32)
    if recs.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return (empty, empty.copy(), int(initial_overflow))

    channel = (recs >> 28) & 0xF
    time_28 = (recs & 0x0FFFFFFF).astype(np.int64)

    is_overflow = (channel == 0xF) & ((time_28 & 0xF) == 0)
    ofl_counts = np.cumsum(is_overflow, dtype=np.int64)
    final_overflow = int(initial_overflow + int(ofl_counts[-1]))

    ofl_ticks = (int(initial_overflow) + ofl_counts) * PH_T2_WRAPAROUND
    true_ps = (ofl_ticks + time_28) * int(base_resolution_ps)

    ch0_ps = true_ps[channel == 0]
    ch1_ps = true_ps[channel == 1]
    return (ch0_ps, ch1_ps, final_overflow)


def correlate_t2_timestamps(
    ch0_ps: np.ndarray,
    ch1_ps: np.ndarray,
    max_lag_ns: float = 600.0,
    bin_ns: float = 1.0,
    offset_ns: float = 0.0,
    chunk_size: int = 200_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact two-sided cross-correlation histogram (tau = t1 - t0 - offset).

    Vectorized O(N log N) searchsorted implementation suitable for multi-million
    photon T2 streams (e.g. 5 min @ 30 kcps per channel) with low memory footprint.
    """
    if max_lag_ns <= 0 or bin_ns <= 0:
        raise ValueError("max_lag_ns and bin_ns must be positive.")

    half_bins = max(1, int(round(float(max_lag_ns) / float(bin_ns))))
    n_bins = 2 * half_bins + 1
    tau_ns = np.arange(-half_bins, half_bins + 1, dtype=np.float64) * float(bin_ns)
    counts = np.zeros(n_bins, dtype=np.int64)

    t0_all = np.asarray(ch0_ps, dtype=np.int64)
    t1_all = np.asarray(ch1_ps, dtype=np.int64)
    if t0_all.size == 0 or t1_all.size == 0:
        return (tau_ns, counts)

    if offset_ns != 0.0:
        t1_all = t1_all - int(round(float(offset_ns) * 1000.0))

    # Ensure sorted order for searchsorted (almost always already sorted in T2 streams)
    if t1_all.size > 1 and np.any(t1_all[1:] < t1_all[:-1]):
        t1_all = np.sort(t1_all)

    bin_ps = float(bin_ns) * 1000.0
    left_edge_ps = (-half_bins - 0.5) * bin_ps
    right_edge_ps = (half_bins + 0.5) * bin_ps
    # Keep searchsorted bounds in exact int64 so timestamps > 9,007 s (~2.5 h) do not lose float64 precision
    left_bound_ps = int(math.floor(left_edge_ps))
    right_bound_ps = int(math.ceil(right_edge_ps))
    max_pairs_per_batch = 5_000_000

    step = max(1000, int(chunk_size))
    for start in range(0, t0_all.size, step):
        t0 = t0_all[start : start + step]
        lo = np.searchsorted(t1_all, t0 + left_bound_ps, side="left")
        hi = np.searchsorted(t1_all, t0 + right_bound_ps, side="right")
        pair_counts = hi - lo
        valid = pair_counts > 0
        if not np.any(valid):
            continue

        v_lo = lo[valid]
        v_counts = pair_counts[valid]
        v_t0 = t0[valid]

        # Sub-batch valid t0 entries to bound peak memory under extreme bursts or large lag windows
        batch_start = 0
        n_valid = int(v_counts.size)
        while batch_start < n_valid:
            running = 0
            batch_end = batch_start
            while batch_end < n_valid:
                c = int(v_counts[batch_end])
                if batch_end > batch_start and running + c > max_pairs_per_batch:
                    break
                running += c
                batch_end += 1

            b_lo = v_lo[batch_start:batch_end]
            b_counts = v_counts[batch_start:batch_end]
            b_t0 = v_t0[batch_start:batch_end]
            total_pairs = running

            t0_rep = np.repeat(b_t0, b_counts)
            starts = np.repeat(b_lo, b_counts)
            cum = np.cumsum(b_counts, dtype=np.int64)
            offsets = np.arange(total_pairs, dtype=np.int64) - np.repeat(cum - b_counts, b_counts)
            diffs_ps = t1_all[starts + offsets] - t0_rep

            bin_idx = np.floor((diffs_ps.astype(np.float64) - left_edge_ps) / bin_ps).astype(np.int64)
            in_range = (bin_idx >= 0) & (bin_idx < n_bins)
            if np.any(in_range):
                counts += np.bincount(bin_idx[in_range], minlength=n_bins)

            batch_start = batch_end

    return (tau_ns, counts)


def read_ptu_t2(file_path: str | Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Read a PicoHarp 300 T2 `.ptu` file and return (tags, ch0_ps, ch1_ps)."""
    tyEmpty8 = 0xFFFF0008
    tyBool8 = 0x00000008
    tyInt8 = 0x10000008
    tyBitSet64 = 0x11000008
    tyColor8 = 0x12000008
    tyFloat8 = 0x20000008
    tyTDateTime = 0x21000008
    tyFloat8Array = 0x2001FFFF
    tyAnsiString = 0x4001FFFF
    tyWideString = 0x4002FFFF
    tyBinaryBlob = 0xFFFFFFFF

    path = Path(file_path)
    with path.open("rb") as f:
        magic = f.read(8).rstrip(b"\x00").decode("ascii", errors="replace")
        if magic != "PQTTTR":
            raise ValueError(f"Unsupported PTU file magic: {magic!r}")
        _version = f.read(8)
        tags: dict[str, Any] = {}
        def _read_exact(n_bytes: int) -> bytes:
            if n_bytes < 0:
                raise ValueError(f"Invalid negative field length in PTU header: {n_bytes}")
            data = f.read(n_bytes)
            if len(data) != n_bytes:
                raise ValueError(f"Truncated PTU header (expected {n_bytes} bytes, got {len(data)}).")
            return data

        while True:
            tag_ident = _read_exact(32).rstrip(b"\x00").decode("ascii", errors="replace")
            tag_idx = struct.unpack("<i", _read_exact(4))[0]
            tag_type = struct.unpack("<I", _read_exact(4))[0]
            if tag_type == tyEmpty8:
                _read_exact(8)
                val: Any = None
            elif tag_type == tyBool8:
                val = bool(struct.unpack("<q", _read_exact(8))[0])
            elif tag_type == tyInt8:
                val = struct.unpack("<q", _read_exact(8))[0]
            elif tag_type in (tyBitSet64, tyColor8):
                val = struct.unpack("<Q", _read_exact(8))[0]
            elif tag_type in (tyFloat8, tyTDateTime):
                val = struct.unpack("<d", _read_exact(8))[0]
            elif tag_type == tyAnsiString:
                size = struct.unpack("<q", _read_exact(8))[0]
                val = _read_exact(size).rstrip(b"\x00").decode("ascii", errors="replace")
            elif tag_type == tyWideString:
                size = struct.unpack("<q", _read_exact(8))[0]
                val = _read_exact(size).decode("utf-16le", errors="replace").rstrip("\x00")
            elif tag_type in (tyFloat8Array, tyBinaryBlob):
                size = struct.unpack("<q", _read_exact(8))[0]
                if size < 0:
                    raise ValueError(f"Invalid negative array/blob size in PTU header: {size}")
                f.seek(size, 1)
                val = None
            else:
                _read_exact(8)
                val = None
            key = f"{tag_ident}({tag_idx})" if tag_idx != -1 else tag_ident
            tags[key] = val
            if tag_ident == "Header_End":
                break

        rec_type = tags.get("TTResultFormat_TTTRRecType")
        if rec_type is not None and int(rec_type) != 0x00010203:
            raise ValueError(
                f"Unsupported PTU record type 0x{int(rec_type):08X}; expected PicoHarp 300 T2 (0x00010203)."
            )
        num_records = int(tags.get("TTResult_NumberOfRecords", 0))
        glob_res_s = float(tags.get("MeasDesc_GlobalResolution", 4e-12))
        base_res_ps = max(1, int(round(glob_res_s * 1e12)))
        read_count = num_records if num_records > 0 else -1
        raw = np.fromfile(f, dtype=np.uint32, count=read_count)

    ch0_ps, ch1_ps, _ = decode_picoharp_t2_records(raw, base_resolution_ps=base_res_ps)
    return (tags, ch0_ps, ch1_ps)
