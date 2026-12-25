"""PicoQuant Unified File Format (.phu histogram & .ptu T2 TTTR) reader, streaming correlator, and CSV exporters."""

from __future__ import annotations

import csv
import datetime
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.analysis.tcspc_analysis import normalize_by_baseline
from src.analysis.tttr_correlator import PH_T2_BASE_RES_PS, PH_T2_WRAPAROUND

# Unified Tag File Format constants (PicoQuant PHU / PTU v1.0)
TY_EMPTY8 = 0xFFFF0008
TY_BOOL8 = 0x00000008
TY_INT8 = 0x10000008
TY_BITSET64 = 0x11000008
TY_COLOR8 = 0x12000008
TY_FLOAT8 = 0x20000008
TY_TDATETIME = 0x21000008
TY_FLOAT8_ARRAY = 0x2001FFFF
TY_ANSI_STRING = 0x4001FFFF
TY_WIDE_STRING = 0x4002FFFF
TY_BINARY_BLOB = 0xFFFFFFFF

RT_PICOHARP_T2 = 0x00010203
RT_PICOHARP_T3 = 0x00010303

_TAG_HDR = struct.Struct("<32siI8s")
_EPOCH_DELPHI = datetime.datetime(1899, 12, 30, tzinfo=datetime.timezone.utc)


@dataclass
class PHUCurve:
    """Single histogram curve extracted from a PicoQuant .phu file."""

    name: str
    time_ns: np.ndarray
    counts: np.ndarray
    resolution_ps: float
    acq_time_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PTUData:
    """Decoded PicoHarp 300 T2 dataset from a PicoQuant .ptu file."""

    filepath: str
    record_type: int
    num_records: int
    global_res_ps: float
    acq_time_s: float
    raw_records: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


def decode_ph300_t2_ticks(
    records: np.ndarray,
    ofl_correction: int = 0,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Decode PicoHarp 300 32-bit T2 records into absolute int64 ticks (4 ps/tick).

    Returns (t0_ticks, t1_ticks, new_ofl_correction, last_tick).
    """
    recs = np.asarray(records, dtype=np.uint32)
    if recs.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, int(ofl_correction), int(ofl_correction)

    chan = (recs >> np.uint32(28)) & np.uint32(0x0F)
    ttag = (recs & np.uint32(0x0FFFFFFF)).astype(np.int64)

    is_special = chan == 15
    is_overflow = is_special & ((ttag & 0x0F) == 0)

    ofl_steps = np.cumsum(is_overflow, dtype=np.int64) * PH_T2_WRAPAROUND
    abs_ticks = int(ofl_correction) + ofl_steps + ttag
    new_ofl = int(ofl_correction) + int(ofl_steps[-1]) if ofl_steps.size else int(ofl_correction)

    non_ofl = ~is_overflow
    if np.any(non_ofl):
        last_tick = int(abs_ticks[np.flatnonzero(non_ofl)[-1]])
    else:
        last_tick = new_ofl

    t0 = abs_ticks[chan == 0]
    t1 = abs_ticks[chan == 1]
    return t0, t1, new_ofl, last_tick


def _accumulate_pairs_histogram(
    t_ref: np.ndarray,
    t_target: np.ndarray,
    window_ticks: int,
    bin_ticks: int,
    n_bins: int,
    hist: np.ndarray,
    max_batch_pairs: int = 2_000_000,
) -> int:
    """Accumulate (t_target - t_ref) in [-window_ticks, +window_ticks) into `hist`."""
    if t_ref.size == 0 or t_target.size == 0:
        return 0

    if t_ref.size > 1 and np.any(np.diff(t_ref) < 0):
        t_ref = np.sort(t_ref)
    if t_target.size > 1 and np.any(np.diff(t_target) < 0):
        t_target = np.sort(t_target)

    lo = np.searchsorted(t_target, t_ref - window_ticks, side="left")
    hi = np.searchsorted(t_target, t_ref + window_ticks, side="left")
    counts = hi - lo
    nz = np.flatnonzero(counts > 0)
    if nz.size == 0:
        return 0

    t_ref_nz = t_ref[nz]
    lo_nz = lo[nz]
    cnt_nz = counts[nz]

    total_pairs = int(np.sum(cnt_nz))
    cum = np.cumsum(cnt_nz, dtype=np.int64)
    start_idx = 0
    n_nz = nz.size

    while start_idx < n_nz:
        base_cum = int(cum[start_idx - 1]) if start_idx > 0 else 0
        target_cum = base_cum + max_batch_pairs
        end_idx = int(np.searchsorted(cum, target_cum, side="right"))
        if end_idx <= start_idx:
            end_idx = start_idx + 1

        b_ref = t_ref_nz[start_idx:end_idx]
        b_lo = lo_nz[start_idx:end_idx]
        b_cnt = cnt_nz[start_idx:end_idx]

        batch_pairs = int(np.sum(b_cnt))
        if batch_pairs > 0:
            pair_offsets = np.arange(batch_pairs, dtype=np.int64)
            group_starts = np.empty(b_cnt.size, dtype=np.int64)
            group_starts[0] = 0
            if b_cnt.size > 1:
                np.cumsum(b_cnt[:-1], out=group_starts[1:])
            intra_idx = pair_offsets - np.repeat(group_starts, b_cnt)
            tgt_idx = np.repeat(b_lo, b_cnt) + intra_idx

            dt = t_target[tgt_idx] - np.repeat(b_ref, b_cnt)
            bin_idx = (dt + window_ticks) // bin_ticks
            valid = (bin_idx >= 0) & (bin_idx < n_bins)
            if np.any(valid):
                hist += np.bincount(bin_idx[valid], minlength=n_bins).astype(np.uint64)

        start_idx = end_idx

    return total_pairs


class StreamingCrossCorrelator:
    """Streaming & batch multi-stop +/-tau cross-correlator (Ch0 <-> Ch1) for PicoHarp T2."""

    def __init__(
        self,
        window_ns: float = 200.0,
        bin_width_ps: float = 1000.0,
        tick_res_ps: float = float(PH_T2_BASE_RES_PS),
    ) -> None:
        self.tick_res_ps = float(max(0.1, tick_res_ps))
        self.bin_ticks = max(1, int(round(float(bin_width_ps) / self.tick_res_ps)))
        self.bin_width_ps = self.bin_ticks * self.tick_res_ps

        half_bins = max(10, int(round((float(window_ns) * 1000.0) / self.bin_width_ps)))
        self.n_bins = 2 * half_bins
        self.window_ticks = half_bins * self.bin_ticks
        self.window_ns = (self.window_ticks * self.tick_res_ps) / 1000.0

        self.tau_ns = (
            (np.arange(self.n_bins, dtype=np.float64) + 0.5) * self.bin_width_ps / 1000.0
            - self.window_ns
        )
        self.reset()

    def reset(self) -> None:
        self.hist = np.zeros(self.n_bins, dtype=np.uint64)
        self.n_ch0: int = 0
        self.n_ch1: int = 0
        self.total_pairs: int = 0
        self._ofl_correction: int = 0
        self._t_first_tick: Optional[int] = None
        self._t_last_tick: int = 0
        self._t0_tail = np.empty(0, dtype=np.int64)
        self._t1_tail = np.empty(0, dtype=np.int64)

    @property
    def duration_s(self) -> float:
        if self._t_first_tick is None or self._t_last_tick <= self._t_first_tick:
            return 0.0
        return (self._t_last_tick - self._t_first_tick) * (self.tick_res_ps * 1e-12)

    def feed_raw_t2(self, records: np.ndarray) -> tuple[int, int]:
        """Decode raw PicoHarp 300 uint32 T2 records and accumulate correlations."""
        t0, t1, new_ofl, last_tick = decode_ph300_t2_ticks(records, self._ofl_correction)
        self._ofl_correction = new_ofl
        if last_tick > self._t_last_tick:
            self._t_last_tick = last_tick
        self.feed_timestamps(t0, t1)
        return int(t0.size), int(t1.size)

    def feed_timestamps(self, t0: np.ndarray, t1: np.ndarray) -> None:
        """Feed sorted int64 tick timestamps for Ch0 and Ch1 (streaming-safe across chunks)."""
        t0 = np.asarray(t0, dtype=np.int64)
        t1 = np.asarray(t1, dtype=np.int64)

        if t0.size > 1 and np.any(np.diff(t0) < 0):
            t0 = np.sort(t0)
        if t1.size > 1 and np.any(np.diff(t1) < 0):
            t1 = np.sort(t1)

        candidates_min: list[int] = []
        candidates_max: list[int] = []
        if t0.size > 0:
            candidates_min.append(int(t0[0]))
            candidates_max.append(int(t0[-1]))
        if t1.size > 0:
            candidates_min.append(int(t1[0]))
            candidates_max.append(int(t1[-1]))
        if candidates_min:
            cmin = min(candidates_min)
            cmax = max(candidates_max)
            if self._t_first_tick is None or cmin < self._t_first_tick:
                self._t_first_tick = cmin
            if cmax > self._t_last_tick:
                self._t_last_tick = cmax

        self.n_ch0 += int(t0.size)
        self.n_ch1 += int(t1.size)

        w_ticks = self.window_ticks
        bt = self.bin_ticks
        nb = self.n_bins

        self.total_pairs += _accumulate_pairs_histogram(t0, t1, w_ticks, bt, nb, self.hist)

        if self._t0_tail.size > 0 and t1.size > 0:
            self.total_pairs += _accumulate_pairs_histogram(self._t0_tail, t1, w_ticks, bt, nb, self.hist)
        if t0.size > 0 and self._t1_tail.size > 0:
            self.total_pairs += _accumulate_pairs_histogram(t0, self._t1_tail, w_ticks, bt, nb, self.hist)

        cutoff = self._t_last_tick - w_ticks
        if t0.size > 0:
            prev0 = self._t0_tail[self._t0_tail >= cutoff] if self._t0_tail.size > 0 else self._t0_tail
            keep0 = t0[t0 >= cutoff]
            self._t0_tail = np.concatenate((prev0, keep0)) if prev0.size else keep0.copy()
        elif self._t0_tail.size > 0:
            self._t0_tail = self._t0_tail[self._t0_tail >= cutoff]

        if t1.size > 0:
            prev1 = self._t1_tail[self._t1_tail >= cutoff] if self._t1_tail.size > 0 else self._t1_tail
            keep1 = t1[t1 >= cutoff]
            self._t1_tail = np.concatenate((prev1, keep1)) if prev1.size else keep1.copy()
        elif self._t1_tail.size > 0:
            self._t1_tail = self._t1_tail[self._t1_tail >= cutoff]

    def get_g2(
        self,
        override_duration_s: Optional[float] = None,
        override_r0_hz: Optional[float] = None,
        override_r1_hz: Optional[float] = None,
        use_baseline: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (tau_ns, raw_counts, normalized_g2)."""
        counts = self.hist.astype(np.float64)
        tau_ns = self.tau_ns.copy()

        if use_baseline:
            return tau_ns, counts, normalize_by_baseline(counts)

        dur = float(override_duration_s) if (override_duration_s and override_duration_s > 0) else self.duration_s
        dt_s = self.bin_width_ps * 1e-12
        if dur <= 0.0 or dt_s <= 0.0:
            return tau_ns, counts, np.zeros_like(counts)

        if override_r0_hz is not None and override_r1_hz is not None and override_r0_hz > 0 and override_r1_hz > 0:
            r0 = float(override_r0_hz)
            r1 = float(override_r1_hz)
        else:
            r0 = self.n_ch0 / dur
            r1 = self.n_ch1 / dur

        if r0 <= 0.0 or r1 <= 0.0:
            return tau_ns, counts, np.zeros_like(counts)

        eff_t = np.maximum(dur - np.abs(tau_ns) * 1e-9, 1e-9)
        expected = r0 * r1 * dt_s * eff_t
        g2 = np.divide(counts, expected, out=np.zeros_like(counts), where=expected > 0.0)
        return tau_ns, counts, g2


def encode_timestamps_to_ph300_t2(
    t0_ticks: np.ndarray,
    t1_ticks: np.ndarray,
    start_ofl: int = 0,
) -> tuple[np.ndarray, int]:
    """Encode sorted Ch0/Ch1 int64 tick arrays into PicoHarp 300 uint32 T2 records."""
    n0, n1 = t0_ticks.size, t1_ticks.size
    if n0 == 0 and n1 == 0:
        return np.empty(0, dtype=np.uint32), start_ofl

    times = np.concatenate((t0_ticks, t1_ticks))
    chans = np.concatenate((np.zeros(n0, dtype=np.uint32), np.ones(n1, dtype=np.uint32)))
    order = np.argsort(times, kind="mergesort")
    times = times[order]
    chans = chans[order]

    wrap_idx = times // PH_T2_WRAPAROUND
    max_wrap = int(wrap_idx[-1])
    cur_wrap = start_ofl // PH_T2_WRAPAROUND

    if max_wrap <= cur_wrap:
        rel = (times - start_ofl).astype(np.uint32) & np.uint32(0x0FFFFFFF)
        return (chans << np.uint32(28)) | rel, start_ofl

    n_ofl = max_wrap - cur_wrap
    ofl_boundaries = (np.arange(cur_wrap + 1, max_wrap + 1, dtype=np.int64)) * PH_T2_WRAPAROUND
    insert_pos = np.searchsorted(times, ofl_boundaries, side="left")

    rel_ticks = (times - wrap_idx * PH_T2_WRAPAROUND).astype(np.uint32) & np.uint32(0x0FFFFFFF)
    photon_recs = (chans << np.uint32(28)) | rel_ticks

    out = np.empty(photon_recs.size + n_ofl, dtype=np.uint32)
    ofl_rec = np.uint32(0xF0000000)

    ofl_out_idx = insert_pos + np.arange(n_ofl, dtype=np.int64)
    mask = np.ones(out.size, dtype=bool)
    mask[ofl_out_idx] = False
    out[ofl_out_idx] = ofl_rec
    out[mask] = photon_recs

    return out, max_wrap * PH_T2_WRAPAROUND


def _delphi_datetime_str(days: float) -> str:
    try:
        dt = _EPOCH_DELPHI + datetime.timedelta(days=float(days))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(days)


def _read_unified_header(f: Any) -> tuple[str, str, dict[str, Any], dict[str, dict[int, Any]], int]:
    magic_raw = f.read(8)
    if len(magic_raw) < 8:
        raise ValueError("ファイルサイズが小さすぎます (Incomplete PicoQuant file).")
    magic = magic_raw.split(b"\x00", 1)[0].decode("latin1", errors="replace")

    ver_raw = f.read(8)
    if len(ver_raw) < 8:
        raise ValueError("ヘッダーのバージョン情報が不完全です。")
    version = ver_raw.split(b"\x00", 1)[0].decode("latin1", errors="replace").strip()

    global_tags: dict[str, Any] = {}
    indexed_tags: dict[str, dict[int, Any]] = {}

    while True:
        raw = f.read(_TAG_HDR.size)
        if len(raw) < _TAG_HDR.size:
            raise ValueError("Header_End に到達する前にファイルが終了しました。")

        ident_b, idx, typ, val_b = _TAG_HDR.unpack(raw)
        ident = ident_b.split(b"\x00", 1)[0].decode("latin1", errors="replace")
        val_i64 = struct.unpack("<q", val_b)[0]
        val_u64 = struct.unpack("<Q", val_b)[0]
        val_f64 = struct.unpack("<d", val_b)[0]

        val: Any
        if typ == TY_EMPTY8:
            val = None
        elif typ == TY_BOOL8:
            val = bool(val_i64)
        elif typ == TY_INT8:
            val = int(val_i64)
        elif typ in (TY_BITSET64, TY_COLOR8):
            val = int(val_u64)
        elif typ == TY_FLOAT8:
            val = float(val_f64)
        elif typ == TY_TDATETIME:
            val = _delphi_datetime_str(val_f64)
        elif typ == TY_FLOAT8_ARRAY:
            if val_i64 < 0:
                raise ValueError(f"不正な配列サイズです (tag={ident}, size={val_i64})")
            buf = f.read(int(val_i64))
            val = np.frombuffer(buf, dtype="<f8").copy()
        elif typ == TY_ANSI_STRING:
            if val_i64 < 0:
                raise ValueError(f"不正な文字列サイズです (tag={ident}, size={val_i64})")
            buf = f.read(int(val_i64))
            val = buf.split(b"\x00", 1)[0].decode("latin1", errors="replace")
        elif typ == TY_WIDE_STRING:
            if val_i64 < 0:
                raise ValueError(f"不正な文字列サイズです (tag={ident}, size={val_i64})")
            buf = f.read(int(val_i64))
            val = buf.decode("utf-16-le", errors="replace").rstrip("\x00")
        elif typ == TY_BINARY_BLOB:
            if val_i64 < 0:
                raise ValueError(f"不正なバイナリサイズです (tag={ident}, size={val_i64})")
            f.seek(int(val_i64), os.SEEK_CUR)
            val = f"<BinaryBlob:{val_i64}B>"
        else:
            raise ValueError(f"未対応のタグ型 0x{typ:08X} (tag={ident})")

        if idx >= 0:
            indexed_tags.setdefault(ident, {})[idx] = val
        else:
            global_tags[ident] = val

        if ident == "Header_End":
            return magic, version, global_tags, indexed_tags, f.tell()


def load_phu(filepath: str | Path) -> list[PHUCurve]:
    """Read histogram curves from a PicoQuant Unified `.phu` file."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"ファイルが見つかりません: {filepath}")

    with path.open("rb") as f:
        magic, version, gtags, itags, hdr_end = _read_unified_header(f)
        if not magic.startswith("PQHISTO"):
            raise ValueError(f"PHU ファイルではありません (magic={magic!r})。")

        data_offsets = itags.get("HistResDscr_DataOffset", {})
        num_curves = int(gtags.get("HistoResult_NumberOfCurves", len(data_offsets)))
        if num_curves <= 0:
            raise ValueError("PHU ファイルにヒストグラムカーブが含まれていません。")

        bits = int(gtags.get("HistoResult_BitsPerBin", 32))
        dtype = {16: np.dtype("<u2"), 32: np.dtype("<u4"), 64: np.dtype("<u8")}.get(bits, np.dtype("<u4"))

        bins_map = itags.get("HistResDscr_HistogramBins") or itags.get("HistResDtime_Bins") or {}
        res_map = itags.get("HistResDscr_MDescResolution") or itags.get("HistResDtime_Resolution") or {}
        offset_map = itags.get("HistResDscr_MDescOffset", {})
        default_res_s = float(
            gtags.get("MeasDesc_Resolution") or gtags.get("HW_BaseResolution") or 4.0e-12
        )
        acq_ms = float(gtags.get("MeasDesc_AcquisitionTime", 0.0))

        curves: list[PHUCurve] = []
        next_off = hdr_end
        for i in range(num_curves):
            n_bins = int(bins_map.get(i, 65536))
            off = int(data_offsets.get(i, next_off))
            res_s = float(res_map.get(i, default_res_s))
            if res_s <= 0.0:
                res_s = default_res_s
            res_ps = res_s * 1e12
            acq_offset_ns = float(offset_map.get(i, gtags.get("MeasDesc_Offset", 0.0)))

            f.seek(off, os.SEEK_SET)
            raw = f.read(n_bins * dtype.itemsize)
            if len(raw) < n_bins * dtype.itemsize:
                raise ValueError(f"PHU データが途中で途切れています (curve {i})。")
            counts = np.frombuffer(raw, dtype=dtype).astype(np.uint64, copy=True)
            next_off = off + n_bins * dtype.itemsize
            time_ns = acq_offset_ns + np.arange(n_bins, dtype=np.float64) * (res_ps / 1000.0)

            curves.append(
                PHUCurve(
                    name=f"{path.stem} [Ch{i}]" if num_curves > 1 else path.stem,
                    time_ns=time_ns,
                    counts=counts,
                    resolution_ps=res_ps,
                    acq_time_s=acq_ms / 1000.0 if acq_ms > 0 else 0.0,
                    metadata={
                        "version": version,
                        "comment": str(gtags.get("File_Comment", "")),
                        "acq_time_ms": acq_ms,
                    },
                )
            )
        return curves


def load_ptu_t2(filepath: str | Path, max_records: Optional[int] = None) -> PTUData:
    """Read a PicoQuant Unified `.ptu` file containing PicoHarp 300 T2 records (`0x00010203`)."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"ファイルが見つかりません: {filepath}")

    with path.open("rb") as f:
        magic, version, gtags, _itags, hdr_end = _read_unified_header(f)
        if not magic.startswith("PQTTTR"):
            raise ValueError(f"PTU ファイルではありません (magic={magic!r})。")

        rec_type = int(gtags.get("TTResultFormat_TTTRRecType", 0))
        if rec_type != RT_PICOHARP_T2:
            if rec_type == RT_PICOHARP_T3:
                raise ValueError(
                    "この PTU ファイルは PicoHarp T3 モード (0x00010303) です。"
                    "g(2)(tau) 相関解析には PicoHarp T2 モード (0x00010203) で記録した .ptu をご使用ください。"
                )
            raise ValueError(
                f"未対応の PTU レコード形式です (0x{rec_type:08X})。"
                f"PicoHarp 300 T2 (0x{RT_PICOHARP_T2:08X}) のみ対応しています。"
            )

        num_recs = int(gtags.get("TTResult_NumberOfRecords", 0))
        glob_res_s = float(gtags.get("MeasDesc_GlobalResolution", 4.0e-12))
        if glob_res_s <= 0.0:
            glob_res_s = float(PH_T2_BASE_RES_PS) * 1e-12
        acq_ms = float(gtags.get("MeasDesc_AcquisitionTime", 0.0))

        f.seek(hdr_end, os.SEEK_SET)
        file_bytes = os.path.getsize(path) - hdr_end
        avail_recs = file_bytes // 4
        to_read = avail_recs if num_recs <= 0 else min(num_recs, avail_recs)
        if max_records is not None and max_records > 0:
            to_read = min(to_read, int(max_records))

        raw = np.fromfile(f, dtype="<u4", count=to_read)

    return PTUData(
        filepath=str(path),
        record_type=rec_type,
        num_records=int(raw.size),
        global_res_ps=glob_res_s * 1e12,
        acq_time_s=acq_ms / 1000.0 if acq_ms > 0 else 0.0,
        raw_records=raw,
        metadata={
            "version": version,
            "comment": str(gtags.get("File_Comment", "")),
            "acq_time_ms": acq_ms,
        },
    )


def write_minimal_ptu_t2(
    filepath: str | Path,
    records: np.ndarray,
    global_res_s: float = 4.0e-12,
    acq_time_ms: int = 1000,
    comment: str = "QD Single-Photon Finder PicoHarp T2",
) -> None:
    """Write a valid PicoQuant Unified `.ptu` file with PicoHarp T2 records."""
    recs = np.asarray(records, dtype="<u4")
    path = Path(filepath)

    def _pack_tag(ident: str, typ: int, val_bytes: bytes, idx: int = -1) -> bytes:
        ident_b = ident.encode("latin1")[:32].ljust(32, b"\x00")
        return _TAG_HDR.pack(ident_b, idx, typ, val_bytes)

    with path.open("wb") as f:
        f.write(b"PQTTTR\x00\x00")
        f.write(b"1.0.00\x00\x00")
        f.write(_pack_tag("TTResultFormat_TTTRRecType", TY_INT8, struct.pack("<q", RT_PICOHARP_T2)))
        f.write(_pack_tag("TTResult_NumberOfRecords", TY_INT8, struct.pack("<q", int(recs.size))))
        f.write(_pack_tag("MeasDesc_GlobalResolution", TY_FLOAT8, struct.pack("<d", float(global_res_s))))
        f.write(_pack_tag("MeasDesc_AcquisitionTime", TY_INT8, struct.pack("<q", int(acq_time_ms))))
        comment_b = comment.encode("latin1") + b"\x00"
        f.write(_pack_tag("File_Comment", TY_ANSI_STRING, struct.pack("<q", len(comment_b))))
        f.write(comment_b)
        f.write(_pack_tag("Header_End", TY_EMPTY8, b"\x00" * 8))
        recs.tofile(f)


def correlate_ptu_t2(
    ptu: PTUData,
    window_ns: float = 200.0,
    bin_width_ps: float = 1000.0,
    chunk_size: int = 262_144,
) -> StreamingCrossCorrelator:
    """Correlate a loaded PTUData object in chunks using StreamingCrossCorrelator."""
    corr = StreamingCrossCorrelator(
        window_ns=window_ns,
        bin_width_ps=bin_width_ps,
        tick_res_ps=ptu.global_res_ps,
    )
    recs = ptu.raw_records
    for start in range(0, recs.size, chunk_size):
        corr.feed_raw_t2(recs[start : start + chunk_size])
    return corr


def export_g2_csv(
    filepath: str | Path,
    tau_ns: np.ndarray,
    counts: np.ndarray,
    g2: np.ndarray,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """Export tau (ns), coincidence counts, and normalized g^(2)(tau) to UTF-8 BOM CSV."""
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        if metadata:
            for k, v in metadata.items():
                f.write(f"# {k}: {v}\n")
        writer = csv.writer(f)
        writer.writerow(["tau_ns", "coincidence_counts", "g2_normalized"])
        for t, c, g in zip(tau_ns, counts, g2):
            writer.writerow([f"{float(t):.6f}", f"{int(round(float(c)))}", f"{float(g):.6f}"])


def export_histogram_csv(
    filepath: str | Path,
    time_ns: np.ndarray,
    counts: np.ndarray,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """Export TCSPC fluorescence decay time (ns) and counts to UTF-8 BOM CSV."""
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        if metadata:
            for k, v in metadata.items():
                f.write(f"# {k}: {v}\n")
        writer = csv.writer(f)
        writer.writerow(["time_ns", "counts"])
        for t, c in zip(time_ns, counts):
            writer.writerow([f"{float(t):.6f}", f"{int(round(float(c)))}"])
