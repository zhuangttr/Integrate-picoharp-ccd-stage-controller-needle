from __future__ import annotations

import ctypes
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.pq_file_io import StreamingCrossCorrelator
from src.analysis.tcspc_analysis import normalize_histogram_g2
from src.analysis.tttr_correlator import correlate_t2_timestamps, decode_picoharp_t2_records
from src.config import PicoHarpConfig
from src.models import EmergencyStopError, ExcitationMode, HardwareError
from src.sim_world import VirtualSampleWorld

logger = logging.getLogger(__name__)

PH_HISTCHAN = 65536
PH_MODE_HIST = 0
PH_MODE_T2 = 2
PH_TTREADMAX = 131072
PH_FLAG_FIFOFULL = 0x0003
PH_FLAG_OVERFLOW = 0x0040
PH_BASE_RESOLUTION_PS = 4
PH_MAX_BINNING = 7
PH_REQUIRED_SYNC_DIVIDER = 1  # "None" in PicoHarp 300 GUI — mandatory for HBT g^(2)

PICOHARP_DLL_CANDIDATES: tuple[Path, ...] = (
    Path(r"C:\Windows\System32\phlib64.dll"),
    Path(r"C:\Program Files\PicoQuant\PicoHarp 300\phlib64.dll"),
    Path(r"C:\Program Files\PicoQuant\PicoHarp 300 v3.0\phlib64.dll"),
    Path(r"C:\Program Files\PicoQuant\PHLib\phlib64.dll"),
    Path(r"C:\Program Files\PicoQuant\PicoHarp 300 Software\phlib64.dll"),
    Path(r"C:\Program Files\PicoQuant\PH300-PHLibv30\demos\64\c\TTTRmode\PHLib64.dll"),
    Path(r"C:\Program Files (x86)\PicoQuant\PicoHarp 300\phlib64.dll"),
)


def _normalize_acquisition_mode(mode: str | None) -> str:
    val = str(mode or "t2").strip().lower()
    return "histogram" if val in ("hist", "histogram", "0") else "t2"

_SIM_CW_COINCIDENCE_SCALE = 150.0
_SIM_PULSED_COINCIDENCE_SCALE = 12.0


def _normalize_excitation_mode(mode: ExcitationMode | str) -> ExcitationMode:
    if isinstance(mode, ExcitationMode):
        return mode
    normalized = str(mode).strip().lower()
    if normalized == "pulsed":
        return ExcitationMode.PULSED
    return ExcitationMode.CW


@dataclass
class LivePicoHarpSettings:
    """Interactive live acquisition settings for integrated PicoHarpG2Viewer + PicoHarpEasyUI panel."""

    live_mode: str = "g2_t2"  # "g2_t2" | "g2_hist" | "lifetime"
    acq_time_ms: int = 30_000
    binning: int = 4  # Histogram/Lifetime: 4 ps * 2^binning
    hist_offset_ns: int = 0  # Hardware PH_SetOffset (ns)
    hist_tau0_ns: float = 50.0  # Cable zero-delay shift for g2_hist display
    sync_divider: int = 1  # Always 1 in g2_t2 / g2_hist; 1/2/4/8 allowed in lifetime mode
    sync_offset_ps: int = 0  # -99999..99999 ps
    cfd0_level_mv: int = 30
    cfd0_zero_mv: int = 20
    cfd1_level_mv: int = 30
    cfd1_zero_mv: int = 20
    stop_on_overflow: bool = False
    stop_at_counts: int = 65535
    corr_window_ns: float = 200.0
    corr_bin_ps: float = 1000.0

    def clamped(self) -> "LivePicoHarpSettings":
        mode = str(self.live_mode or "g2_t2").strip().lower()
        if mode not in ("g2_t2", "g2_hist", "lifetime"):
            mode = "g2_t2"
        sdiv = int(self.sync_divider)
        if mode != "lifetime" or sdiv not in (1, 2, 4, 8):
            sdiv = 1
        return LivePicoHarpSettings(
            live_mode=mode,
            acq_time_ms=max(100, min(36_000_000, int(self.acq_time_ms))),
            binning=max(0, min(PH_MAX_BINNING, int(self.binning))),
            hist_offset_ns=max(0, min(100_000_000, int(self.hist_offset_ns))),
            hist_tau0_ns=float(self.hist_tau0_ns),
            sync_divider=sdiv,
            sync_offset_ps=max(-99_999, min(99_999, int(self.sync_offset_ps))),
            cfd0_level_mv=max(0, min(800, int(self.cfd0_level_mv))),
            cfd0_zero_mv=max(0, min(20, int(self.cfd0_zero_mv))),
            cfd1_level_mv=max(0, min(800, int(self.cfd1_level_mv))),
            cfd1_zero_mv=max(0, min(20, int(self.cfd1_zero_mv))),
            stop_on_overflow=bool(self.stop_on_overflow),
            stop_at_counts=max(1, min(65535, int(self.stop_at_counts))),
            corr_window_ns=float(np.clip(self.corr_window_ns, 20.0, 20_000.0)),
            corr_bin_ps=float(np.clip(self.corr_bin_ps, 4.0, 500_000.0)),
        )


@dataclass
class LivePicoHarpSnapshot:
    """Thread-safe snapshot returned by PicoHarp300Driver.poll_live_session()."""

    running: bool
    live_mode: str  # "g2_t2" | "g2_hist" | "lifetime"
    elapsed_s: float
    target_s: float
    ch0_rate_hz: int
    ch1_rate_hz: int
    x_ns: np.ndarray  # tau_ns (for g2_*) or time_ns (for lifetime)
    counts: np.ndarray
    g2: np.ndarray  # normalized g^(2)(tau) for g2_* modes; empty for lifetime
    bin_width_ps: float
    total_counts: int
    fifo_full: bool = False
    overflow: bool = False
    warnings: list[str] = field(default_factory=list)


def diagnose_picoharp_usb() -> dict[str, str]:
    """Read-only Windows diagnostic for PicoHarp 300 USB status (VID_0E0D&PID_0003) & pqusb.sys."""
    info = {
        "usb_present": "unknown",
        "serial": "",
        "driver_status": "",
        "pqusb_present": "no",
        "summary_jp": "",
    }
    if os.name != "nt":
        info["summary_jp"] = "Windows 環境ではありません。"
        return info

    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    pqusb_exists = any(
        (windir / "System32" / "drivers" / name).is_file()
        for name in ("pqusb.sys", "pqusb64.sys")
    )
    info["pqusb_present"] = "yes" if pqusb_exists else "no"

    try:
        import winreg

        enum_path = r"SYSTEM\CurrentControlSet\Enum\USB\VID_0E0D&PID_0003"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, enum_path) as k:
                sub_serial = winreg.EnumKey(k, 0)
                info["serial"] = sub_serial
                with winreg.OpenKey(k, sub_serial) as sk:
                    try:
                        cfg_flags, _ = winreg.QueryValueEx(sk, "ConfigFlags")
                    except OSError:
                        cfg_flags = 0
                    try:
                        svc, _ = winreg.QueryValueEx(sk, "Service")
                    except OSError:
                        svc = ""
                    info["usb_present"] = "detected"
                    if not svc or (cfg_flags & 0x40):
                        info["driver_status"] = "Code 28 (ドライバ未インストール)"
                    else:
                        info["driver_status"] = f"Service={svc}"
        except FileNotFoundError:
            info["usb_present"] = "not_found"
            info["driver_status"] = "USB未検出"
    except Exception:
        pass

    parts: list[str] = []
    if info["usb_present"] == "detected":
        parts.append(f"USB本体登録済 (S/N: {info['serial']}, {info['driver_status']})")
    elif info["usb_present"] == "not_found":
        parts.append("PicoHarp 300 (VID_0E0D&PID_0003) がUSBに見つかりません")
    if not pqusb_exists:
        parts.append("pqusb.sys ドライバ未導入")
    info["summary_jp"] = " / ".join(parts) if parts else "診断情報なし"
    return info


class PicoHarp300Driver:
    """Driver for the PicoQuant PicoHarp 300 TCSPC module.

    Supports both live hardware control via ``phlib64.dll`` (Windows) and a
    physically realistic Poisson simulation mode driven by ``VirtualSampleWorld``.
    Always enforces ``sync_divider = 1`` (None) for photon correlation.
    """

    def __init__(
        self,
        config: PicoHarpConfig,
        sim_world: VirtualSampleWorld | None = None,
        sim_time_scale: float = 0.02,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self._sim_world = sim_world
        self._sim_time_scale = max(0.0, float(sim_time_scale))
        self._rng = np.random.default_rng(seed)

        self._lock = threading.RLock()
        self._dll_dir_handles: list[Any] = []
        self._registered_dll_dirs: set[str] = set()
        self._connected: bool = False
        self._dll: Any = None
        self._dll_path: str = ""
        self._hw_model: str = ""
        self._hw_serial: str = ""
        self._lib_version: str = ""
        self._sync_divider: int = PH_REQUIRED_SYNC_DIVIDER
        self._acquisition_mode: str = _normalize_acquisition_mode(getattr(config, "acquisition_mode", "t2"))
        self._resolution_ps: int = int(config.resolution_ps)
        self._ch1_offset_ps: int = int(config.ch1_offset_ps)
        self._applied_cfg: tuple[str, int, int, int, int, int, int] | None = None

        # Interactive live session state (shared single PHLib device handle)
        self._live_lock = threading.Lock()
        self._live_running: bool = False
        self._live_stop_event = threading.Event()
        self._live_thread: threading.Thread | None = None
        self._live_settings: LivePicoHarpSettings = LivePicoHarpSettings()
        self._live_correlator: StreamingCrossCorrelator = StreamingCrossCorrelator()
        self._live_hist_counts: np.ndarray = np.zeros(PH_HISTCHAN, dtype=np.float64)
        self._live_hist_res_ps: float = 64.0
        self._live_ch0_rate_hz: int = 0
        self._live_ch1_rate_hz: int = 0
        self._live_elapsed_s: float = 0.0
        self._live_start_wall: float = 0.0
        self._live_last_sim_wall: float = 0.0
        self._live_fifo_full: bool = False
        self._live_overflow: bool = False
        self._live_warnings: list[str] = []

        self._enforce_sync_divider_value()

    @property
    def acquisition_mode(self) -> str:
        return self._acquisition_mode

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def sync_divider(self) -> int:
        return self._sync_divider

    @property
    def resolution_ps(self) -> int:
        return self._resolution_ps

    @property
    def ch1_offset_ps(self) -> int:
        return self._ch1_offset_ps

    def __enter__(self) -> PicoHarp300Driver:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.disconnect()

    def _enforce_sync_divider_value(self) -> None:
        if int(getattr(self.config, "sync_divider", PH_REQUIRED_SYNC_DIVIDER)) != PH_REQUIRED_SYNC_DIVIDER:
            logger.warning(
                "PicoHarp 300 sync_divider=%s is invalid for photon correlation; forcing sync_divider=1 (None).",
                self.config.sync_divider,
            )
            try:
                self.config.sync_divider = PH_REQUIRED_SYNC_DIVIDER
            except Exception:
                pass
        self._sync_divider = PH_REQUIRED_SYNC_DIVIDER

    def _load_phlib(self) -> Any:
        if not hasattr(ctypes, "WinDLL"):
            raise HardwareError("phlib64.dll requires Windows (ctypes.WinDLL is unavailable).")

        search_candidates: list[str] = ["phlib64.dll"]
        for dll_path in PICOHARP_DLL_CANDIDATES:
            if dll_path.is_file():
                s = str(dll_path)
                if s not in search_candidates:
                    search_candidates.append(s)

        last_exc: Exception | None = None
        for candidate in search_candidates:
            try:
                cand_path = Path(candidate)
                if cand_path.is_absolute() and cand_path.parent.is_dir() and hasattr(os, "add_dll_directory"):
                    d_str = str(cand_path.parent)
                    if d_str not in self._registered_dll_dirs:
                        try:
                            self._dll_dir_handles.append(os.add_dll_directory(d_str))
                            self._registered_dll_dirs.add(d_str)
                        except OSError:
                            pass
                dll = ctypes.WinDLL(candidate)
                self._bind_phlib_prototypes(dll)
                self._dll_path = candidate
                return dll
            except OSError as exc:
                last_exc = exc

        raise HardwareError(
            f"PicoHarp 300 DLL ('phlib64.dll') が見つかりません。"
            f"PicoQuant 公式の PicoHarp 300 Driver / PHLib (64-bit) をインストールしてください: {last_exc}"
        ) from last_exc

    @staticmethod
    def _bind_phlib_prototypes(dll: Any) -> None:
        """Bind explicit ctypes signatures for phlib64.dll per PicoQuant PHLib v3.0 API."""
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_uint32_p = ctypes.POINTER(ctypes.c_uint32)
        c_double_p = ctypes.POINTER(ctypes.c_double)
        specs: dict[str, tuple[list[Any], Any]] = {
            "PH_GetLibraryVersion": ([ctypes.c_char_p], ctypes.c_int),
            "PH_OpenDevice": ([ctypes.c_int, ctypes.c_char_p], ctypes.c_int),
            "PH_CloseDevice": ([ctypes.c_int], ctypes.c_int),
            "PH_Initialize": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_GetHardwareInfo": ([ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p], ctypes.c_int),
            "PH_Calibrate": ([ctypes.c_int], ctypes.c_int),
            "PH_SetSyncDiv": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_SetInputCFD": ([ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_SetSyncOffset": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_SetBinning": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_SetOffset": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_SetStopOverflow": ([ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_GetResolution": ([ctypes.c_int, c_double_p], ctypes.c_int),
            "PH_ClearHistMem": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_StartMeas": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_StopMeas": ([ctypes.c_int], ctypes.c_int),
            "PH_CTCStatus": ([ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_GetHistogram": ([ctypes.c_int, c_uint32_p, ctypes.c_int], ctypes.c_int),
            "PH_GetCountRate": ([ctypes.c_int, ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_GetFlags": ([ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_GetElapsedMeasTime": ([ctypes.c_int, c_double_p], ctypes.c_int),
            "PH_ReadFiFo": ([ctypes.c_int, c_uint32_p, ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_GetErrorString": ([ctypes.c_char_p, ctypes.c_int], ctypes.c_int),
            "PH_GetWarnings": ([ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_GetWarningsText": ([ctypes.c_int, ctypes.c_char_p, ctypes.c_int], ctypes.c_int),
        }
        for name, (argtypes, restype) in specs.items():
            fn = getattr(dll, name, None)
            if fn is not None and hasattr(fn, "argtypes"):
                fn.argtypes = argtypes
                fn.restype = restype

    def _check_ph_ret(self, ret: int, func_name: str) -> None:
        if ret < 0:
            err_detail = ""
            if self._dll is not None and hasattr(self._dll, "PH_GetErrorString"):
                try:
                    buf = ctypes.create_string_buffer(64)
                    self._dll.PH_GetErrorString(buf, ctypes.c_int(ret))
                    err_detail = f" ({buf.value.decode('ascii', errors='replace')})"
                except Exception:
                    err_detail = ""
            raise HardwareError(f"{func_name} failed with error code {ret}{err_detail}")

    def _require_connected(self) -> None:
        if not self._connected:
            raise HardwareError("PicoHarp 300 is not connected. Call connect() first.")

    def connect(self) -> None:
        with self._lock:
            if self._connected:
                return

            self._enforce_sync_divider_value()
            self._acquisition_mode = _normalize_acquisition_mode(getattr(self.config, "acquisition_mode", "t2"))

            if self.config.simulation:
                self._connected = True
                self.configure()
                return

            self._dll = self._load_phlib()
            hw_mode = PH_MODE_T2 if self._acquisition_mode == "t2" else PH_MODE_HIST
            devidx = ctypes.c_int(int(self.config.device_index))
            serial_buf = ctypes.create_string_buffer(16)
            opened = False

            try:
                self._check_ph_ret(self._dll.PH_OpenDevice(devidx, serial_buf), "PH_OpenDevice")
                opened = True
                self._hw_serial = serial_buf.value.decode("latin1", errors="replace").strip()
                if hasattr(self._dll, "PH_GetLibraryVersion"):
                    try:
                        vbuf = ctypes.create_string_buffer(16)
                        if self._dll.PH_GetLibraryVersion(vbuf) >= 0:
                            self._lib_version = vbuf.value.decode("latin1", errors="replace").strip()
                    except Exception:
                        pass
                self._check_ph_ret(self._dll.PH_Initialize(devidx, ctypes.c_int(hw_mode)), "PH_Initialize")
                if hasattr(self._dll, "PH_GetHardwareInfo"):
                    try:
                        mbuf = ctypes.create_string_buffer(32)
                        pbuf = ctypes.create_string_buffer(16)
                        hbuf = ctypes.create_string_buffer(16)
                        if self._dll.PH_GetHardwareInfo(devidx, mbuf, pbuf, hbuf) >= 0:
                            self._hw_model = mbuf.value.decode("latin1", errors="replace").strip()
                    except Exception:
                        pass
                if hasattr(self._dll, "PH_Calibrate"):
                    self._check_ph_ret(self._dll.PH_Calibrate(devidx), "PH_Calibrate")
                self._connected = True
                self._applied_cfg = None
                self.configure()
            except Exception:
                self._connected = False
                self._applied_cfg = None
                if opened:
                    try:
                        if self._dll is not None:
                            self._dll.PH_CloseDevice(devidx)
                    except Exception:
                        pass
                raise

    def disconnect(self) -> None:
        self.stop_live_session()
        with self._lock:
            if not self._connected:
                return
            try:
                if not self.config.simulation and self._dll is not None:
                    devidx = ctypes.c_int(int(self.config.device_index))
                    self._dll.PH_CloseDevice(devidx)
            finally:
                self._connected = False
                self._applied_cfg = None

    def get_device_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "connected": self._connected,
                "simulation": bool(self.config.simulation),
                "device_index": int(self.config.device_index),
                "model": "PicoHarp 300 (Sim)" if self.config.simulation else (self._hw_model or "PicoHarp 300"),
                "serial": "SIM-PH300" if self.config.simulation else self._hw_serial,
                "lib_version": "SIM 3.0" if self.config.simulation else self._lib_version,
                "dll_path": "(シミュレーション)" if self.config.simulation else self._dll_path,
                "live_running": self.is_live_running,
            }

    @property
    def is_live_running(self) -> bool:
        with self._live_lock:
            return bool(self._live_running)

    def clear_live_session(self) -> None:
        with self._live_lock:
            self._live_correlator.reset()
            self._live_hist_counts = np.zeros(PH_HISTCHAN, dtype=np.float64)
            self._live_elapsed_s = 0.0
            self._live_fifo_full = False
            self._live_overflow = False
            self._live_warnings = []
        with self._lock:
            if (
                self._connected
                and not self.config.simulation
                and self._dll is not None
                and not self.is_live_running
                and self._live_settings.live_mode != "g2_t2"
            ):
                try:
                    self._dll.PH_ClearHistMem(ctypes.c_int(int(self.config.device_index)), ctypes.c_int(0))
                except Exception:
                    pass

    def stop_live_session(self) -> None:
        self._live_stop_event.set()
        th = self._live_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.5)
        self._live_thread = None

        was_running = False
        with self._live_lock:
            was_running = self._live_running
            self._live_running = False

        if was_running and self._connected and not self.config.simulation and self._dll is not None:
            with self._lock:
                try:
                    self._dll.PH_StopMeas(ctypes.c_int(int(self.config.device_index)))
                except Exception:
                    pass

    def apply_live_settings(self, settings: LivePicoHarpSettings) -> None:
        cfg = settings.clamped()
        with self._live_lock:
            prev = self._live_settings
            rebuild = (
                cfg.live_mode != prev.live_mode
                or cfg.corr_window_ns != prev.corr_window_ns
                or cfg.corr_bin_ps != prev.corr_bin_ps
            )
            self._live_settings = cfg
            if rebuild:
                self._live_correlator = StreamingCrossCorrelator(
                    window_ns=cfg.corr_window_ns,
                    bin_width_ps=cfg.corr_bin_ps,
                    tick_res_ps=float(PH_BASE_RESOLUTION_PS),
                )
            self._live_hist_res_ps = float(PH_BASE_RESOLUTION_PS * (2 ** cfg.binning))

        with self._lock:
            if not self._connected or self.config.simulation or self._dll is None:
                return
            if self.is_live_running:
                return
            self._apply_live_hw_params(cfg)

    def _apply_live_hw_params(self, cfg: LivePicoHarpSettings) -> None:
        """Apply hardware parameters for an interactive PicoQuant session (must hold self._lock)."""
        devidx = ctypes.c_int(int(self.config.device_index))
        want_mode = "t2" if cfg.live_mode == "g2_t2" else "histogram"
        if want_mode != self._acquisition_mode:
            hw_mode = PH_MODE_T2 if want_mode == "t2" else PH_MODE_HIST
            self._check_ph_ret(self._dll.PH_Initialize(devidx, ctypes.c_int(hw_mode)), "PH_Initialize")
            if hasattr(self._dll, "PH_Calibrate"):
                self._check_ph_ret(self._dll.PH_Calibrate(devidx), "PH_Calibrate")
            self._acquisition_mode = want_mode

        sdiv = 1 if cfg.live_mode != "lifetime" else cfg.sync_divider
        self._check_ph_ret(self._dll.PH_SetSyncDiv(devidx, ctypes.c_int(sdiv)), "PH_SetSyncDiv")
        self._check_ph_ret(
            self._dll.PH_SetInputCFD(devidx, ctypes.c_int(0), ctypes.c_int(cfg.cfd0_level_mv), ctypes.c_int(cfg.cfd0_zero_mv)),
            "PH_SetInputCFD(0)",
        )
        self._check_ph_ret(
            self._dll.PH_SetInputCFD(devidx, ctypes.c_int(1), ctypes.c_int(cfg.cfd1_level_mv), ctypes.c_int(cfg.cfd1_zero_mv)),
            "PH_SetInputCFD(1)",
        )
        if hasattr(self._dll, "PH_SetSyncOffset"):
            self._check_ph_ret(
                self._dll.PH_SetSyncOffset(devidx, ctypes.c_int(cfg.sync_offset_ps)),
                "PH_SetSyncOffset",
            )
        if want_mode == "histogram":
            self._check_ph_ret(self._dll.PH_SetBinning(devidx, ctypes.c_int(cfg.binning)), "PH_SetBinning")
            self._check_ph_ret(self._dll.PH_SetOffset(devidx, ctypes.c_int(cfg.hist_offset_ns)), "PH_SetOffset")
            if hasattr(self._dll, "PH_SetStopOverflow"):
                self._check_ph_ret(
                    self._dll.PH_SetStopOverflow(
                        devidx,
                        ctypes.c_int(1 if cfg.stop_on_overflow else 0),
                        ctypes.c_int(cfg.stop_at_counts),
                    ),
                    "PH_SetStopOverflow",
                )
            res_ps = float(PH_BASE_RESOLUTION_PS * (2 ** cfg.binning))
            if hasattr(self._dll, "PH_GetResolution"):
                res_d = ctypes.c_double(0.0)
                if self._dll.PH_GetResolution(devidx, ctypes.byref(res_d)) >= 0 and res_d.value > 0:
                    res_ps = float(res_d.value)
            with self._live_lock:
                self._live_hist_res_ps = res_ps
        else:
            with self._live_lock:
                self._live_hist_res_ps = float(PH_BASE_RESOLUTION_PS)

        # Invalidate workflow configure cache so next workflow run restores sync_divider=1 & workflow params
        self._applied_cfg = None

    def start_live_session(self, settings: LivePicoHarpSettings) -> None:
        """Start an interactive live measurement (g2_t2, g2_hist, or lifetime) on the shared device handle."""
        self.stop_live_session()
        cfg = settings.clamped()
        with self._live_lock:
            self._live_settings = cfg
            self._live_correlator = StreamingCrossCorrelator(
                window_ns=cfg.corr_window_ns,
                bin_width_ps=cfg.corr_bin_ps,
                tick_res_ps=float(PH_BASE_RESOLUTION_PS),
            )
            self._live_hist_counts = np.zeros(PH_HISTCHAN, dtype=np.float64)
            self._live_hist_res_ps = float(PH_BASE_RESOLUTION_PS * (2 ** cfg.binning))
            self._live_elapsed_s = 0.0
            self._live_fifo_full = False
            self._live_overflow = False
            self._live_warnings = []
            now = time.monotonic()
            self._live_start_wall = now
            self._live_last_sim_wall = now

        with self._lock:
            self._require_connected()
            if self.config.simulation:
                with self._live_lock:
                    self._live_running = True
                return

            self._apply_live_hw_params(cfg)
            devidx = ctypes.c_int(int(self.config.device_index))
            if cfg.live_mode == "g2_t2":
                self._live_stop_event.clear()
                self._check_ph_ret(self._dll.PH_StartMeas(devidx, ctypes.c_int(cfg.acq_time_ms)), "PH_StartMeas")
                with self._live_lock:
                    self._live_running = True
                self._live_thread = threading.Thread(target=self._live_t2_loop, name="PH300LiveT2", daemon=True)
                self._live_thread.start()
            else:
                self._check_ph_ret(self._dll.PH_ClearHistMem(devidx, ctypes.c_int(0)), "PH_ClearHistMem")
                self._check_ph_ret(self._dll.PH_StartMeas(devidx, ctypes.c_int(cfg.acq_time_ms)), "PH_StartMeas")
                with self._live_lock:
                    self._live_running = True

    def _live_t2_loop(self) -> None:
        devidx = ctypes.c_int(int(self.config.device_index))
        buf = np.empty(PH_TTREADMAX, dtype=np.uint32)
        buf_ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        nactual = ctypes.c_int(0)
        flags = ctypes.c_int(0)
        ctc = ctypes.c_int(0)
        r0 = ctypes.c_int(0)
        r1 = ctypes.c_int(0)
        elapsed_ms = ctypes.c_double(0.0)
        last_status_t = 0.0
        try:
            while not self._live_stop_event.is_set():
                with self._lock:
                    if not self._connected or self._dll is None:
                        break
                    ret = self._dll.PH_ReadFiFo(devidx, buf_ptr, ctypes.c_int(PH_TTREADMAX), ctypes.byref(nactual))
                if ret < 0:
                    with self._live_lock:
                        self._live_warnings = [f"PH_ReadFiFo エラー: [{ret}]"]
                    break
                n = int(nactual.value)
                if n > 0:
                    chunk = buf[:n].copy()
                    with self._live_lock:
                        self._live_correlator.feed_raw_t2(chunk)

                now = time.monotonic()
                if (now - last_status_t) >= 0.08 or n == 0:
                    last_status_t = now
                    with self._lock:
                        if not self._connected or self._dll is None:
                            break
                        if hasattr(self._dll, "PH_GetFlags"):
                            self._dll.PH_GetFlags(devidx, ctypes.byref(flags))
                        self._dll.PH_CTCStatus(devidx, ctypes.byref(ctc))
                        self._dll.PH_GetCountRate(devidx, ctypes.c_int(0), ctypes.byref(r0))
                        self._dll.PH_GetCountRate(devidx, ctypes.c_int(1), ctypes.byref(r1))
                        if hasattr(self._dll, "PH_GetElapsedMeasTime"):
                            self._dll.PH_GetElapsedMeasTime(devidx, ctypes.byref(elapsed_ms))
                            el_s = max(0.0, float(elapsed_ms.value) / 1000.0)
                        else:
                            el_s = max(0.0, now - self._live_start_wall)

                    fifo_full = bool(flags.value & PH_FLAG_FIFOFULL)
                    with self._live_lock:
                        self._live_ch0_rate_hz = int(r0.value)
                        self._live_ch1_rate_hz = int(r1.value)
                        self._live_elapsed_s = el_s
                        if fifo_full:
                            self._live_fifo_full = True
                            self._live_warnings = ["FIFO オーバーフロー検出: 計数率が高すぎる可能性があります"]
                    if fifo_full or (ctc.value != 0 and n == 0):
                        break
                if n == 0:
                    time.sleep(0.005)
        finally:
            with self._lock:
                if self._connected and self._dll is not None:
                    try:
                        self._dll.PH_StopMeas(devidx)
                    except Exception:
                        pass
            with self._live_lock:
                self._live_running = False

    def _step_live_simulation(self, cfg: LivePicoHarpSettings, use_baseline: bool) -> LivePicoHarpSnapshot:
        now = time.monotonic()
        target_s = cfg.acq_time_ms / 1000.0
        total_cps, g2_zero, lifetime_ns = self._sample_world()
        if total_cps < 1000.0:
            total_cps = 60_000.0

        with self._live_lock:
            running = self._live_running
            dt = max(0.0, now - self._live_last_sim_wall) if running else 0.0
            self._live_last_sim_wall = now
            if running:
                rem = max(0.0, target_s - self._live_elapsed_s)
                step_s = min(dt, rem)
                self._live_elapsed_s += step_s
                if self._live_elapsed_s >= target_s - 1e-6:
                    self._live_running = False
                    running = False
            else:
                step_s = 0.0

            if cfg.live_mode == "lifetime":
                r0 = 4_000_000  # 4 MHz pulsed sync
                r1 = int(max(1000.0, min(r0 * 0.04, total_cps)))
                self._live_ch0_rate_hz = r0
                self._live_ch1_rate_hz = r1
                res_ps = float(PH_BASE_RESOLUTION_PS * (2 ** cfg.binning))
                self._live_hist_res_ps = res_ps
                t_ns = cfg.hist_offset_ns + np.arange(PH_HISTCHAN, dtype=np.float64) * (res_ps / 1000.0)
                if step_s > 0.0:
                    # Simulate IRF peak at t_peak=12 ns + single-exponential fluorescence decay
                    t_peak = cfg.hist_offset_ns + 12.0
                    active = (t_ns >= t_peak - 3.0) & (t_ns <= t_peak + max(40.0, lifetime_ns * 12.0))
                    t_act = t_ns[active]
                    sigma = 0.08  # 80 ps IRF
                    irf = np.exp(-0.5 * ((t_act - t_peak) / sigma) ** 2)
                    decay = np.where(t_act >= t_peak, np.exp(-(t_act - t_peak) / max(0.2, lifetime_ns)), 0.0)
                    shape = 0.15 * irf + decay
                    shape_sum = float(np.sum(shape))
                    if shape_sum > 0:
                        photons = max(10.0, r1 * step_s)
                        lam = photons * (shape / shape_sum) + 0.05 * step_s
                        self._live_hist_counts[active] += self._rng.poisson(lam)
                counts = self._live_hist_counts.copy()
                return LivePicoHarpSnapshot(
                    running=running,
                    live_mode="lifetime",
                    elapsed_s=self._live_elapsed_s,
                    target_s=target_s,
                    ch0_rate_hz=r0,
                    ch1_rate_hz=r1,
                    x_ns=t_ns,
                    counts=counts,
                    g2=np.empty(0, dtype=np.float64),
                    bin_width_ps=res_ps,
                    total_counts=int(np.sum(counts)),
                )

            r0 = int(max(500.0, 0.5 * total_cps))
            r1 = int(max(500.0, 0.5 * total_cps))
            self._live_ch0_rate_hz = r0
            self._live_ch1_rate_hz = r1

            if cfg.live_mode == "g2_t2":
                corr = self._live_correlator
                if step_s > 0.0:
                    tau = corr.tau_ns
                    dt_s = corr.bin_width_ps * 1e-12
                    base = max(0.5, float(r0) * float(r1) * dt_s * step_s * _SIM_CW_COINCIDENCE_SCALE)
                    g2_true = 1.0 - (1.0 - g2_zero) * np.exp(-np.abs(tau) / max(0.5, lifetime_ns))
                    inc = self._rng.poisson(np.maximum(base * g2_true, 0.0)).astype(np.uint64)
                    corr.hist += inc
                    corr.total_pairs += int(np.sum(inc))
                    corr.n_ch0 += int(round(r0 * step_s))
                    corr.n_ch1 += int(round(r1 * step_s))
                counts = corr.hist.astype(np.float64)
                tau_ns = corr.tau_ns.copy()
                g2 = normalize_histogram_g2(
                    counts,
                    resolution_ps=corr.bin_width_ps,
                    elapsed_s=max(self._live_elapsed_s, 1e-6),
                    r0_hz=float(r0),
                    r1_hz=float(r1),
                    use_baseline=True if not use_baseline else True,
                )
                return LivePicoHarpSnapshot(
                    running=running,
                    live_mode="g2_t2",
                    elapsed_s=self._live_elapsed_s,
                    target_s=target_s,
                    ch0_rate_hz=r0,
                    ch1_rate_hz=r1,
                    x_ns=tau_ns,
                    counts=counts,
                    g2=g2,
                    bin_width_ps=corr.bin_width_ps,
                    total_counts=int(corr.total_pairs),
                )

            # g2_hist simulated
            res_ps = float(PH_BASE_RESOLUTION_PS * (2 ** cfg.binning))
            self._live_hist_res_ps = res_ps
            raw_t_ns = cfg.hist_offset_ns + np.arange(PH_HISTCHAN, dtype=np.float64) * (res_ps / 1000.0)
            tau_ns = raw_t_ns - cfg.hist_tau0_ns
            if step_s > 0.0:
                active = np.abs(tau_ns) <= max(200.0, cfg.hist_tau0_ns * 2.0)
                dt_s = res_ps * 1e-12
                base = max(0.2, float(r0) * float(r1) * dt_s * step_s * _SIM_CW_COINCIDENCE_SCALE)
                g2_true = 1.0 - (1.0 - g2_zero) * np.exp(-np.abs(tau_ns[active]) / max(0.5, lifetime_ns))
                self._live_hist_counts[active] += self._rng.poisson(np.maximum(base * g2_true, 0.0))
            counts = self._live_hist_counts.copy()
            g2 = normalize_histogram_g2(
                counts,
                resolution_ps=res_ps,
                elapsed_s=max(self._live_elapsed_s, 1e-6),
                r0_hz=float(r0),
                r1_hz=float(r1),
                use_baseline=True,
            )
            return LivePicoHarpSnapshot(
                running=running,
                live_mode="g2_hist",
                elapsed_s=self._live_elapsed_s,
                target_s=target_s,
                ch0_rate_hz=r0,
                ch1_rate_hz=r1,
                x_ns=tau_ns,
                counts=counts,
                g2=g2,
                bin_width_ps=res_ps,
                total_counts=int(np.sum(counts)),
            )

    def poll_live_session(self, use_baseline: bool = False) -> LivePicoHarpSnapshot:
        """Poll latest live telemetry and histogram/correlation data safely from GUI timer."""
        with self._live_lock:
            cfg = self._live_settings
            running = self._live_running

        if not self._connected:
            return LivePicoHarpSnapshot(
                running=False,
                live_mode=cfg.live_mode,
                elapsed_s=0.0,
                target_s=cfg.acq_time_ms / 1000.0,
                ch0_rate_hz=0,
                ch1_rate_hz=0,
                x_ns=np.empty(0, dtype=np.float64),
                counts=np.empty(0, dtype=np.float64),
                g2=np.empty(0, dtype=np.float64),
                bin_width_ps=cfg.corr_bin_ps if cfg.live_mode == "g2_t2" else float(PH_BASE_RESOLUTION_PS * (2 ** cfg.binning)),
                total_counts=0,
                warnings=["未接続"],
            )

        if self.config.simulation:
            return self._step_live_simulation(cfg, use_baseline=use_baseline)

        if cfg.live_mode == "g2_t2":
            if not running:
                try:
                    r0_f, r1_f = self.get_count_rates()
                    with self._live_lock:
                        self._live_ch0_rate_hz = int(round(r0_f))
                        self._live_ch1_rate_hz = int(round(r1_f))
                except Exception:
                    pass
            with self._live_lock:
                tau_ns, counts, g2 = self._live_correlator.get_g2(
                    override_duration_s=self._live_elapsed_s if self._live_correlator.duration_s <= 0 else None,
                    use_baseline=use_baseline,
                )
                return LivePicoHarpSnapshot(
                    running=self._live_running,
                    live_mode="g2_t2",
                    elapsed_s=self._live_elapsed_s,
                    target_s=cfg.acq_time_ms / 1000.0,
                    ch0_rate_hz=self._live_ch0_rate_hz,
                    ch1_rate_hz=self._live_ch1_rate_hz,
                    x_ns=tau_ns,
                    counts=counts,
                    g2=g2,
                    bin_width_ps=self._live_correlator.bin_width_ps,
                    total_counts=int(self._live_correlator.total_pairs),
                    fifo_full=self._live_fifo_full,
                    overflow=False,
                    warnings=list(self._live_warnings),
                )

        # Hardware histogram / lifetime mode
        with self._lock:
            if not self._connected or self._dll is None:
                return LivePicoHarpSnapshot(
                    running=False, live_mode=cfg.live_mode, elapsed_s=0.0,
                    target_s=cfg.acq_time_ms / 1000.0, ch0_rate_hz=0, ch1_rate_hz=0,
                    x_ns=np.empty(0, dtype=np.float64), counts=np.empty(0, dtype=np.float64),
                    g2=np.empty(0, dtype=np.float64), bin_width_ps=self._live_hist_res_ps,
                    total_counts=0, warnings=["未接続"],
                )
            devidx = ctypes.c_int(int(self.config.device_index))
            r0, r1, flags, ctc = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
            elapsed_ms = ctypes.c_double(0.0)
            self._dll.PH_GetCountRate(devidx, ctypes.c_int(0), ctypes.byref(r0))
            self._dll.PH_GetCountRate(devidx, ctypes.c_int(1), ctypes.byref(r1))
            if hasattr(self._dll, "PH_GetFlags"):
                self._dll.PH_GetFlags(devidx, ctypes.byref(flags))
            if hasattr(self._dll, "PH_GetElapsedMeasTime"):
                self._dll.PH_GetElapsedMeasTime(devidx, ctypes.byref(elapsed_ms))
                elapsed_s = max(0.0, float(elapsed_ms.value) / 1000.0)
            else:
                elapsed_s = max(0.0, time.monotonic() - self._live_start_wall) if running else self._live_elapsed_s
            if running:
                self._dll.PH_CTCStatus(devidx, ctypes.byref(ctc))
            buf = (ctypes.c_uint32 * PH_HISTCHAN)()
            if self._dll.PH_GetHistogram(devidx, buf, ctypes.c_int(0)) >= 0:
                hist_arr = np.ctypeslib.as_array(buf).astype(np.float64, copy=True)
            else:
                hist_arr = self._live_hist_counts.copy()
            if running and ctc.value != 0:
                self._dll.PH_StopMeas(devidx)
                running = False

        with self._live_lock:
            self._live_hist_counts = hist_arr
            self._live_ch0_rate_hz = int(r0.value)
            self._live_ch1_rate_hz = int(r1.value)
            self._live_elapsed_s = elapsed_s
            self._live_running = running
            self._live_overflow = bool(flags.value & PH_FLAG_OVERFLOW)
            res_ps = self._live_hist_res_ps

        raw_t_ns = cfg.hist_offset_ns + np.arange(PH_HISTCHAN, dtype=np.float64) * (res_ps / 1000.0)
        if cfg.live_mode == "lifetime":
            return LivePicoHarpSnapshot(
                running=running,
                live_mode="lifetime",
                elapsed_s=elapsed_s,
                target_s=cfg.acq_time_ms / 1000.0,
                ch0_rate_hz=int(r0.value),
                ch1_rate_hz=int(r1.value),
                x_ns=raw_t_ns,
                counts=hist_arr,
                g2=np.empty(0, dtype=np.float64),
                bin_width_ps=res_ps,
                total_counts=int(np.sum(hist_arr)),
                overflow=bool(flags.value & PH_FLAG_OVERFLOW),
            )

        tau_ns = raw_t_ns - cfg.hist_tau0_ns
        g2 = normalize_histogram_g2(
            hist_arr,
            resolution_ps=res_ps,
            elapsed_s=elapsed_s,
            r0_hz=float(r0.value),
            r1_hz=float(r1.value),
            use_baseline=use_baseline,
        )
        return LivePicoHarpSnapshot(
            running=running,
            live_mode="g2_hist",
            elapsed_s=elapsed_s,
            target_s=cfg.acq_time_ms / 1000.0,
            ch0_rate_hz=int(r0.value),
            ch1_rate_hz=int(r1.value),
            x_ns=tau_ns,
            counts=hist_arr,
            g2=g2,
            bin_width_ps=res_ps,
            total_counts=int(np.sum(hist_arr)),
            overflow=bool(flags.value & PH_FLAG_OVERFLOW),
        )

    def configure(
        self,
        resolution_ps: int | None = None,
        ch1_offset_ps: int | None = None,
        acquisition_mode: str | None = None,
    ) -> None:
        with self._lock:
            self._require_connected()
            self._enforce_sync_divider_value()

            desired_mode = _normalize_acquisition_mode(
                acquisition_mode if acquisition_mode is not None else getattr(self.config, "acquisition_mode", self._acquisition_mode)
            )
            mode_changed = desired_mode != self._acquisition_mode

            if resolution_ps is None:
                raw_res_ps = int(self.config.resolution_ps)
            else:
                if resolution_ps <= 0:
                    raise ValueError("resolution_ps must be positive.")
                raw_res_ps = int(resolution_ps)

            new_offset_ps = int(self.config.ch1_offset_ps) if ch1_offset_ps is None else int(ch1_offset_ps)

            binning = int(
                round(math.log2(max(PH_BASE_RESOLUTION_PS, raw_res_ps) / PH_BASE_RESOLUTION_PS))
            )
            binning = max(0, min(PH_MAX_BINNING, binning))
            new_res_ps = PH_BASE_RESOLUTION_PS * (2**binning)

            ch0_lvl = int(self.config.ch0_cfd_level_mv)
            ch0_zero = int(self.config.ch0_cfd_zero_mv)
            ch1_lvl = int(self.config.ch1_cfd_level_mv)
            ch1_zero = int(self.config.ch1_cfd_zero_mv)
            cfg_key = (desired_mode, binning, new_offset_ps, ch0_lvl, ch0_zero, ch1_lvl, ch1_zero)

            if not self.config.simulation and (mode_changed or self._applied_cfg != cfg_key):
                devidx = ctypes.c_int(int(self.config.device_index))
                if mode_changed:
                    hw_mode = PH_MODE_T2 if desired_mode == "t2" else PH_MODE_HIST
                    self._check_ph_ret(self._dll.PH_Initialize(devidx, ctypes.c_int(hw_mode)), "PH_Initialize")
                    if hasattr(self._dll, "PH_Calibrate"):
                        self._check_ph_ret(self._dll.PH_Calibrate(devidx), "PH_Calibrate")
                self._check_ph_ret(self._dll.PH_SetSyncDiv(devidx, ctypes.c_int(PH_REQUIRED_SYNC_DIVIDER)), "PH_SetSyncDiv")
                self._check_ph_ret(
                    self._dll.PH_SetInputCFD(devidx, ctypes.c_int(0), ctypes.c_int(ch0_lvl), ctypes.c_int(ch0_zero)),
                    "PH_SetInputCFD(ch0)",
                )
                self._check_ph_ret(
                    self._dll.PH_SetInputCFD(devidx, ctypes.c_int(1), ctypes.c_int(ch1_lvl), ctypes.c_int(ch1_zero)),
                    "PH_SetInputCFD(ch1)",
                )
                if desired_mode == "histogram":
                    self._check_ph_ret(self._dll.PH_SetBinning(devidx, ctypes.c_int(binning)), "PH_SetBinning")
                    # Keep hardware offset at 0 so physical cable delay (ch1_offset_ps) stays inside the window
                    self._check_ph_ret(self._dll.PH_SetOffset(devidx, ctypes.c_int(0)), "PH_SetOffset")

            # Commit state only after hardware calls succeed
            self._acquisition_mode = desired_mode
            self._resolution_ps = new_res_ps
            self._ch1_offset_ps = new_offset_ps
            self._applied_cfg = cfg_key
            try:
                self.config.acquisition_mode = desired_mode
                if resolution_ps is not None:
                    self.config.resolution_ps = raw_res_ps
                if ch1_offset_ps is not None:
                    self.config.ch1_offset_ps = new_offset_ps
            except Exception:
                pass

    def _sample_world(self) -> tuple[float, float, float]:
        if self._sim_world is None:
            return (50000.0, 0.08, 1.5)
        stage_pos = self._sim_world.get_stage_position()
        total_cps, g2_zero, lifetime_ns = self._sim_world.sample_pl_at(*stage_pos)
        return (max(0.0, float(total_cps)), max(0.0, float(g2_zero)), max(0.05, float(lifetime_ns)))

    def get_count_rates(self) -> tuple[float, float]:
        with self._lock:
            self._require_connected()

            if self.config.simulation:
                total_cps, _, _ = self._sample_world()
                half_rate = 0.5 * total_cps
                gate_s = 0.1
                ch0_cps = float(self._rng.poisson(max(0.0, half_rate * gate_s))) / gate_s
                ch1_cps = float(self._rng.poisson(max(0.0, half_rate * gate_s))) / gate_s
                return (ch0_cps, ch1_cps)

            devidx = ctypes.c_int(int(self.config.device_index))
            rate0 = ctypes.c_int(0)
            rate1 = ctypes.c_int(0)
            self._check_ph_ret(self._dll.PH_GetCountRate(devidx, ctypes.c_int(0), ctypes.byref(rate0)), "PH_GetCountRate(ch0)")
            self._check_ph_ret(self._dll.PH_GetCountRate(devidx, ctypes.c_int(1), ctypes.byref(rate1)), "PH_GetCountRate(ch1)")
            return (float(rate0.value), float(rate1.value))

    def acquire_histogram(
        self,
        duration_s: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        if self.is_live_running:
            self.stop_live_session()
        with self._lock:
            self._require_connected()
            if not self.config.simulation and self._applied_cfg is None:
                self.configure()
            if not math.isfinite(duration_s) or duration_s <= 0:
                raise ValueError("duration_s must be positive and finite.")
            if stop_event is not None and stop_event.is_set():
                raise EmergencyStopError("PicoHarp 300 acquisition aborted by stop_event.")

            if self.config.simulation:
                return self._acquire_simulated(duration_s=duration_s, stop_event=stop_event)

            if self._acquisition_mode == "t2":
                return self._acquire_hardware_t2(duration_s=duration_s, stop_event=stop_event)

            return self._acquire_hardware(duration_s=duration_s, stop_event=stop_event)

    def _acquire_hardware_t2(
        self,
        duration_s: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        devidx = ctypes.c_int(int(self.config.device_index))
        tacq_ms = max(1, int(round(duration_s * 1000.0)))
        fifo_buf = (ctypes.c_uint32 * PH_TTREADMAX)()
        nactual = ctypes.c_int(0)
        ctc_done = ctypes.c_int(0)
        flags = ctypes.c_int(0)

        ch0_chunks: list[np.ndarray] = []
        ch1_chunks: list[np.ndarray] = []
        overflow_acc = 0

        self._check_ph_ret(self._dll.PH_StartMeas(devidx, ctypes.c_int(tacq_ms)), "PH_StartMeas")
        deadline = time.monotonic() + max(float(duration_s) * 3.0 + 30.0, 60.0)
        stopped = False
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    self._dll.PH_StopMeas(devidx)
                    stopped = True
                    raise EmergencyStopError("PicoHarp 300 T2 acquisition aborted by stop_event.")
                if time.monotonic() >= deadline:
                    raise HardwareError(
                        f"PicoHarp 300 T2 acquisition timed out after {duration_s:.1f} s (CTCStatus stayed 0)."
                    )

                if hasattr(self._dll, "PH_GetFlags"):
                    self._check_ph_ret(self._dll.PH_GetFlags(devidx, ctypes.byref(flags)), "PH_GetFlags")
                    if flags.value & PH_FLAG_FIFOFULL:
                        logger.error("PicoHarp 300 T2 FIFO overflow detected; aborting measurement.")
                        raise HardwareError(
                            "PicoHarp 300 T2 FIFO overflow detected. Reduce count rate or shorten acquisition."
                        )

                self._check_ph_ret(
                    self._dll.PH_ReadFiFo(devidx, fifo_buf, ctypes.c_int(PH_TTREADMAX), ctypes.byref(nactual)),
                    "PH_ReadFiFo",
                )
                nactual_val = int(nactual.value)
                if nactual_val > PH_TTREADMAX:
                    raise HardwareError(f"PH_ReadFiFo returned out-of-bounds count: {nactual_val}")
                if nactual_val > 0:
                    raw = np.ctypeslib.as_array(fifo_buf)[:nactual_val]
                    c0, c1, overflow_acc = decode_picoharp_t2_records(
                        raw,
                        base_resolution_ps=PH_BASE_RESOLUTION_PS,
                        initial_overflow=overflow_acc,
                    )
                    if c0.size > 0:
                        ch0_chunks.append(c0)
                    if c1.size > 0:
                        ch1_chunks.append(c1)
                else:
                    self._check_ph_ret(self._dll.PH_CTCStatus(devidx, ctypes.byref(ctc_done)), "PH_CTCStatus")
                    if ctc_done.value != 0:
                        break
                    time.sleep(0.005)

            self._check_ph_ret(self._dll.PH_StopMeas(devidx), "PH_StopMeas")
            stopped = True
        finally:
            if not stopped:
                try:
                    self._dll.PH_StopMeas(devidx)
                except Exception:
                    pass

        ch0_ps = np.concatenate(ch0_chunks) if ch0_chunks else np.empty(0, dtype=np.int64)
        ch1_ps = np.concatenate(ch1_chunks) if ch1_chunks else np.empty(0, dtype=np.int64)

        max_lag_ns = float(getattr(self.config, "t2_window_ns", 600.0))
        bin_ns = float(getattr(self.config, "t2_bin_ns", 1.0))
        offset_ns = float(getattr(self.config, "t2_offset_ps", 0)) / 1000.0
        tau_ns, counts = correlate_t2_timestamps(
            ch0_ps=ch0_ps,
            ch1_ps=ch1_ps,
            max_lag_ns=max_lag_ns,
            bin_ns=bin_ns,
            offset_ns=offset_ns,
        )

        actual_duration_s = float(tacq_ms) / 1000.0
        ch0_cps = float(ch0_ps.size) / actual_duration_s
        ch1_cps = float(ch1_ps.size) / actual_duration_s
        return (tau_ns, counts, ch0_cps, ch1_cps)

    def _acquire_hardware(
        self,
        duration_s: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        devidx = ctypes.c_int(int(self.config.device_index))
        tacq_ms = max(1, int(round(duration_s * 1000.0)))

        self._check_ph_ret(self._dll.PH_ClearHistMem(devidx, ctypes.c_int(0)), "PH_ClearHistMem")
        self._check_ph_ret(self._dll.PH_StartMeas(devidx, ctypes.c_int(tacq_ms)), "PH_StartMeas")

        ch0_samples: list[float] = []
        ch1_samples: list[float] = []
        ctc_done = ctypes.c_int(0)
        flags = ctypes.c_int(0)
        stopped = False
        next_rate_poll = 0.0
        deadline = time.monotonic() + max(float(duration_s) * 3.0 + 30.0, 60.0)

        try:
            while ctc_done.value == 0:
                if stop_event is not None and stop_event.is_set():
                    self._dll.PH_StopMeas(devidx)
                    stopped = True
                    raise EmergencyStopError("PicoHarp 300 acquisition aborted by stop_event.")
                if time.monotonic() >= deadline:
                    raise HardwareError(
                        f"PicoHarp 300 histogram acquisition timed out after {duration_s:.1f} s (CTCStatus stayed 0)."
                    )

                self._check_ph_ret(self._dll.PH_CTCStatus(devidx, ctypes.byref(ctc_done)), "PH_CTCStatus")
                if hasattr(self._dll, "PH_GetFlags"):
                    self._check_ph_ret(self._dll.PH_GetFlags(devidx, ctypes.byref(flags)), "PH_GetFlags")
                    if flags.value & PH_FLAG_OVERFLOW:
                        logger.warning("PicoHarp 300 histogram bucket overflow flag (0x0040) detected.")
                now = time.monotonic()
                if now >= next_rate_poll:
                    r0, r1 = self.get_count_rates()
                    ch0_samples.append(r0)
                    ch1_samples.append(r1)
                    next_rate_poll = now + 0.10
                if ctc_done.value == 0:
                    time.sleep(0.02)

            self._check_ph_ret(self._dll.PH_StopMeas(devidx), "PH_StopMeas")
            stopped = True

            hist_buf = (ctypes.c_uint32 * PH_HISTCHAN)()
            self._check_ph_ret(self._dll.PH_GetHistogram(devidx, hist_buf, ctypes.c_int(0)), "PH_GetHistogram")
        finally:
            if not stopped:
                try:
                    self._dll.PH_StopMeas(devidx)
                except Exception:
                    pass

        full_counts = np.ctypeslib.as_array(hist_buf).astype(np.int64, copy=True)
        dt_ns = self._resolution_ps / 1000.0
        offset_ns = self._ch1_offset_ps / 1000.0
        full_tau_ns = np.arange(PH_HISTCHAN, dtype=np.float64) * dt_ns - offset_ns

        half_window_ns = max(50.0, offset_ns)
        mask = np.abs(full_tau_ns) <= half_window_ns + 0.5 * dt_ns
        if not np.any(mask):
            raise HardwareError(
                f"Histogram window is empty for resolution_ps={self._resolution_ps}, "
                f"ch1_offset_ps={self._ch1_offset_ps} (max span={PH_HISTCHAN * dt_ns:.1f} ns)."
            )
        tau_ns = full_tau_ns[mask]
        counts = full_counts[mask]

        if ch0_samples:
            ch0_cps = float(np.mean(ch0_samples))
            ch1_cps = float(np.mean(ch1_samples))
        else:
            ch0_cps, ch1_cps = self.get_count_rates()

        return (tau_ns, counts, ch0_cps, ch1_cps)

    def _acquire_simulated(
        self,
        duration_s: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        remaining = float(duration_s) * self._sim_time_scale
        chunk_s = 0.01
        while remaining > 0.0:
            if stop_event is not None and stop_event.is_set():
                raise EmergencyStopError("PicoHarp 300 simulated acquisition aborted by stop_event.")
            sleep_dt = min(chunk_s, remaining)
            time.sleep(sleep_dt)
            remaining -= sleep_dt

        if stop_event is not None and stop_event.is_set():
            raise EmergencyStopError("PicoHarp 300 simulated acquisition aborted by stop_event.")

        total_cps, g2_zero, lifetime_ns = self._sample_world()
        half_rate = 0.5 * total_cps
        ch0_cps = float(self._rng.poisson(max(0.0, half_rate * duration_s))) / duration_s
        ch1_cps = float(self._rng.poisson(max(0.0, half_rate * duration_s))) / duration_s

        if self._acquisition_mode == "t2":
            dt_ns = max(0.05, float(getattr(self.config, "t2_bin_ns", 1.0)))
            half_window_ns = max(50.0, float(getattr(self.config, "t2_window_ns", 600.0)))
        else:
            dt_ns = self._resolution_ps / 1000.0
            half_window_ns = max(50.0, self._ch1_offset_ps / 1000.0)
        n_half = max(10, int(round(half_window_ns / dt_ns)))
        tau_ns = np.arange(-n_half, n_half + 1, dtype=np.float64) * dt_ns

        mode = _normalize_excitation_mode(self.config.excitation_mode)
        if mode == ExcitationMode.PULSED:
            expected = self._simulate_pulsed_expected(
                tau_ns=tau_ns, dt_ns=dt_ns, ch0_cps=ch0_cps, ch1_cps=ch1_cps,
                duration_s=duration_s, g2_zero=g2_zero, lifetime_ns=lifetime_ns,
            )
        else:
            expected = self._simulate_cw_expected(
                tau_ns=tau_ns, dt_ns=dt_ns, ch0_cps=ch0_cps, ch1_cps=ch1_cps,
                duration_s=duration_s, g2_zero=g2_zero, lifetime_ns=lifetime_ns,
            )

        counts = self._rng.poisson(np.maximum(expected, 0.0)).astype(np.int64)
        return (tau_ns, counts, ch0_cps, ch1_cps)

    def _simulate_cw_expected(
        self, tau_ns: np.ndarray, dt_ns: float, ch0_cps: float, ch1_cps: float,
        duration_s: float, g2_zero: float, lifetime_ns: float,
    ) -> np.ndarray:
        baseline_per_bin = ch0_cps * ch1_cps * (dt_ns * 1e-9) * duration_s * _SIM_CW_COINCIDENCE_SCALE
        g2_curve = 1.0 - (1.0 - g2_zero) * np.exp(-np.abs(tau_ns) / lifetime_ns)
        return baseline_per_bin * np.maximum(g2_curve, 0.0)

    def _simulate_pulsed_expected(
        self, tau_ns: np.ndarray, dt_ns: float, ch0_cps: float, ch1_cps: float,
        duration_s: float, g2_zero: float, lifetime_ns: float,
    ) -> np.ndarray:
        period_ns = max(1.0, float(self.config.pulse_period_ns))
        side_peak_area = ch0_cps * ch1_cps * (period_ns * 1e-9) * duration_s * _SIM_PULSED_COINCIDENCE_SCALE
        sigma_ns = max(dt_ns * 1.5, min(lifetime_ns * 0.5, period_ns * 0.10))
        norm_factor = dt_ns / (sigma_ns * math.sqrt(2.0 * math.pi))

        max_abs_tau = float(np.max(np.abs(tau_ns)))
        k_max = int(math.floor(max_abs_tau / period_ns)) + 1

        expected = np.zeros_like(tau_ns, dtype=np.float64)
        for k in range(-k_max, k_max + 1):
            amp = side_peak_area * (g2_zero if k == 0 else 1.0)
            if amp <= 0.0:
                continue
            center = k * period_ns
            expected += amp * norm_factor * np.exp(-0.5 * ((tau_ns - center) / sigma_ns) ** 2)
        return expected
