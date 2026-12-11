from __future__ import annotations

import ctypes
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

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
PH_BASE_RESOLUTION_PS = 4
PH_MAX_BINNING = 7
PH_REQUIRED_SYNC_DIVIDER = 1  # "None" in PicoHarp 300 GUI — mandatory for HBT g^(2)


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

        self._connected: bool = False
        self._dll: Any = None
        self._sync_divider: int = PH_REQUIRED_SYNC_DIVIDER
        self._acquisition_mode: str = _normalize_acquisition_mode(getattr(config, "acquisition_mode", "t2"))
        self._resolution_ps: int = int(config.resolution_ps)
        self._ch1_offset_ps: int = int(config.ch1_offset_ps)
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
        for base in (
            Path(r"C:\Program Files\PicoQuant\PicoHarp 300"),
            Path(r"C:\Program Files\PicoQuant\PHLib"),
            Path(r"C:\Program Files\PicoQuant\PicoHarp 300 Software"),
            Path(r"C:\Program Files (x86)\PicoQuant\PicoHarp 300"),
            Path(r"C:\Windows\System32"),
        ):
            dll_path = base / "phlib64.dll"
            if dll_path.is_file():
                search_candidates.append(str(dll_path))

        last_exc: Exception | None = None
        for candidate in search_candidates:
            try:
                dll_dir = Path(candidate).parent
                if dll_dir.is_dir() and hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(str(dll_dir))
                    except OSError:
                        pass
                dll = ctypes.WinDLL(candidate)
                self._bind_phlib_prototypes(dll)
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
        specs: dict[str, tuple[list[Any], Any]] = {
            "PH_OpenDevice": ([ctypes.c_int, ctypes.c_char_p], ctypes.c_int),
            "PH_CloseDevice": ([ctypes.c_int], ctypes.c_int),
            "PH_Initialize": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_Calibrate": ([ctypes.c_int], ctypes.c_int),
            "PH_SetSyncDiv": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_SetInputCFD": ([ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_SetBinning": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_SetOffset": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_ClearHistMem": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_StartMeas": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "PH_StopMeas": ([ctypes.c_int], ctypes.c_int),
            "PH_CTCStatus": ([ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_GetHistogram": ([ctypes.c_int, c_uint32_p, ctypes.c_int], ctypes.c_int),
            "PH_GetCountRate": ([ctypes.c_int, ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_GetFlags": ([ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_ReadFiFo": ([ctypes.c_int, c_uint32_p, ctypes.c_int, c_int_p], ctypes.c_int),
            "PH_GetErrorString": ([ctypes.c_char_p, ctypes.c_int], ctypes.c_int),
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

        try:
            self._check_ph_ret(self._dll.PH_OpenDevice(devidx, serial_buf), "PH_OpenDevice")
            self._check_ph_ret(self._dll.PH_Initialize(devidx, ctypes.c_int(hw_mode)), "PH_Initialize")
            if hasattr(self._dll, "PH_Calibrate"):
                self._check_ph_ret(self._dll.PH_Calibrate(devidx), "PH_Calibrate")
            self._connected = True
            self.configure()
        except Exception:
            self._connected = False
            try:
                if self._dll is not None:
                    self._dll.PH_CloseDevice(devidx)
            except Exception:
                pass
            raise

    def disconnect(self) -> None:
        if not self._connected:
            return
        try:
            if not self.config.simulation and self._dll is not None:
                devidx = ctypes.c_int(int(self.config.device_index))
                self._dll.PH_CloseDevice(devidx)
        finally:
            self._connected = False

    def configure(
        self,
        resolution_ps: int | None = None,
        ch1_offset_ps: int | None = None,
        acquisition_mode: str | None = None,
    ) -> None:
        self._require_connected()
        self._enforce_sync_divider_value()

        desired_mode = _normalize_acquisition_mode(
            acquisition_mode if acquisition_mode is not None else getattr(self.config, "acquisition_mode", self._acquisition_mode)
        )
        mode_changed = desired_mode != self._acquisition_mode
        self._acquisition_mode = desired_mode
        try:
            self.config.acquisition_mode = desired_mode
        except Exception:
            pass

        if resolution_ps is None:
            self._resolution_ps = int(self.config.resolution_ps)
        else:
            if resolution_ps <= 0:
                raise ValueError("resolution_ps must be positive.")
            self._resolution_ps = int(resolution_ps)
            try:
                self.config.resolution_ps = self._resolution_ps
            except Exception:
                pass

        if ch1_offset_ps is None:
            self._ch1_offset_ps = int(self.config.ch1_offset_ps)
        else:
            self._ch1_offset_ps = int(ch1_offset_ps)
            try:
                self.config.ch1_offset_ps = self._ch1_offset_ps
            except Exception:
                pass

        binning = int(
            round(math.log2(max(PH_BASE_RESOLUTION_PS, self._resolution_ps) / PH_BASE_RESOLUTION_PS))
        )
        binning = max(0, min(PH_MAX_BINNING, binning))
        self._resolution_ps = PH_BASE_RESOLUTION_PS * (2**binning)

        if self.config.simulation:
            return

        devidx = ctypes.c_int(int(self.config.device_index))
        if mode_changed:
            hw_mode = PH_MODE_T2 if self._acquisition_mode == "t2" else PH_MODE_HIST
            self._check_ph_ret(self._dll.PH_Initialize(devidx, ctypes.c_int(hw_mode)), "PH_Initialize")
            if hasattr(self._dll, "PH_Calibrate"):
                self._check_ph_ret(self._dll.PH_Calibrate(devidx), "PH_Calibrate")
        self._check_ph_ret(self._dll.PH_SetSyncDiv(devidx, ctypes.c_int(PH_REQUIRED_SYNC_DIVIDER)), "PH_SetSyncDiv")
        self._check_ph_ret(
            self._dll.PH_SetInputCFD(devidx, ctypes.c_int(0), ctypes.c_int(int(self.config.ch0_cfd_level_mv)), ctypes.c_int(int(self.config.ch0_cfd_zero_mv))),
            "PH_SetInputCFD(ch0)",
        )
        self._check_ph_ret(
            self._dll.PH_SetInputCFD(devidx, ctypes.c_int(1), ctypes.c_int(int(self.config.ch1_cfd_level_mv)), ctypes.c_int(int(self.config.ch1_cfd_zero_mv))),
            "PH_SetInputCFD(ch1)",
        )
        if self._acquisition_mode == "histogram":
            self._check_ph_ret(self._dll.PH_SetBinning(devidx, ctypes.c_int(binning)), "PH_SetBinning")
            # Keep hardware offset at 0 so physical cable delay (ch1_offset_ps) stays inside the window
            self._check_ph_ret(self._dll.PH_SetOffset(devidx, ctypes.c_int(0)), "PH_SetOffset")

    def _sample_world(self) -> tuple[float, float, float]:
        if self._sim_world is None:
            return (50000.0, 0.08, 1.5)
        stage_pos = self._sim_world.get_stage_position()
        total_cps, g2_zero, lifetime_ns = self._sim_world.sample_pl_at(*stage_pos)
        return (max(0.0, float(total_cps)), max(0.0, float(g2_zero)), max(0.05, float(lifetime_ns)))

    def get_count_rates(self) -> tuple[float, float]:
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
        self._require_connected()
        if duration_s <= 0:
            raise ValueError("duration_s must be positive.")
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
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    self._dll.PH_StopMeas(devidx)
                    raise EmergencyStopError("PicoHarp 300 T2 acquisition aborted by stop_event.")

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
                if nactual.value > 0:
                    raw = np.ctypeslib.as_array(fifo_buf)[: nactual.value]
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
        except EmergencyStopError:
            raise
        except HardwareError:
            try:
                self._dll.PH_StopMeas(devidx)
            except Exception:
                pass
            raise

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

        ch0_cps = float(ch0_ps.size) / float(duration_s)
        ch1_cps = float(ch1_ps.size) / float(duration_s)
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

        try:
            while ctc_done.value == 0:
                if stop_event is not None and stop_event.is_set():
                    self._dll.PH_StopMeas(devidx)
                    raise EmergencyStopError("PicoHarp 300 acquisition aborted by stop_event.")

                self._check_ph_ret(self._dll.PH_CTCStatus(devidx, ctypes.byref(ctc_done)), "PH_CTCStatus")
                r0, r1 = self.get_count_rates()
                ch0_samples.append(r0)
                ch1_samples.append(r1)
                if ctc_done.value == 0:
                    time.sleep(0.02)

            self._check_ph_ret(self._dll.PH_StopMeas(devidx), "PH_StopMeas")

            hist_buf = (ctypes.c_uint32 * PH_HISTCHAN)()
            self._check_ph_ret(self._dll.PH_GetHistogram(devidx, hist_buf, ctypes.c_int(0)), "PH_GetHistogram")
        except EmergencyStopError:
            raise
        except HardwareError:
            try:
                self._dll.PH_StopMeas(devidx)
            except Exception:
                pass
            raise

        full_counts = np.ctypeslib.as_array(hist_buf).astype(np.int64, copy=True)
        dt_ns = self._resolution_ps / 1000.0
        offset_ns = self._ch1_offset_ps / 1000.0
        full_tau_ns = np.arange(PH_HISTCHAN, dtype=np.float64) * dt_ns - offset_ns

        half_window_ns = max(50.0, offset_ns)
        mask = np.abs(full_tau_ns) <= half_window_ns + 0.5 * dt_ns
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
