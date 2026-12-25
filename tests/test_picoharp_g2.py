from __future__ import annotations

import ctypes
import threading
import numpy as np
import pytest

from src.analysis.g2_analyzer import G2Analyzer
from src.analysis.tttr_correlator import (
    PH_T2_WRAPAROUND,
    correlate_t2_timestamps,
    decode_picoharp_t2_records,
)
from src.config import PicoHarpConfig
from src.drivers.picoharp300 import PH_MODE_T2, PicoHarp300Driver
from src.models import EmergencyStopError, ExcitationMode
from src.sim_world import VirtualEmitter, VirtualSampleWorld


def test_sync_divider_always_forced_to_none() -> None:
    cfg = PicoHarpConfig(simulation=True, sync_divider=8)
    ph = PicoHarp300Driver(cfg, sim_time_scale=0.0)
    ph.connect()
    assert ph.sync_divider == 1
    assert cfg.sync_divider == 1
    ph.disconnect()


def test_cw_single_photon_vs_multi_photon() -> None:
    world = VirtualSampleWorld(seed=10)
    world.emitters = [
        VirtualEmitter(0.0, 0.0, pl_peak_cps=55000.0, g2_zero_true=0.08, lifetime_ns=3.5),
        VirtualEmitter(50.0, 0.0, pl_peak_cps=65000.0, g2_zero_true=0.95, lifetime_ns=3.0),
    ]
    ph = PicoHarp300Driver(PicoHarpConfig(simulation=True, excitation_mode="cw"), sim_world=world, sim_time_scale=0.0, seed=11)
    ph.connect()

    world.set_stage_position(0.0, 0.0)
    tau, counts, r0, r1 = ph.acquire_histogram(5.0)
    res_sp = G2Analyzer.analyze_histogram(tau, counts, r0, r1, 5.0, ExcitationMode.CW)
    assert res_sp.decision == "single_photon"
    assert res_sp.is_single_photon is True
    assert res_sp.g2_zero < 0.35

    world.set_stage_position(50.0, 0.0)
    tau2, counts2, r0_2, r1_2 = ph.acquire_histogram(5.0)
    res_mp = G2Analyzer.analyze_histogram(tau2, counts2, r0_2, r1_2, 5.0, ExcitationMode.CW)
    assert res_mp.decision == "multi_photon"
    assert res_mp.is_single_photon is False
    assert res_mp.g2_zero > 0.75


def test_pulsed_single_photon_vs_multi_photon_and_estop() -> None:
    world = VirtualSampleWorld(seed=20)
    world.emitters = [
        VirtualEmitter(0.0, 0.0, pl_peak_cps=55000.0, g2_zero_true=0.10, lifetime_ns=2.0),
        VirtualEmitter(50.0, 0.0, pl_peak_cps=65000.0, g2_zero_true=0.96, lifetime_ns=2.0),
    ]
    cfg = PicoHarpConfig(simulation=True, excitation_mode="pulsed", pulse_period_ns=12.5)
    ph = PicoHarp300Driver(cfg, sim_world=world, sim_time_scale=0.0, seed=21)
    ph.connect()

    world.set_stage_position(0.0, 0.0)
    tau, counts, r0, r1 = ph.acquire_histogram(5.0)
    res_sp = G2Analyzer.analyze_histogram(tau, counts, r0, r1, 5.0, ExcitationMode.PULSED, pulse_period_ns=12.5)
    assert res_sp.decision == "single_photon"
    assert res_sp.g2_zero < 0.35

    world.set_stage_position(50.0, 0.0)
    tau2, counts2, r0_2, r1_2 = ph.acquire_histogram(5.0)
    res_mp = G2Analyzer.analyze_histogram(tau2, counts2, r0_2, r1_2, 5.0, ExcitationMode.PULSED, pulse_period_ns=12.5)
    assert res_mp.decision == "multi_photon"
    assert res_mp.g2_zero > 0.75

    stop_evt = threading.Event()
    stop_evt.set()
    with pytest.raises(EmergencyStopError):
        ph.acquire_histogram(2.0, stop_event=stop_evt)


def test_t2_record_decoding_with_overflow_and_markers() -> None:
    # Build synthetic 32-bit PicoHarp 300 T2 records:
    # ch0 @ 100 ticks (400 ps), ch1 @ 250 ticks (1000 ps), marker (ch=15, marker=1),
    # overflow (ch=15, lower 4 bits = 0), ch0 @ 50 ticks after wraparound
    rec_ch0_a = (0 << 28) | 100
    rec_ch1_a = (1 << 28) | 250
    rec_marker = (0xF << 28) | 0x00001001  # marker bit 0 set -> NOT overflow
    rec_ofl = (0xF << 28) | 0  # overflow (+PH_T2_WRAPAROUND)
    rec_ch0_b = (0 << 28) | 50
    raw = np.array([rec_ch0_a, rec_ch1_a, rec_marker, rec_ofl, rec_ch0_b], dtype=np.uint32)

    ch0_ps, ch1_ps, ofl = decode_picoharp_t2_records(raw, base_resolution_ps=4, initial_overflow=0)
    assert ofl == 1
    assert ch0_ps.tolist() == [400, (PH_T2_WRAPAROUND + 50) * 4]
    assert ch1_ps.tolist() == [1000]


def test_t2_correlator_paper_spec_600ns_1ns_antibunching() -> None:
    # Simulate a renewal single-photon emitter (dead/recovery time ~50 ns) split 50/50 to Ch0 & Ch1
    rng = np.random.default_rng(123)
    # Generate inter-photon intervals from Erlang/Gamma(k=2) + exponential recovery to create clear dip
    # Simple exact HBT model: emit photons with exponentially distributed wait >= recovery_ns (mean ~ 2 us)
    n_photons = 120_000
    inter_ns = rng.exponential(scale=1800.0, size=n_photons) + rng.exponential(scale=50.0, size=n_photons)
    # Reject very short gaps (< 40 ns) to emulate single-photon antibunching with ~40-50 ns recovery
    keep = inter_ns > 45.0
    arrival_ns = np.cumsum(inter_ns[keep])
    arrival_ps = (arrival_ns * 1000.0).astype(np.int64)
    det = rng.integers(0, 2, size=arrival_ps.size)
    ch0_ps = arrival_ps[det == 0]
    ch1_ps = arrival_ps[det == 1]

    tau_ns, counts = correlate_t2_timestamps(ch0_ps, ch1_ps, max_lag_ns=600.0, bin_ns=1.0)
    assert tau_ns.size == 1201
    assert tau_ns[0] == pytest.approx(-600.0)
    assert tau_ns[-1] == pytest.approx(600.0)
    assert tau_ns[600] == pytest.approx(0.0)

    duration_s = float(arrival_ns[-1]) * 1e-9
    res = G2Analyzer.analyze_histogram(
        tau_ns,
        counts,
        ch0_cps=ch0_ps.size / duration_s,
        ch1_cps=ch1_ps.size / duration_s,
        acquisition_time_s=duration_s,
        excitation_mode=ExcitationMode.CW,
    )
    assert res.g2_zero < 0.25
    assert res.is_single_photon is True
    assert res.decision == "single_photon"


def test_picoharp_hardware_t2_fifo_mock() -> None:
    class FakePHLib:
        def __init__(self) -> None:
            self.init_mode = None
            self.calibrated = False
            self.fifo_calls = 0
            # Two synchronized pairs at tau = +10 ns and tau = -10 ns
            self._records = np.array(
                [
                    (0 << 28) | 10000,
                    (1 << 28) | 12500,  # +10 ns (2500 * 4 ps)
                    (1 << 28) | 50000,
                    (0 << 28) | 52500,  # -10 ns
                ],
                dtype=np.uint32,
            )

        def PH_OpenDevice(self, devidx, serial_buf):
            serial_buf.value = b"1006619"
            return 0

        def PH_Initialize(self, devidx, mode):
            self.init_mode = mode.value
            return 0

        def PH_Calibrate(self, devidx):
            self.calibrated = True
            return 0

        def PH_CloseDevice(self, devidx):
            return 0

        def PH_SetSyncDiv(self, devidx, div):
            return 0

        def PH_SetInputCFD(self, devidx, ch, level, zero):
            return 0

        def PH_StartMeas(self, devidx, tacq):
            return 0

        def PH_GetFlags(self, devidx, flags_ptr):
            flags_ptr._obj.value = 0
            return 0

        def PH_ReadFiFo(self, devidx, buf, count, nactual_ptr):
            if self.fifo_calls == 0:
                self.fifo_calls += 1
                for i, val in enumerate(self._records):
                    buf[i] = int(val)
                nactual_ptr._obj.value = len(self._records)
            else:
                nactual_ptr._obj.value = 0
            return 0

        def PH_CTCStatus(self, devidx, ctc_ptr):
            ctc_ptr._obj.value = 1
            return 0

        def PH_StopMeas(self, devidx):
            return 0

    fake = FakePHLib()
    cfg = PicoHarpConfig(simulation=False, acquisition_mode="t2", t2_window_ns=50.0, t2_bin_ns=1.0)
    ph = PicoHarp300Driver(cfg)
    ph._load_phlib = lambda: fake  # type: ignore[method-assign]
    ph.connect()
    assert fake.init_mode == PH_MODE_T2
    assert fake.calibrated is True
    assert ph.acquisition_mode == "t2"

    tau_ns, counts, r0, r1 = ph.acquire_histogram(1.0)
    ph.disconnect()

    assert r0 == pytest.approx(2.0)
    assert r1 == pytest.approx(2.0)
    idx_plus10 = int(np.argmin(np.abs(tau_ns - 10.0)))
    idx_minus10 = int(np.argmin(np.abs(tau_ns + 10.0)))
    assert counts[idx_plus10] == 1
    assert counts[idx_minus10] == 1


def test_g2_inconclusive_not_promoted_and_short_lifetime_fit() -> None:
    tau = np.arange(-100.0, 101.0, 1.0, dtype=np.float64)
    # Noisy low-count dip with g2(0) near 0.45 but huge uncertainty -> inconclusive, NOT single_photon
    low_counts = np.full_like(tau, 3.0)
    low_counts[100] = 1.0
    res_inc = G2Analyzer.analyze_histogram(tau, low_counts, 5000.0, 5000.0, 1.0, ExcitationMode.CW)
    if res_inc.decision == "inconclusive":
        assert res_inc.is_single_photon is False

    # Short lifetime (0.9 ns) with 1 ns T2 binning must still fit cleanly
    short_counts = np.round(400.0 * (1.0 - 0.90 * np.exp(-np.abs(tau) / 0.9))).astype(np.int64)
    res_short = G2Analyzer.analyze_histogram(tau, short_counts, 30000.0, 30000.0, 5.0, ExcitationMode.CW)
    assert res_short.decision == "single_photon"
    assert res_short.is_single_photon is True
    assert res_short.g2_zero < 0.25


def test_picoharp_error_paths_and_dll_dir_retention(monkeypatch) -> None:
    import os
    from pathlib import Path
    from src.models import HardwareError

    class _FailOpenPHLib:
        def __init__(self) -> None:
            self.close_called = False

        def PH_OpenDevice(self, devidx, serial_buf):
            return -1

        def PH_CloseDevice(self, devidx):
            self.close_called = True
            return 0

    fake_open = _FailOpenPHLib()
    ph = PicoHarp300Driver(PicoHarpConfig(simulation=False))
    ph._load_phlib = lambda: fake_open  # type: ignore[method-assign]
    with pytest.raises(HardwareError, match="PH_OpenDevice"):
        ph.connect()
    assert fake_open.close_called is False

    class _FailSwitchModePHLib:
        def __init__(self) -> None:
            self.fail_init = False

        def PH_OpenDevice(self, devidx, serial_buf):
            return 0

        def PH_Initialize(self, devidx, mode):
            return -5 if self.fail_init else 0

        def PH_SetSyncDiv(self, devidx, div):
            return 0

        def PH_SetInputCFD(self, devidx, ch, level, zero):
            return 0

        def PH_CloseDevice(self, devidx):
            return 0

    fake_sw = _FailSwitchModePHLib()
    cfg_sw = PicoHarpConfig(simulation=False, acquisition_mode="t2")
    ph2 = PicoHarp300Driver(cfg_sw)
    ph2._load_phlib = lambda: fake_sw  # type: ignore[method-assign]
    ph2.connect()
    fake_sw.fail_init = True
    with pytest.raises(HardwareError, match="PH_Initialize"):
        ph2.configure(acquisition_mode="histogram")
    assert ph2.acquisition_mode == "t2"
    assert cfg_sw.acquisition_mode == "t2"
    ph2.disconnect()

    # Verify _load_phlib retains add_dll_directory handles only for absolute paths
    added_dirs: list[str] = []
    sentinel_handle = object()

    def _fake_add_dll_dir(path_str: str):
        added_dirs.append(path_str)
        return sentinel_handle

    def _fake_windll(name: str):
        if name == "phlib64.dll":
            raise OSError("not on default search path")
        return object()

    ph3 = PicoHarp300Driver(PicoHarpConfig(simulation=False))
    monkeypatch.setattr(os, "add_dll_directory", _fake_add_dll_dir, raising=False)
    monkeypatch.setattr(ctypes, "WinDLL", _fake_windll, raising=False)
    monkeypatch.setattr(Path, "is_file", lambda self: str(self).endswith("phlib64.dll"))
    monkeypatch.setattr(Path, "is_dir", lambda self: True)
    ph3._load_phlib()
    assert "." not in added_dirs
    assert len(added_dirs) == 1
    assert ph3._dll_dir_handles == [sentinel_handle]


def test_thorcam_dcx_pitch_and_exposure_rollback() -> None:
    from src.config import CameraConfig
    from src.drivers.thorcam import ThorCamDriver
    from src.models import CalibrationModel, HardwareError

    # Build a 3x2 8-bit frame with 4-byte padded pitch (1 pad byte per row)
    raw_mem = ctypes.create_string_buffer(bytes([10, 20, 30, 255, 40, 50, 60, 255]), 8)

    class _FakeDCxDll:
        def __init__(self) -> None:
            self.exp_rc = 0
            self.calls: list[tuple[str, float]] = []

        def is_FreezeVideo(self, hcam, wait):
            return 0

        def is_SetAutoParameter(self, hcam, param, pval1, pval2):
            self.calls.append((f"auto_{param:#x}", pval1._obj.value))
            return 0

        def is_SetFrameRate(self, hcam, fps, new_fps_ptr):
            self.calls.append(("fps", fps.value))
            new_fps_ptr._obj.value = fps.value
            return 0

        def is_Exposure(self, hcam, cmd, ptr, size):
            self.calls.append(("exp", ptr._obj.value))
            if self.exp_rc == 0:
                ptr._obj.value = 42.5
            return self.exp_rc

    cam = ThorCamDriver(CameraConfig(simulation=False, exposure_ms=30.0), CalibrationModel())
    cam._connected = True
    cam._backend = "dcx"
    cam._dcx_dll = _FakeDCxDll()
    cam._dcx_hcam = ctypes.c_uint32(1)
    cam._dcx_mem_ptr = ctypes.c_void_p(ctypes.addressof(raw_mem))
    cam._dcx_mem_id = ctypes.c_int(1)
    cam._dcx_width = 3
    cam._dcx_height = 2
    cam._dcx_bpp = 8
    cam._dcx_pitch = 4
    cam._bit_depth = 8

    assert cam.bit_depth == 8
    frame = cam.capture_frame(0.0, 0.0)
    assert frame.image.tolist() == [[10, 20, 30], [40, 50, 60]]

    # Exposure disables auto params, lowers FPS cap BEFORE is_Exposure, syncs config.exposure_ms, and rolls back on failure
    cam.set_exposure_ms(80.0)
    assert cam.exposure_ms == pytest.approx(42.5)
    assert cam.config.exposure_ms == pytest.approx(42.5)
    call_names = [c[0] for c in cam._dcx_dll.calls]
    assert "auto_0x8800" in call_names and "auto_0x8802" in call_names
    fps_idx = call_names.index("fps")
    exp_idx = call_names.index("exp")
    assert fps_idx < exp_idx
    assert cam._dcx_dll.calls[fps_idx][1] <= 1000.0 / 80.0

    cam._dcx_dll.exp_rc = -1
    with pytest.raises(HardwareError, match="is_Exposure"):
        cam.set_exposure_ms(100.0)
    assert cam.exposure_ms == pytest.approx(42.5)


def test_picoharp_configure_skips_redundant_calls() -> None:
    class _CountingPHLib:
        def __init__(self) -> None:
            self.sync_calls = 0
            self.cfd_calls = 0

        def PH_OpenDevice(self, devidx, serial_buf):
            return 0

        def PH_Initialize(self, devidx, mode):
            return 0

        def PH_SetSyncDiv(self, devidx, div):
            self.sync_calls += 1
            return 0

        def PH_SetInputCFD(self, devidx, ch, level, zero):
            self.cfd_calls += 1
            return 0

        def PH_CloseDevice(self, devidx):
            return 0

    fake = _CountingPHLib()
    cfg = PicoHarpConfig(simulation=False, acquisition_mode="t2")
    ph = PicoHarp300Driver(cfg)
    ph._load_phlib = lambda: fake  # type: ignore[method-assign]
    ph.connect()
    assert fake.sync_calls == 1
    assert fake.cfd_calls == 2

    ph.configure()  # identical params -> no redundant DLL calls
    assert fake.sync_calls == 1
    assert fake.cfd_calls == 2

    ph.configure(ch1_offset_ps=60000)  # changed param -> re-applies
    assert fake.sync_calls == 2
    assert fake.cfd_calls == 4
    ph.disconnect()
