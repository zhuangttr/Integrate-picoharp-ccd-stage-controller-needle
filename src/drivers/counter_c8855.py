"""Hamamatsu C8855-01 Photon Counting Unit driver (64-bit native WinUSB + Simulation).

Directly implements the hardware-verified USB bulk protocol for C8855-01
(VID=0x0661, PID=0x1300, Bulk OUT=0x02, Bulk IN=0x81) via Windows built-in
winusb.dll + setupapi.dll (works under Windows 11 HVCI / Memory Integrity
without unsigned libusb0 drivers), plus a Poisson simulator coupled to
VirtualSampleWorld.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from src.config import CounterConfig
from src.models import EmergencyStopError, HardwareError

if TYPE_CHECKING:
    from src.sim_world import VirtualSampleWorld

logger = logging.getLogger(__name__)

# Hardware-verified Hamamatsu C8855-01 constants
USB_VID = 0x0661
USB_PID = 0x1300
USB_EP_OUT = 0x02
USB_EP_IN = 0x81

CMD_SETUP = 0x01
CMD_READ_PORT = 0x02
CMD_COUNT_START = 0x03
CMD_COUNT_STOP = 0x04
CMD_SET_PMT_POWER = 0x05
CMD_WRITE_PORT = 0x06
CMD_RESET = 0x07
CMD_READ_ID = 0x08

TRANSFER_SINGLE = 1
TRANSFER_BLOCK = 2

TRIGGER_SOFTWARE = 0
TRIGGER_EXTERNAL = 1

OVERFLOW_SENTINEL = 0xFFFFFFFF
EXTERNAL_GATE_TIME_CODE = 0
DEFAULT_GATE_TIME_CODE = 12  # 100 ms

GATE_PRESETS: tuple[dict[str, Any], ...] = (
    {"code": 2, "s": 0.00005, "label": "50 µs"},
    {"code": 3, "s": 0.0001, "label": "100 µs"},
    {"code": 4, "s": 0.0002, "label": "200 µs"},
    {"code": 5, "s": 0.0005, "label": "500 µs"},
    {"code": 6, "s": 0.001, "label": "1 ms"},
    {"code": 7, "s": 0.002, "label": "2 ms"},
    {"code": 8, "s": 0.005, "label": "5 ms"},
    {"code": 9, "s": 0.01, "label": "10 ms"},
    {"code": 10, "s": 0.02, "label": "20 ms"},
    {"code": 11, "s": 0.05, "label": "50 ms"},
    {"code": 12, "s": 0.1, "label": "100 ms"},
    {"code": 13, "s": 0.2, "label": "200 ms"},
    {"code": 14, "s": 0.5, "label": "500 ms"},
    {"code": 15, "s": 1.0, "label": "1 s"},
    {"code": 16, "s": 2.0, "label": "2 s"},
    {"code": 17, "s": 5.0, "label": "5 s"},
    {"code": 18, "s": 10.0, "label": "10 s"},
    {"code": 0, "s": None, "label": "External Gate"},
)

GATE_PRESET_BY_CODE: dict[int, dict[str, Any]] = {int(p["code"]): p for p in GATE_PRESETS}


def gate_preset_for_code(code: int) -> dict[str, Any]:
    return GATE_PRESET_BY_CODE.get(int(code), GATE_PRESET_BY_CODE[DEFAULT_GATE_TIME_CODE])


# ---------------------------------------------------------------------------
# Windows SetupAPI + WinUSB Low-Level Bindings
# ---------------------------------------------------------------------------
_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _setupapi = ctypes.WinDLL("setupapi", use_last_error=True)

    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    DIGCF_PRESENT = 0x00000002
    DIGCF_ALLCLASSES = 0x00000004
    DIGCF_DEVICEINTERFACE = 0x00000010

    SPDRP_DEVICEDESC = 0x00000000
    SPDRP_SERVICE = 0x00000004
    SPDRP_MFG = 0x0000000B
    SPDRP_FRIENDLYNAME = 0x0000000C

    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    FILE_SHARE_READ = 0x00000001
    FILE_SHARE_WRITE = 0x00000002
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    FILE_FLAG_OVERLAPPED = 0x40000000

    AUTO_CLEAR_STALL = 0x02
    PIPE_TRANSFER_TIMEOUT = 0x03
    RESET_PIPE_ON_RESUME = 0x09

    ERROR_FILE_NOT_FOUND = 2
    ERROR_ACCESS_DENIED = 5
    ERROR_INVALID_HANDLE = 6
    ERROR_BAD_COMMAND = 22
    ERROR_GEN_FAILURE = 31
    ERROR_SEM_TIMEOUT = 121
    ERROR_NO_SUCH_DEVICE = 433
    ERROR_OPERATION_ABORTED = 995
    ERROR_IO_PENDING = 997
    ERROR_DEVICE_NOT_CONNECTED = 1167

    WAIT_OBJECT_0 = 0x00000000
    WAIT_TIMEOUT = 0x00000102

    _FATAL_WIN32_ERRORS = frozenset(
        {
            ERROR_FILE_NOT_FOUND,
            ERROR_ACCESS_DENIED,
            ERROR_INVALID_HANDLE,
            ERROR_BAD_COMMAND,
            ERROR_NO_SUCH_DEVICE,
            ERROR_DEVICE_NOT_CONNECTED,
        }
    )

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", ctypes.c_void_p),
        ]

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _SP_DEVINFO_DATA(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("ClassGuid", _GUID),
            ("DevInst", wintypes.DWORD),
            ("Reserved", ctypes.c_void_p),
        ]

    class _SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("InterfaceClassGuid", _GUID),
            ("Flags", wintypes.DWORD),
            ("Reserved", ctypes.c_void_p),
        ]

    _setupapi.SetupDiGetClassDevsW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, wintypes.HWND, wintypes.DWORD]
    _setupapi.SetupDiGetClassDevsW.restype = ctypes.c_void_p
    _setupapi.SetupDiDestroyDeviceInfoList.argtypes = [ctypes.c_void_p]
    _setupapi.SetupDiDestroyDeviceInfoList.restype = wintypes.BOOL
    _setupapi.SetupDiEnumDeviceInfo.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_SP_DEVINFO_DATA)]
    _setupapi.SetupDiEnumDeviceInfo.restype = wintypes.BOOL
    _setupapi.SetupDiGetDeviceInstanceIdW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_SP_DEVINFO_DATA), wintypes.LPWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    _setupapi.SetupDiGetDeviceInstanceIdW.restype = wintypes.BOOL
    _setupapi.SetupDiGetDeviceRegistryPropertyW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_SP_DEVINFO_DATA), wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    _setupapi.SetupDiGetDeviceRegistryPropertyW.restype = wintypes.BOOL
    _setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_SP_DEVINFO_DATA), ctypes.POINTER(_GUID),
        wintypes.DWORD, ctypes.POINTER(_SP_DEVICE_INTERFACE_DATA),
    ]
    _setupapi.SetupDiEnumDeviceInterfaces.restype = wintypes.BOOL
    _setupapi.SetupDiGetDeviceInterfaceDetailW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_SP_DEVICE_INTERFACE_DATA), ctypes.c_void_p,
        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_SP_DEVINFO_DATA),
    ]
    _setupapi.SetupDiGetDeviceInterfaceDetailW.restype = wintypes.BOOL

    _kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    ]
    _kernel32.CreateFileW.restype = ctypes.c_void_p
    _kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    _kernel32.CreateEventW.restype = ctypes.c_void_p
    _kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    _kernel32.WaitForSingleObject.restype = wintypes.DWORD

    _GUID_DEVINTERFACE_USB_DEVICE = _GUID(
        0xA5DCBF10, 0x6530, 0x11D2, (ctypes.c_ubyte * 8)(0x90, 0x1F, 0x00, 0xC0, 0x4F, 0xB9, 0x51, 0xED)
    )


def _parse_guid(text: str) -> Optional[Any]:
    if not _IS_WINDOWS:
        return None
    s = text.strip().strip("{}")
    parts = s.split("-")
    if len(parts) != 5:
        return None
    try:
        d1, d2, d3 = int(parts[0], 16), int(parts[1], 16), int(parts[2], 16)
        tail = bytes.fromhex(parts[3] + parts[4])
        if len(tail) != 8:
            return None
        return _GUID(d1, d2, d3, (ctypes.c_ubyte * 8)(*tail))
    except Exception:
        return None


def _get_dev_reg_str(hdev: Any, devinfo: Any, prop: int) -> str:
    buf = ctypes.create_unicode_buffer(512)
    req = wintypes.DWORD(0)
    ok = _setupapi.SetupDiGetDeviceRegistryPropertyW(
        hdev, ctypes.byref(devinfo), prop, None, buf, ctypes.sizeof(buf), ctypes.byref(req)
    )
    return buf.value if ok else ""


def scan_c8855_usb_devices() -> list[dict[str, Any]]:
    """Enumerate present Windows USB devices matching Hamamatsu C8855-01 (VID_0661&PID_1300)."""
    found: list[dict[str, Any]] = []
    if not _IS_WINDOWS:
        return found
    target_sub = f"VID_{USB_VID:04X}&PID_{USB_PID:04X}"
    hdev = _setupapi.SetupDiGetClassDevsW(None, "USB", None, DIGCF_PRESENT | DIGCF_ALLCLASSES)
    if not hdev or hdev == INVALID_HANDLE_VALUE:
        return found
    try:
        idx = 0
        while True:
            devinfo = _SP_DEVINFO_DATA()
            devinfo.cbSize = ctypes.sizeof(_SP_DEVINFO_DATA)
            if not _setupapi.SetupDiEnumDeviceInfo(hdev, idx, ctypes.byref(devinfo)):
                break
            idx += 1
            id_buf = ctypes.create_unicode_buffer(512)
            if _setupapi.SetupDiGetDeviceInstanceIdW(hdev, ctypes.byref(devinfo), id_buf, 512, None):
                inst_id = id_buf.value
                if target_sub in inst_id.upper():
                    service = _get_dev_reg_str(hdev, devinfo, SPDRP_SERVICE)
                    desc = _get_dev_reg_str(hdev, devinfo, SPDRP_DEVICEDESC)
                    friendly = _get_dev_reg_str(hdev, devinfo, SPDRP_FRIENDLYNAME)
                    mfg = _get_dev_reg_str(hdev, devinfo, SPDRP_MFG)
                    found.append(
                        {
                            "instance_id": inst_id,
                            "description": friendly or desc or "Hamamatsu C8855-01",
                            "manufacturer": mfg,
                            "service": service,
                            "winusb_ready": service.lower() == "winusb",
                        }
                    )
    finally:
        _setupapi.SetupDiDestroyDeviceInfoList(hdev)
    return found


def find_c8855_winusb_paths() -> list[str]:
    """Find Win32 device interface paths for C8855-01 (VID_0661&PID_1300)."""
    if not _IS_WINDOWS:
        return []
    target_sub = f"vid_{USB_VID:04x}&pid_{USB_PID:04x}"
    paths: list[str] = []
    guids_to_try: list[Any] = []

    try:
        import winreg

        base_key = r"SYSTEM\CurrentControlSet\Enum\USB\VID_0661&PID_1300"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_key) as k:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(k, i)
                    i += 1
                except OSError:
                    break
                try:
                    with winreg.OpenKey(k, f"{sub}\\Device Parameters") as pk:
                        for val_name in ("DeviceInterfaceGUIDs", "DeviceInterfaceGUID"):
                            try:
                                val, _ = winreg.QueryValueEx(pk, val_name)
                                items = val if isinstance(val, list) else [val]
                                for gstr in items:
                                    g = _parse_guid(str(gstr))
                                    if g is not None:
                                        guids_to_try.append(g)
                            except OSError:
                                pass
                except OSError:
                    pass
    except Exception:
        pass

    guids_to_try.append(_GUID_DEVINTERFACE_USB_DEVICE)

    for guid in guids_to_try:
        hdev = _setupapi.SetupDiGetClassDevsW(
            ctypes.byref(guid), None, None, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE
        )
        if not hdev or hdev == INVALID_HANDLE_VALUE:
            continue
        try:
            idx = 0
            while True:
                iface = _SP_DEVICE_INTERFACE_DATA()
                iface.cbSize = ctypes.sizeof(_SP_DEVICE_INTERFACE_DATA)
                if not _setupapi.SetupDiEnumDeviceInterfaces(
                    hdev, None, ctypes.byref(guid), idx, ctypes.byref(iface)
                ):
                    break
                idx += 1
                req = wintypes.DWORD(0)
                _setupapi.SetupDiGetDeviceInterfaceDetailW(
                    hdev, ctypes.byref(iface), None, 0, ctypes.byref(req), None
                )
                if req.value == 0:
                    continue
                buf = ctypes.create_string_buffer(req.value)
                cb_size = 8 if struct.calcsize("P") == 8 else 6
                struct.pack_into("<I", buf, 0, cb_size)
                if _setupapi.SetupDiGetDeviceInterfaceDetailW(
                    hdev, ctypes.byref(iface), buf, req.value, None, None
                ):
                    raw_path = buf.raw[4:].decode("utf-16le", errors="ignore").split("\x00", 1)[0]
                    if target_sub in raw_path.lower() and raw_path not in paths:
                        paths.append(raw_path)
        finally:
            _setupapi.SetupDiDestroyDeviceInfoList(hdev)
    return paths


def collect_c8855_diagnostics() -> dict[str, Any]:
    """Read-only diagnostics for Hamamatsu C8855-01 WinUSB availability."""
    devices = scan_c8855_usb_devices()
    paths = find_c8855_winusb_paths()
    winusb_ready = any(d.get("winusb_ready") for d in devices) and bool(paths)
    return {
        "devices": devices,
        "paths": paths,
        "winusb_ready": winusb_ready,
        "summary_jp": (
            f"C8855-01 WinUSB 準備完了 ({len(devices)} 台検出)"
            if winusb_ready
            else (
                f"C8855-01 検出済ですがドライバが '{devices[0].get('service')}' です (Zadig で WinUSB 割当を推奨)"
                if devices
                else "C8855-01 (VID_0661&PID_1300) が USB 未検出です"
            )
        ),
    }


@dataclass
class CounterSample:
    timestamp_s: float
    raw_count: int
    raw_cps: float
    net_cps: float
    gate_s: float
    overflow: bool = False


@dataclass
class CounterSnapshot:
    connected: bool
    running: bool
    simulation: bool
    device_name: str
    board_id: int
    pmt_power: bool
    gate_time_code: int
    gate_label: str
    gate_s: float
    dark_cps: float
    latest_raw_count: int
    latest_raw_cps: float
    latest_net_cps: float
    peak_cps: float
    overflow: bool
    total_samples: int
    mean_cps: float
    std_cps: float
    snr: float
    min_cps: float
    max_cps: float
    sum_counts: int
    times_s: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    cps_values: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    raw_counts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    last_error: str = ""


class _WinUSBTransport:
    """Native 64-bit Windows WinUSB bulk transport for Hamamatsu C8855-01."""

    def __init__(self) -> None:
        self._file_handle: Optional[int] = None
        self._winusb_handle: Optional[ctypes.c_void_p] = None
        self._winusb: Any = None
        self._device_path: Optional[str] = None
        self._io_lock = threading.Lock()
        self._handle_lock = threading.Lock()
        self._aborted = threading.Event()
        self._timeout_cache: dict[int, int] = {}
        self._counting: bool = False
        self._gates_read: int = 0
        self._gate_time_code: int = DEFAULT_GATE_TIME_CODE
        self._transfer_mode: int = TRANSFER_SINGLE
        self._num_gates: int = 2
        self.board_id: int = 0
        self.pmt_power: bool = False
        self.connected: bool = False

    def _load_winusb(self) -> Any:
        if self._winusb is not None:
            return self._winusb
        if not _IS_WINDOWS:
            raise HardwareError("WinUSB backend is only supported on Windows.")
        dll = ctypes.WinDLL("winusb", use_last_error=True)
        dll.WinUsb_Initialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        dll.WinUsb_Initialize.restype = wintypes.BOOL
        dll.WinUsb_Free.argtypes = [ctypes.c_void_p]
        dll.WinUsb_Free.restype = wintypes.BOOL
        dll.WinUsb_SetPipePolicy.argtypes = [
            ctypes.c_void_p, ctypes.c_ubyte, wintypes.ULONG, wintypes.ULONG, ctypes.c_void_p,
        ]
        dll.WinUsb_SetPipePolicy.restype = wintypes.BOOL
        dll.WinUsb_WritePipe.argtypes = [
            ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_void_p, wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG), ctypes.c_void_p,
        ]
        dll.WinUsb_WritePipe.restype = wintypes.BOOL
        dll.WinUsb_ReadPipe.argtypes = [
            ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_void_p, wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG), ctypes.c_void_p,
        ]
        dll.WinUsb_ReadPipe.restype = wintypes.BOOL
        dll.WinUsb_AbortPipe.argtypes = [ctypes.c_void_p, ctypes.c_ubyte]
        dll.WinUsb_AbortPipe.restype = wintypes.BOOL
        dll.WinUsb_ResetPipe.argtypes = [ctypes.c_void_p, ctypes.c_ubyte]
        dll.WinUsb_ResetPipe.restype = wintypes.BOOL
        dll.WinUsb_FlushPipe.argtypes = [ctypes.c_void_p, ctypes.c_ubyte]
        dll.WinUsb_FlushPipe.restype = wintypes.BOOL
        dll.WinUsb_GetOverlappedResult.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_OVERLAPPED), ctypes.POINTER(wintypes.ULONG), wintypes.BOOL,
        ]
        dll.WinUsb_GetOverlappedResult.restype = wintypes.BOOL
        self._winusb = dll
        return dll

    def _set_bool_policy(self, wh: Any, ep: int, policy: int, val: bool) -> None:
        if wh and self._winusb:
            b = ctypes.c_ubyte(1 if val else 0)
            try:
                self._winusb.WinUsb_SetPipePolicy(wh, ep, policy, ctypes.sizeof(b), ctypes.byref(b))
            except Exception:
                pass

    def _set_timeout(self, wh: Any, ep: int, timeout_ms: int) -> None:
        if not wh or not self._winusb:
            return
        clamped = max(0, int(timeout_ms))
        if self._timeout_cache.get(ep) == clamped:
            return
        val = wintypes.ULONG(clamped)
        if self._winusb.WinUsb_SetPipePolicy(wh, ep, PIPE_TRANSFER_TIMEOUT, ctypes.sizeof(val), ctypes.byref(val)):
            self._timeout_cache[ep] = clamped

    def _close_handles_unlocked(self) -> None:
        with self._handle_lock:
            wh = self._winusb_handle
            fh = self._file_handle
            self._winusb_handle = None
            self._file_handle = None
            self._timeout_cache.clear()
            self._counting = False
        if wh and self._winusb:
            try:
                self._winusb.WinUsb_Free(wh)
            except Exception:
                pass
        if fh:
            try:
                _kernel32.CloseHandle(fh)
            except Exception:
                pass
        self.connected = False

    def _overlapped_xfer(
        self,
        is_read: bool,
        pipe_id: int,
        buf: Any,
        nbytes: int,
        timeout_ms: int,
        stop_event: Optional[threading.Event] = None,
    ) -> int:
        op_name = "WinUsb_ReadPipe" if is_read else "WinUsb_WritePipe"
        with self._io_lock:
            with self._handle_lock:
                wh = self._winusb_handle
            if not wh or not self._winusb:
                self.connected = False
                raise HardwareError("C8855-01 WinUSB device is not open.")

            self._set_timeout(wh, pipe_id, 0)
            h_event = _kernel32.CreateEventW(None, True, False, None)
            if not h_event:
                err = ctypes.get_last_error()
                raise HardwareError(f"CreateEventW failed (Win32 error {err})")

            ov = _OVERLAPPED()
            ov.hEvent = h_event
            transferred = wintypes.ULONG(0)
            try:
                fn = self._winusb.WinUsb_ReadPipe if is_read else self._winusb.WinUsb_WritePipe
                ok = fn(wh, pipe_id, buf, nbytes, ctypes.byref(transferred), ctypes.byref(ov))
                if ok:
                    return int(transferred.value)
                err = ctypes.get_last_error()
                if err != ERROR_IO_PENDING:
                    if err in _FATAL_WIN32_ERRORS:
                        self._close_handles_unlocked()
                    raise HardwareError(f"C8855-01 {op_name} failed (Win32 error {err})")

                deadline = time.monotonic() + max(0.05, timeout_ms / 1000.0)
                aborted = False
                timed_out = False
                while True:
                    if self._aborted.is_set() or (stop_event is not None and stop_event.is_set()):
                        aborted = True
                        break
                    rem_s = deadline - time.monotonic()
                    if rem_s <= 0:
                        timed_out = True
                        break
                    wres = _kernel32.WaitForSingleObject(h_event, max(1, min(80, int(rem_s * 1000))))
                    if wres == WAIT_OBJECT_0:
                        break
                    if wres == WAIT_TIMEOUT:
                        continue
                    aborted = True
                    break

                if aborted or timed_out:
                    try:
                        self._winusb.WinUsb_AbortPipe(wh, pipe_id)
                    except Exception:
                        pass
                    self._winusb.WinUsb_GetOverlappedResult(wh, ctypes.byref(ov), ctypes.byref(transferred), True)
                    if aborted:
                        raise EmergencyStopError(f"C8855-01 {op_name} cancelled.")
                    raise HardwareError(f"C8855-01 {op_name} timed out after {timeout_ms} ms.")

                if not self._winusb.WinUsb_GetOverlappedResult(wh, ctypes.byref(ov), ctypes.byref(transferred), False):
                    err = ctypes.get_last_error()
                    if err == ERROR_OPERATION_ABORTED:
                        raise EmergencyStopError(f"C8855-01 {op_name} aborted.")
                    if err in _FATAL_WIN32_ERRORS:
                        self._close_handles_unlocked()
                    raise HardwareError(f"C8855-01 {op_name} error (Win32 error {err})")
                return int(transferred.value)
            finally:
                try:
                    _kernel32.CloseHandle(h_event)
                except Exception:
                    pass

    def _bulk_write(self, payload: bytes, timeout_ms: int = 1000, stop_event: Optional[threading.Event] = None) -> int:
        buf = ctypes.create_string_buffer(payload, len(payload))
        return self._overlapped_xfer(False, USB_EP_OUT, buf, len(payload), timeout_ms, stop_event)

    def _bulk_read(self, nbytes: int, timeout_ms: int = 3000, stop_event: Optional[threading.Event] = None) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        nread = self._overlapped_xfer(True, USB_EP_IN, buf, nbytes, timeout_ms, stop_event)
        return buf.raw[:nread]

    def abort_io(self) -> None:
        self._aborted.set()
        with self._handle_lock:
            wh = self._winusb_handle
            dll = self._winusb
        if wh and dll:
            for ep in (USB_EP_IN, USB_EP_OUT):
                try:
                    dll.WinUsb_AbortPipe(wh, ep)
                except Exception:
                    pass

    def open(self, board_id: int = 0) -> int:
        if self._winusb_handle or self._file_handle:
            self.close()
        self._aborted.clear()
        dll = self._load_winusb()
        paths = find_c8855_winusb_paths()
        if not paths:
            devs = scan_c8855_usb_devices()
            if devs:
                svc = devs[0].get("service") or "unknown"
                raise HardwareError(
                    f"C8855-01 は検出されましたが WinUSB が開けません (ドライバ: {svc})。"
                    "Zadig で VID_0661/PID_1300 に WinUSB を割り当ててください。"
                )
            raise HardwareError("C8855-01 (VID_0661&PID_1300) が USB 接続されていません。")

        last_err: Optional[Exception] = None
        for path in paths:
            fh = _kernel32.CreateFileW(
                path,
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                None,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
                None,
            )
            if not fh or fh == INVALID_HANDLE_VALUE:
                last_err = OSError(f"CreateFileW failed on {path} (err={ctypes.get_last_error()})")
                continue

            wh = ctypes.c_void_p()
            if not dll.WinUsb_Initialize(fh, ctypes.byref(wh)):
                err = ctypes.get_last_error()
                _kernel32.CloseHandle(fh)
                last_err = OSError(f"WinUsb_Initialize failed (Win32 error {err})")
                continue

            with self._handle_lock:
                self._file_handle = fh
                self._winusb_handle = wh
                self._device_path = path
            for ep in (USB_EP_OUT, USB_EP_IN):
                self._set_bool_policy(wh, ep, AUTO_CLEAR_STALL, True)
                self._set_bool_policy(wh, ep, RESET_PIPE_ON_RESUME, True)
            self._timeout_cache.clear()
            try:
                dll.WinUsb_FlushPipe(wh, USB_EP_IN)
            except Exception:
                pass
            self.connected = True
            self._counting = False
            self._gates_read = 0

            try:
                detected_id = self.read_id()
            except Exception:
                try:
                    self._bulk_write(bytes([CMD_COUNT_STOP]), timeout_ms=500)
                    time.sleep(0.01)
                    self._bulk_write(bytes([CMD_RESET]), timeout_ms=500)
                    time.sleep(0.02)
                    dll.WinUsb_ResetPipe(wh, USB_EP_IN)
                    dll.WinUsb_FlushPipe(wh, USB_EP_IN)
                    detected_id = self.read_id()
                except Exception as exc:
                    last_err = exc
                    self.close()
                    continue

            if board_id and detected_id != board_id and len(paths) > 1:
                self.close()
                continue
            self.board_id = detected_id
            return detected_id

        raise HardwareError(f"WinUSB で C8855-01 を開けませんでした: {last_err}")

    def close(self) -> None:
        self.abort_io()
        with self._io_lock:
            self._close_handles_unlocked()

    def read_id(self) -> int:
        self._aborted.clear()
        self._bulk_write(bytes([CMD_READ_ID, 0, 0, 0, 0, 0, 0, 0]), timeout_ms=1000)
        raw = self._bulk_read(4, timeout_ms=1000)
        return ((raw[0] >> 4) & 0x0F) if raw else 0

    def reset(self) -> None:
        self._aborted.clear()
        self._counting = False
        self._gates_read = 0
        self._bulk_write(bytes([CMD_RESET]), timeout_ms=1000)
        time.sleep(0.01)
        with self._handle_lock:
            wh, dll = self._winusb_handle, self._winusb
        if wh and dll:
            try:
                dll.WinUsb_FlushPipe(wh, USB_EP_IN)
            except Exception:
                pass

    def set_pmt_power(self, enabled: bool) -> None:
        self._aborted.clear()
        self._bulk_write(bytes([CMD_SET_PMT_POWER, 1 if enabled else 0, 0, 0, 0, 0, 0, 0]), timeout_ms=1000)
        time.sleep(0.005)
        self.pmt_power = bool(enabled)

    def setup(self, gate_time_code: int, transfer_mode: int, num_gates: int) -> None:
        self._aborted.clear()
        gc = int(gate_time_code) & 0xFF
        tm = int(transfer_mode)
        ng = int(num_gates)
        if tm == TRANSFER_SINGLE:
            ng = max(2, min(1024, ng))
            pkt = bytes([CMD_SETUP, gc, ng & 0xFF, (ng >> 8) & 0xFF, 0, 0, 0, 0])
        elif tm == TRANSFER_BLOCK:
            ng = max(1, min(512, ng))
            nb = ng * 4
            pkt = bytes([CMD_SETUP, gc, 1, 0, nb & 0xFF, (nb >> 8) & 0xFF, 0, 0])
        else:
            raise ValueError(f"Invalid transfer_mode: {transfer_mode}")
        self._gate_time_code = gc
        self._transfer_mode = tm
        self._num_gates = ng
        self._gates_read = 0
        self._bulk_write(pkt, timeout_ms=1000)
        time.sleep(0.005)

    def count_start(self, trigger_mode: int = TRIGGER_SOFTWARE) -> None:
        self._aborted.clear()
        self._gates_read = 0
        self._bulk_write(bytes([CMD_COUNT_START, int(trigger_mode) & 0xFF, 0, 0, 0, 0, 0, 0]), timeout_ms=1000)
        self._counting = True

    def count_stop(self) -> None:
        self._aborted.clear()
        was_counting = self._counting
        self._counting = False
        try:
            self._bulk_write(bytes([CMD_COUNT_STOP]), timeout_ms=1000)
        except Exception:
            pass
        preset = gate_preset_for_code(self._gate_time_code)
        gate_s = preset["s"] if preset["s"] is not None else 0.5
        need_reset = False
        if was_counting and self._transfer_mode == TRANSFER_SINGLE and self._gates_read < self._num_gates:
            if gate_s > 1.2:
                need_reset = True
            else:
                drain_deadline = time.monotonic() + max(0.4, min(1.5, gate_s + 0.4))
                drained = False
                try:
                    while time.monotonic() < drain_deadline:
                        rem_ms = max(100, int((drain_deadline - time.monotonic()) * 1000))
                        raw = self._bulk_read(4, timeout_ms=min(1000, rem_ms))
                        if len(raw) < 4 or struct.unpack("<I", raw[:4])[0] == OVERFLOW_SENTINEL:
                            drained = True
                            break
                except Exception:
                    pass
                if not drained:
                    need_reset = True
        elif was_counting and self._transfer_mode == TRANSFER_BLOCK:
            need_reset = True

        if need_reset:
            want_pmt = self.pmt_power
            try:
                self._bulk_write(bytes([CMD_RESET]), timeout_ms=1000)
                time.sleep(0.015)
            except Exception:
                pass
            with self._handle_lock:
                wh, dll = self._winusb_handle, self._winusb
            if wh and dll:
                try:
                    dll.WinUsb_ResetPipe(wh, USB_EP_IN)
                    dll.WinUsb_FlushPipe(wh, USB_EP_IN)
                except Exception:
                    pass
            if want_pmt:
                try:
                    self.set_pmt_power(True)
                except Exception:
                    pass
        else:
            time.sleep(0.005)
            with self._handle_lock:
                wh, dll = self._winusb_handle, self._winusb
            if wh and dll:
                try:
                    dll.WinUsb_FlushPipe(wh, USB_EP_IN)
                except Exception:
                    pass

    def read_counts(self, stop_event: Optional[threading.Event] = None) -> tuple[list[int], bool]:
        if stop_event is not None and stop_event.is_set():
            return [], False
        self._aborted.clear()
        preset = gate_preset_for_code(self._gate_time_code)
        is_ext = preset["s"] is None
        gate_s = preset["s"] if preset["s"] is not None else 1.0

        if self._transfer_mode == TRANSFER_SINGLE:
            timeout_ms = 2000 if is_ext else int(max(1500, gate_s * 1000 * 2.5 + 1500))
            for _ in range(3):
                raw = self._bulk_read(4, timeout_ms=timeout_ms, stop_event=stop_event)
                nwords = len(raw) // 4
                if nwords == 0:
                    raise HardwareError("C8855-01 returned 0 bytes on bulk IN.")
                vals = list(struct.unpack(f"<{nwords}I", raw[: nwords * 4]))
                if self._gates_read == 0 and all(v == OVERFLOW_SENTINEL for v in vals):
                    continue
                self._gates_read += nwords
                return vals, any(v == OVERFLOW_SENTINEL for v in vals)
            raise HardwareError("C8855-01 returned only stop-sentinel words.")

        nbytes = self._num_gates * 4
        total_timeout_ms = (
            max(3000, self._num_gates * 1000)
            if is_ext
            else int(max(2500, gate_s * self._num_gates * 1000 * 2.5 + 2000))
        )
        deadline = time.monotonic() + total_timeout_ms / 1000.0
        chunks = bytearray()
        while len(chunks) < nbytes:
            if stop_event is not None and stop_event.is_set():
                return [], False
            rem_ms = int((deadline - time.monotonic()) * 1000)
            if rem_ms <= 0:
                break
            part = self._bulk_read(nbytes - len(chunks), timeout_ms=max(200, rem_ms), stop_event=stop_event)
            if not part:
                break
            chunks.extend(part)
            if len(chunks) >= 4 and len(chunks) % 4 == 0:
                if struct.unpack_from("<I", chunks, len(chunks) - 4)[0] == OVERFLOW_SENTINEL:
                    break
        nwords = len(chunks) // 4
        if nwords == 0:
            raise HardwareError("C8855-01 block read timed out.")
        vals = list(struct.unpack(f"<{nwords}I", bytes(chunks[: nwords * 4])))
        return vals, any(v == OVERFLOW_SENTINEL for v in vals)


class CounterC8855Driver:
    """Thread-safe driver for Hamamatsu C8855-01 Photon Counting Unit.

    Supports both live 64-bit WinUSB control and VirtualSampleWorld-coupled
    Poisson simulation. Implements `get_count_rates()` so AutoAligner can use
    C8855-01 directly for 50 nm confocal alignment.
    """

    def __init__(
        self,
        config: CounterConfig,
        sim_world: VirtualSampleWorld | None = None,
        sim_time_scale: float = 0.05,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self._sim_world = sim_world
        self._sim_time_scale = max(0.0, float(sim_time_scale))
        self._rng = np.random.default_rng(seed)

        self._lock = threading.RLock()
        self._data_lock = threading.Lock()
        self._transport = _WinUSBTransport()
        self._connected: bool = False
        self._board_id: int = int(config.board_id)
        self._device_name: str = "未接続"
        self._pmt_power: bool = False
        self._gate_time_code: int = int(config.gate_time_code)
        self._transfer_mode: int = int(config.transfer_mode)
        self._num_gates: int = max(2, int(config.num_gates))
        self._trigger_mode: int = int(config.trigger_mode)
        self._dark_cps: float = max(0.0, float(config.dark_cps))

        # Continuous streaming state
        self._stream_running: bool = False
        self._stream_stop = threading.Event()
        self._stream_thread: Optional[threading.Thread] = None
        self._stream_start_mono: float = 0.0
        self._history: deque[CounterSample] = deque(maxlen=5000)
        self._peak_cps: float = 0.0
        self._last_error: str = ""

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def is_running(self) -> bool:
        with self._data_lock:
            return self._stream_running

    @property
    def pmt_power(self) -> bool:
        with self._lock:
            return self._pmt_power

    @property
    def dark_cps(self) -> float:
        with self._data_lock:
            return self._dark_cps

    def set_dark_cps(self, dark_cps: float) -> None:
        val = max(0.0, float(dark_cps))
        with self._data_lock:
            self._dark_cps = val
        self.config.dark_cps = val

    def reset_peak_hold(self) -> None:
        with self._data_lock:
            self._peak_cps = 0.0

    def clear_history(self) -> None:
        with self._data_lock:
            self._history.clear()
            self._peak_cps = 0.0
            self._last_error = ""

    def connect(self) -> None:
        with self._lock:
            if self._connected:
                return
            if self.config.simulation:
                self._connected = True
                self._board_id = int(self.config.board_id)
                self._device_name = "Hamamatsu C8855-01 (シミュレーター)"
                return

            bid = self._transport.open(board_id=int(self.config.board_id))
            self._board_id = bid
            self._device_name = f"Hamamatsu C8855-01 (WinUSB, ID={bid})"
            self._connected = True
            logger.info("Connected to %s", self._device_name)

    def disconnect(self) -> None:
        self.stop_continuous()
        with self._lock:
            if not self._connected:
                return
            try:
                if not self.config.simulation:
                    self._transport.close()
            finally:
                self._connected = False
                self._device_name = "未接続"

    def stop(self, emergency: bool = False) -> None:
        _ = emergency
        self._stream_stop.set()
        if not self.config.simulation and self._connected:
            self._transport.abort_io()
        th = self._stream_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)

    def configure(
        self,
        gate_time_code: Optional[int] = None,
        transfer_mode: Optional[int] = None,
        num_gates: Optional[int] = None,
        trigger_mode: Optional[int] = None,
    ) -> None:
        with self._lock:
            if gate_time_code is not None:
                self._gate_time_code = int(gate_time_code)
                self.config.gate_time_code = self._gate_time_code
            if transfer_mode is not None:
                self._transfer_mode = int(transfer_mode)
                self.config.transfer_mode = self._transfer_mode
            if num_gates is not None:
                self._num_gates = max(1, int(num_gates))
                self.config.num_gates = self._num_gates
            if trigger_mode is not None:
                self._trigger_mode = int(trigger_mode)
                self.config.trigger_mode = self._trigger_mode

    def set_pmt_power(self, enabled: bool) -> None:
        with self._lock:
            self._require_connected()
            if not self.config.simulation:
                self._transport.set_pmt_power(bool(enabled))
            self._pmt_power = bool(enabled)

    def _require_connected(self) -> None:
        if not self._connected:
            raise HardwareError("Hamamatsu C8855-01 is not connected.")

    def _sample_sim_cps(self) -> float:
        if self._sim_world is not None:
            sx, sy = self._sim_world.get_stage_position()
            total_cps, _, _ = self._sim_world.sample_pl_at(sx, sy)
            return max(50.0, float(total_cps))
        return 25_000.0

    def _gate_duration_s(self, gate_time_code: Optional[int] = None) -> float:
        code = self._gate_time_code if gate_time_code is None else int(gate_time_code)
        preset = gate_preset_for_code(code)
        return float(preset["s"]) if preset["s"] is not None else 0.1

    def measure_single(
        self,
        gate_time_code: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> CounterSample:
        """Acquire a single gate measurement and append it to history."""
        with self._lock:
            self._require_connected()
            code = self._gate_time_code if gate_time_code is None else int(gate_time_code)
            gate_s = self._gate_duration_s(code)

            if self.config.simulation:
                wait_s = min(0.15, gate_s * self._sim_time_scale)
                if wait_s > 0.0:
                    deadline = time.monotonic() + wait_s
                    while time.monotonic() < deadline:
                        if stop_event is not None and stop_event.is_set():
                            raise EmergencyStopError("C8855-01 single measurement aborted.")
                        time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
                true_cps = self._sample_sim_cps()
                raw_count = int(self._rng.poisson(max(0.0, true_cps * gate_s)))
                overflow = False
            else:
                self._transport.setup(code, TRANSFER_SINGLE, 2)
                self._transport.count_start(self._trigger_mode)
                try:
                    vals, overflow = self._transport.read_counts(stop_event=stop_event)
                    raw_count = int(vals[0]) if vals else 0
                finally:
                    self._transport.count_stop()

            raw_cps = (float(raw_count) / gate_s) if gate_s > 0 else float(raw_count)
            with self._data_lock:
                net_cps = max(0.0, raw_cps - self._dark_cps)
                t_rel = (
                    (time.monotonic() - self._stream_start_mono)
                    if self._stream_start_mono > 0.0
                    else (self._history[-1].timestamp_s + gate_s if self._history else 0.0)
                )
                sample = CounterSample(
                    timestamp_s=float(t_rel),
                    raw_count=raw_count,
                    raw_cps=raw_cps,
                    net_cps=net_cps,
                    gate_s=gate_s,
                    overflow=bool(overflow),
                )
                self._history.append(sample)
                if not overflow and net_cps > self._peak_cps:
                    self._peak_cps = net_cps
            return sample

    def get_count_rates(self) -> tuple[float, float]:
        """AutoAligner-compatible photon count-rate interface returning (net_cps, 0.0)."""
        if self.is_running:
            snap = self.get_snapshot()
            if snap.total_samples > 0:
                return (float(snap.latest_net_cps), 0.0)
        sample = self.measure_single()
        return (float(sample.net_cps), 0.0)

    def start_continuous(
        self,
        max_points: int = 0,
        gate_time_code: Optional[int] = None,
        transfer_mode: Optional[int] = None,
        trigger_mode: Optional[int] = None,
    ) -> None:
        """Start background continuous (max_points=0) or finite N-point counting."""
        self.stop_continuous()
        self.configure(
            gate_time_code=gate_time_code,
            transfer_mode=transfer_mode,
            trigger_mode=trigger_mode,
        )
        with self._lock:
            self._require_connected()
        with self._data_lock:
            self._stream_stop.clear()
            self._stream_running = True
            self._stream_start_mono = time.monotonic()
            self._last_error = ""
        self._stream_thread = threading.Thread(
            target=self._stream_loop,
            args=(max(0, int(max_points)),),
            name="C8855Stream",
            daemon=True,
        )
        self._stream_thread.start()

    def stop_continuous(self) -> None:
        self._stream_stop.set()
        if not self.config.simulation and self._connected:
            self._transport.abort_io()
        th = self._stream_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.5)
        self._stream_thread = None
        with self._data_lock:
            self._stream_running = False

    def _record_samples(self, raw_vals: list[int], gate_s: float, overflow: bool) -> None:
        now_rel = max(0.0, time.monotonic() - self._stream_start_mono)
        n = len(raw_vals)
        with self._data_lock:
            for idx, v in enumerate(raw_vals):
                ov = bool(overflow or v == OVERFLOW_SENTINEL)
                raw_cps = 0.0 if ov else ((float(v) / gate_s) if gate_s > 0 else float(v))
                net_cps = 0.0 if ov else max(0.0, raw_cps - self._dark_cps)
                t_i = max(0.0, now_rel - (n - 1 - idx) * gate_s)
                self._history.append(
                    CounterSample(
                        timestamp_s=t_i,
                        raw_count=int(v),
                        raw_cps=raw_cps,
                        net_cps=net_cps,
                        gate_s=gate_s,
                        overflow=ov,
                    )
                )
                if not ov and net_cps > self._peak_cps:
                    self._peak_cps = net_cps

    def _stream_loop(self, max_points: int) -> None:
        code = self._gate_time_code
        tmode = self._transfer_mode
        trig = self._trigger_mode
        gate_s = self._gate_duration_s(code)
        collected = 0
        try:
            if self.config.simulation:
                while not self._stream_stop.is_set():
                    if max_points > 0 and collected >= max_points:
                        break
                    wait_s = max(0.02, min(0.5, gate_s * max(self._sim_time_scale, 0.25)))
                    if self._stream_stop.wait(wait_s):
                        break
                    true_cps = self._sample_sim_cps()
                    val = int(self._rng.poisson(max(0.0, true_cps * gate_s)))
                    self._record_samples([val], gate_s, False)
                    collected += 1
                return

            # Real WinUSB loop: batch up to 1024 gates per setup in Single mode or 32 gates in Block mode
            while not self._stream_stop.is_set():
                if max_points > 0 and collected >= max_points:
                    break
                rem = (max_points - collected) if max_points > 0 else 1024
                if tmode == TRANSFER_BLOCK:
                    batch_gates = max(1, min(32, rem))
                else:
                    batch_gates = max(2, min(1024, rem if rem >= 2 else 2))

                with self._lock:
                    if not self._connected:
                        break
                    self._transport.setup(code, tmode, batch_gates)
                    self._transport.count_start(trig)

                batch_read = 0
                try:
                    while not self._stream_stop.is_set() and batch_read < batch_gates:
                        if max_points > 0 and collected >= max_points:
                            break
                        vals, ov = self._transport.read_counts(stop_event=self._stream_stop)
                        if not vals:
                            break
                        if max_points > 0 and (collected + len(vals)) > max_points:
                            vals = vals[: max_points - collected]
                        self._record_samples(vals, gate_s, ov)
                        batch_read += len(vals)
                        collected += len(vals)
                finally:
                    with self._lock:
                        if self._connected:
                            self._transport.count_stop()
        except EmergencyStopError:
            pass
        except Exception as exc:
            logger.exception("C8855-01 stream loop error")
            with self._data_lock:
                self._last_error = str(exc)
        finally:
            with self._data_lock:
                self._stream_running = False

    def get_snapshot(self, max_points: int = 0) -> CounterSnapshot:
        preset = gate_preset_for_code(self._gate_time_code)
        gate_s = self._gate_duration_s()
        with self._data_lock:
            hist = list(self._history)
            running = self._stream_running
            dark_cps = self._dark_cps
            peak_cps = self._peak_cps
            last_error = self._last_error

        total_n = len(hist)
        if max_points > 0 and total_n > max_points:
            view = hist[-max_points:]
        else:
            view = hist

        if view:
            times = np.array([s.timestamp_s for s in view], dtype=np.float64)
            cps = np.array([s.net_cps for s in view], dtype=np.float64)
            raw = np.array([s.raw_count for s in view], dtype=np.int64)
            valid = cps[~np.array([s.overflow for s in view], dtype=bool)]
            if valid.size > 0:
                mean_v = float(np.mean(valid))
                std_v = float(np.std(valid))
                snr = (mean_v / std_v) if std_v > 1e-9 else 0.0
                min_v = float(np.min(valid))
                max_v = float(np.max(valid))
            else:
                mean_v = std_v = snr = min_v = max_v = 0.0
            sum_cnt = int(sum(s.raw_count for s in hist if not s.overflow))
            latest = hist[-1]
            lat_raw = latest.raw_count
            lat_rcps = latest.raw_cps
            lat_ncps = latest.net_cps
            lat_ov = latest.overflow
        else:
            times = np.empty(0, dtype=np.float64)
            cps = np.empty(0, dtype=np.float64)
            raw = np.empty(0, dtype=np.int64)
            mean_v = std_v = snr = min_v = max_v = 0.0
            sum_cnt = 0
            lat_raw = 0
            lat_rcps = 0.0
            lat_ncps = 0.0
            lat_ov = False

        return CounterSnapshot(
            connected=self.is_connected,
            running=running,
            simulation=bool(self.config.simulation),
            device_name=self._device_name,
            board_id=self._board_id,
            pmt_power=self.pmt_power,
            gate_time_code=self._gate_time_code,
            gate_label=str(preset["label"]),
            gate_s=gate_s,
            dark_cps=dark_cps,
            latest_raw_count=lat_raw,
            latest_raw_cps=lat_rcps,
            latest_net_cps=lat_ncps,
            peak_cps=peak_cps,
            overflow=lat_ov,
            total_samples=total_n,
            mean_cps=mean_v,
            std_cps=std_v,
            snr=snr,
            min_cps=min_v,
            max_cps=max_v,
            sum_counts=sum_cnt,
            times_s=times,
            cps_values=cps,
            raw_counts=raw,
            last_error=last_error,
        )
