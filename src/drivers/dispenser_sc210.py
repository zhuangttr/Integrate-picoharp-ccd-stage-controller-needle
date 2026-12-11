from __future__ import annotations

import importlib
import math
import threading
import time
from typing import TYPE_CHECKING, Any

from src.config import DispenserConfig
from src.models import EmergencyStopError, HardwareError

if TYPE_CHECKING:
    from src.sim_world import VirtualSampleWorld

_STX = b"\x02"
_CRLF = b"\r\n"


class DispenserSC210:
    """Thread-safe driver for the Kohzu SC-210 vertical dispenser controller (STX/CRLF tab protocol)."""

    _UM_PER_PULSE: float = 0.25  # Verified Kohzu SC-210 Z-stage resolution: 4 pulses/um
    _SIM_TRAVEL_SPEED_UM_PER_S: float = 2000.0
    _POLL_SLICE_S: float = 0.002

    def __init__(
        self,
        config: DispenserConfig,
        sim_world: VirtualSampleWorld | None = None,
        sim_time_scale: float = 0.01,
    ) -> None:
        self.config: DispenserConfig = config
        self._sim_world: VirtualSampleWorld | None = sim_world
        self._sim_time_scale: float = max(0.0, float(sim_time_scale))

        self._lock: threading.RLock = threading.RLock()
        self._io_lock: threading.RLock = threading.RLock()
        self._stop_flag: threading.Event = threading.Event()

        self._connected: bool = False
        self._serial: Any = None
        self._needle_retracted: bool = True

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def needle_retracted(self) -> bool:
        with self._lock:
            return self._needle_retracted

    def connect(self) -> None:
        with self._lock:
            if self._connected:
                return
            self._stop_flag.clear()
            if self.config.simulation:
                self._connected = True
                self._set_needle_retracted(True)
                return

            try:
                serial_mod = importlib.import_module("serial")
            except ImportError as exc:
                raise HardwareError(
                    "pyserial is required for non-simulation DispenserSC210 operation."
                ) from exc

            try:
                self._serial = serial_mod.Serial(
                    port=self.config.port,
                    baudrate=self.config.baudrate,
                    bytesize=serial_mod.EIGHTBITS,
                    parity=serial_mod.PARITY_NONE,
                    stopbits=serial_mod.STOPBITS_ONE,
                    timeout=1.0,
                    write_timeout=1.0,
                )
                self._serial.reset_input_buffer()
                self._connected = True
                # Read-only handshake (no physical Z motion on connect)
                self._send_command("IDN", expect_reply=True)
                moving, at_origin = self._query_status_hardware()
                if moving:
                    raise HardwareError(f"SC-210 on {self.config.port} is currently moving.")
                # Configure default speed table #9 (init=700 um/s, max=1000 um/s, acc/dec=30ms)
                self._send_command("WTB1/9/2800/4000/3/3", expect_reply=True)
                self._set_needle_retracted(at_origin or True)
            except HardwareError:
                self._close_serial_quietly()
                self._connected = False
                raise
            except Exception as exc:
                self._close_serial_quietly()
                self._connected = False
                raise HardwareError(
                    f"Failed to connect to SC-210 dispenser on {self.config.port}: {exc}"
                ) from exc

    def disconnect(self) -> None:
        with self._lock:
            if not self._connected:
                return
            try:
                if not self._needle_retracted:
                    self._retract_safe()
                if not self.config.simulation and self._serial is not None:
                    self._close_serial_quietly()
            finally:
                self._connected = False

    def retract_needle(self, stop_event: threading.Event | None = None) -> None:
        with self._lock:
            self._require_connected()
        self._check_stop(stop_event)

        if self.config.simulation:
            if not self.needle_retracted:
                travel_s = (
                    self.config.default_drop_um / self._SIM_TRAVEL_SPEED_UM_PER_S
                ) * self._sim_time_scale
                self._interruptible_sleep(travel_s, stop_event)
            self._set_needle_retracted(True)
            return

        moving, at_origin = self._query_status_hardware()
        if not moving and at_origin:
            self._set_needle_retracted(True)
            return
        self._send_command("ORG1/1/0/9/8/0", expect_reply=True, timeout_s=30.0)
        self._wait_hardware_ready(stop_event)
        self._set_needle_retracted(True)

    def dispense_once(
        self,
        drop_um: float | None = None,
        dwell_ms: int | None = None,
        drops: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        if not self.config.enabled:
            raise HardwareError("DispenserSC210 is disabled in configuration.")

        with self._lock:
            self._require_connected()
        self._check_stop(stop_event)

        drop_val = float(self.config.default_drop_um if drop_um is None else drop_um)
        dwell_val = int(self.config.default_dwell_ms if dwell_ms is None else dwell_ms)
        drops_val = int(self.config.default_drops if drops is None else drops)

        if not math.isfinite(drop_val) or drop_val <= 0.0:
            raise ValueError(f"drop_um must be a positive finite number, got {drop_val}")
        if dwell_val < 0:
            raise ValueError(f"dwell_ms must be non-negative, got {dwell_val}")
        if drops_val < 1:
            raise ValueError(f"drops must be >= 1, got {drops_val}")

        pulses = max(1, int(round(drop_val / self._UM_PER_PULSE)))
        travel_s = (drop_val / self._SIM_TRAVEL_SPEED_UM_PER_S) * self._sim_time_scale
        dwell_s = (dwell_val / 1000.0) * self._sim_time_scale

        try:
            for _ in range(drops_val):
                self._check_stop(stop_event)
                self._set_needle_retracted(False)

                if self.config.simulation:
                    self._interruptible_sleep(travel_s, stop_event)
                    self._interruptible_sleep(dwell_s, stop_event)
                    if self._sim_world is not None:
                        x_um, y_um = self._sim_world.get_stage_position()
                        self._sim_world.add_dispensed_droplet(x_um, y_um)
                    self._interruptible_sleep(travel_s, stop_event)
                else:
                    # Verified Kohzu SC-210 single round-trip oscillation (drop -> dwell -> retract)
                    osc_cmd = f"OSC1/2/0/9/1/{pulses}/2/{dwell_val}/0/0/0"
                    self._send_command(osc_cmd, expect_reply=True, timeout_s=30.0)
                    self._wait_hardware_ready(stop_event)

                self._set_needle_retracted(True)
        finally:
            if not self._needle_retracted:
                self._retract_safe()

    def reset_stop(self) -> None:
        """Clear latched emergency-stop state after operator recovery."""
        self._stop_flag.clear()

    def stop(self, emergency: bool = False) -> None:
        self._stop_flag.set()
        if self.config.simulation:
            return
        with self._io_lock:
            if self._serial is None or not self._connected:
                return
            cmd = "STP0/1" if emergency else "STP0/0"
            try:
                self._write_raw(cmd)
                self._drain_serial_reply_quietly()
            except Exception:
                pass

    def _require_connected(self) -> None:
        if not self._connected:
            raise HardwareError("DispenserSC210 is not connected.")

    def _set_needle_retracted(self, retracted: bool) -> None:
        with self._lock:
            self._needle_retracted = bool(retracted)
            if self._sim_world is not None:
                self._sim_world.needle_retracted = bool(retracted)

    def _check_stop(self, stop_event: threading.Event | None) -> None:
        if self._stop_flag.is_set() or (stop_event is not None and stop_event.is_set()):
            self.stop(emergency=True)
            raise EmergencyStopError("DispenserSC210 operation aborted by emergency stop.")

    def _interruptible_sleep(
        self,
        duration_s: float,
        stop_event: threading.Event | None,
    ) -> None:
        if duration_s <= 0.0:
            self._check_stop(stop_event)
            return
        deadline = time.monotonic() + duration_s
        while True:
            self._check_stop(stop_event)
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            time.sleep(min(self._POLL_SLICE_S, remaining))

    def _retract_safe(self) -> bool:
        if self.config.simulation:
            self._set_needle_retracted(True)
            return True
        retracted = False
        if self._serial is not None and self._connected:
            retracted = self._retract_hardware_safe()
        self._set_needle_retracted(retracted)
        return retracted

    def _retract_hardware_safe(self) -> bool:
        try:
            self._send_command("ORG1/1/0/9/8/0", expect_reply=True, timeout_s=15.0)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                moving, at_origin = self._query_status_hardware()
                if not moving and at_origin:
                    return True
                time.sleep(self._POLL_SLICE_S)
        except Exception:
            return False
        return False

    def _write_raw(self, command: str) -> None:
        if self._serial is None:
            raise HardwareError("Serial port is not open.")
        payload = _STX + command.strip().encode("ascii") + _CRLF
        self._serial.write(payload)
        self._serial.flush()

    def _send_command(self, command: str, expect_reply: bool = True, timeout_s: float = 2.0) -> str:
        with self._io_lock:
            if self._serial is None:
                raise HardwareError("Serial port is not open.")
            try:
                if expect_reply and hasattr(self._serial, "reset_input_buffer"):
                    self._serial.reset_input_buffer()
                self._write_raw(command)
                if not expect_reply:
                    return ""
                deadline = time.monotonic() + max(0.2, timeout_s)
                buf = bytearray()
                while time.monotonic() < deadline:
                    chunk = self._serial.readline()
                    if chunk:
                        buf.extend(chunk)
                        if b"\n" in buf:
                            break
                reply = bytes(buf).decode("ascii", errors="replace").strip("\r\n\x02\x03 ")
                if not reply:
                    raise HardwareError(f"SC-210 timed out waiting for reply to '{command}'.")
                parts = [p.strip() for p in reply.split("\t") if p != ""]
                if parts and parts[0] == "E":
                    raise HardwareError(f"SC-210 rejected command '{command}': {reply}")
                return reply
            except HardwareError:
                raise
            except Exception as exc:
                raise HardwareError(f"SC-210 serial I/O failed for '{command}': {exc}") from exc

    def _query_status_hardware(self) -> tuple[bool, bool]:
        """Return (is_moving, is_at_origin) via Kohzu STR1/1."""
        reply = self._send_command("STR1/1", expect_reply=True, timeout_s=2.0)
        parts = [p.strip() for p in reply.split("\t") if p != ""]
        # Format: C\tSTR1\t<axis>\t<moving>\t...\t<org>...
        payload = parts[2:] if len(parts) > 2 else []
        moving = len(payload) >= 2 and payload[1] != "0"
        at_origin = len(payload) >= 4 and payload[3] != "0"
        return (moving, at_origin)

    def _wait_hardware_ready(self, stop_event: threading.Event | None) -> None:
        while True:
            self._check_stop(stop_event)
            moving, _ = self._query_status_hardware()
            if not moving:
                return
            time.sleep(0.02)

    def _drain_serial_reply_quietly(self) -> None:
        if self._serial is None:
            return
        try:
            if hasattr(self._serial, "readline"):
                self._serial.readline()
            if hasattr(self._serial, "reset_input_buffer"):
                self._serial.reset_input_buffer()
        except Exception:
            pass

    def _close_serial_quietly(self) -> None:
        with self._io_lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:
                    pass
                self._serial = None
