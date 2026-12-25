from __future__ import annotations

import importlib
import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Any

from src.config import DispenserConfig
from src.models import EmergencyStopError, HardwareError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.sim_world import VirtualSampleWorld

_STX = b"\x02"
_CRLF = b"\r\n"


class DispenserSC210:
    """Thread-safe driver for the Kohzu SC-210 vertical dispenser controller (STX/CRLF tab protocol)."""

    _UM_PER_PULSE: float = 0.25  # Verified Kohzu SC-210 Z-stage resolution: 4 pulses/um
    _Z_MIN_UM: float = -15000.0
    _Z_MAX_UM: float = 15000.0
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

        # Lock ordering invariant: _motion_lock -> _lock -> _io_lock.
        # stop() acquires ONLY _io_lock so emergency stop can preempt immediately.
        self._motion_lock: threading.RLock = threading.RLock()
        self._lock: threading.RLock = threading.RLock()
        self._io_lock: threading.RLock = threading.RLock()
        self._stop_flag: threading.Event = threading.Event()

        self._connected: bool = False
        self._serial: Any = None
        self._needle_retracted: bool = True
        self._z_pulses: int = 0
        self._z_um: float = 0.0
        self._last_status_reply: str = ""
        self._last_sensors: dict[str, Any] = {
            "moving": False,
            "norg": False,
            "org": False,
            "cw_limit": False,
            "ccw_limit": False,
            "sw_limit": False,
            "err_code": "0",
        }

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def needle_retracted(self) -> bool:
        with self._lock:
            return self._needle_retracted

    @staticmethod
    def _is_retracted_state(at_origin: bool, z_pulses: int) -> bool:
        """SC-210 mode-8 (RSY1/9=8) zeroes RDP1/1 at retracted origin even when STR1/1 ORG bit is 0."""
        return bool(at_origin or z_pulses == 0)

    def _pulses_to_um(self, pulses: int) -> float:
        return round(int(pulses) * self._UM_PER_PULSE, 4)

    def _um_to_pulses(self, um: float) -> int:
        return int(round(float(um) / self._UM_PER_PULSE))

    def connect(self) -> None:
        with self._motion_lock, self._lock:
            if self._connected:
                return
            self._stop_flag.clear()
            if self.config.simulation:
                self._connected = True
                self._z_pulses = 0
                self._z_um = 0.0
                self._last_sensors = {
                    "moving": False,
                    "norg": False,
                    "org": True,
                    "cw_limit": False,
                    "ccw_limit": False,
                    "sw_limit": False,
                    "err_code": "0",
                }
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
                idn_reply = self._send_command("IDN", expect_reply=True)
                status = self._query_status_details_hardware(raise_on_err_code=False)
                z_pulses = self._query_position_hardware()
                self._z_pulses = z_pulses
                self._z_um = self._pulses_to_um(z_pulses)
                retracted = self._is_retracted_state(bool(status["org"]), z_pulses)
                logger.info(
                    "SC-210 connect IDN=%r STR1/1=%r RDP1/1=%d (moving=%s, org=%s, err=%s, retracted=%s)",
                    idn_reply,
                    self._last_status_reply,
                    z_pulses,
                    status["moving"],
                    status["org"],
                    status["err_code"],
                    retracted,
                )
                if status["moving"]:
                    raise HardwareError(f"SC-210 on {self.config.port} is currently moving.")
                # Configure default speed table #9 (init=700 um/s, max=1000 um/s, acc/dec=30ms)
                self._send_command("WTB1/9/2800/4000/3/3", expect_reply=True)
                self._set_needle_retracted(retracted)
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
        with self._motion_lock, self._lock:
            if not self._connected:
                return
            try:
                if not self._needle_retracted and not self._stop_flag.is_set():
                    self._retract_safe()
                if not self.config.simulation and self._serial is not None:
                    self._close_serial_quietly()
            finally:
                self._connected = False

    def get_position_um(self, stop_event: threading.Event | None = None) -> float:
        with self._motion_lock:
            with self._lock:
                self._require_connected()
                if self.config.simulation:
                    return self._z_um
            z_pulses = self._query_position_hardware(stop_event=stop_event)
            with self._lock:
                self._z_pulses = z_pulses
                self._z_um = self._pulses_to_um(z_pulses)
                return self._z_um

    def get_status(self, stop_event: threading.Event | None = None) -> dict[str, Any]:
        """Read current Z position, Kohzu STR1/1 sensor flags, and needle interlock state."""
        with self._motion_lock:
            with self._lock:
                self._require_connected()
                if self.config.simulation:
                    return {
                        "z_um": self._z_um,
                        "z_pulses": self._z_pulses,
                        "moving": False,
                        "norg": False,
                        "org": self._z_pulses == 0,
                        "cw_limit": False,
                        "ccw_limit": False,
                        "sw_limit": False,
                        "err_code": "0",
                        "needle_retracted": self._needle_retracted,
                        "raw_status": "SIM",
                        "um_per_pulse": self._UM_PER_PULSE,
                    }
            sensors = self._query_status_details_hardware(stop_event=stop_event, raise_on_err_code=False)
            z_pulses = self._query_position_hardware(stop_event=stop_event)
            z_um = self._pulses_to_um(z_pulses)
            retracted = (not bool(sensors["moving"])) and self._is_retracted_state(bool(sensors["org"]), z_pulses)
            with self._lock:
                self._z_pulses = z_pulses
                self._z_um = z_um
                self._last_sensors = dict(sensors)
                self._set_needle_retracted(retracted)
                return {
                    "z_um": z_um,
                    "z_pulses": z_pulses,
                    "moving": bool(sensors["moving"]),
                    "norg": bool(sensors["norg"]),
                    "org": bool(sensors["org"]),
                    "cw_limit": bool(sensors["cw_limit"]),
                    "ccw_limit": bool(sensors["ccw_limit"]),
                    "sw_limit": bool(sensors["sw_limit"]),
                    "err_code": str(sensors["err_code"]),
                    "needle_retracted": self._needle_retracted,
                    "raw_status": self._last_status_reply,
                    "um_per_pulse": self._UM_PER_PULSE,
                }

    def _check_z_soft_limits(self, target_um: float) -> None:
        if not (self._Z_MIN_UM <= target_um <= self._Z_MAX_UM):
            raise HardwareError(
                f"SC-210 Z target {target_um:.2f} um exceeds soft limits "
                f"[{self._Z_MIN_UM:.0f}, {self._Z_MAX_UM:.0f}] um."
            )

    def move_rel_um(
        self,
        dz_um: float,
        stop_event: threading.Event | None = None,
    ) -> float:
        """Move Z axis relative by dz_um (+ = down/dispense direction, - = up/retract direction)."""
        if not math.isfinite(float(dz_um)):
            raise ValueError(f"dz_um must be finite, got {dz_um}")
        pulses = self._um_to_pulses(float(dz_um))
        with self._motion_lock:
            with self._lock:
                self._require_connected()
                cur_um_sim = self._z_um
            self._check_stop(stop_event)
            if pulses == 0:
                return self.get_position_um(stop_event=stop_event)

            if self.config.simulation:
                self._check_z_soft_limits(cur_um_sim + float(dz_um))
                self._set_needle_retracted(False)
                travel_s = (abs(float(dz_um)) / self._SIM_TRAVEL_SPEED_UM_PER_S) * self._sim_time_scale
                self._interruptible_sleep(travel_s, stop_event)
                with self._lock:
                    self._z_pulses += pulses
                    self._z_um = self._pulses_to_um(self._z_pulses)
                    self._last_sensors["org"] = self._z_pulses == 0
                    self._set_needle_retracted(self._z_pulses == 0)
                    return self._z_um

            cur_pulses = self._query_position_hardware(stop_event=stop_event)
            self._check_z_soft_limits(self._pulses_to_um(cur_pulses + pulses))
            self._set_needle_retracted(False)
            # Verified Kohzu SC-210 relative move syntax: RPS1/2/0/9/<signed_pulses>/0/0/0
            cmd = f"RPS1/2/0/9/{pulses}/0/0/0"
            reply = self._send_command(cmd, expect_reply=True, timeout_s=30.0, stop_event=stop_event)
            logger.info("SC-210 move_rel_um(%+.2f um / %+d pulses) reply=%r", dz_um, pulses, reply)
            at_origin = self._wait_hardware_ready(stop_event)
            z_pulses = self._query_position_hardware(stop_event=stop_event)
            z_um = self._pulses_to_um(z_pulses)
            with self._lock:
                self._z_pulses = z_pulses
                self._z_um = z_um
                self._set_needle_retracted(self._is_retracted_state(at_origin, z_pulses))
                return z_um

    def move_abs_um(
        self,
        z_um: float,
        stop_event: threading.Event | None = None,
    ) -> float:
        """Move Z axis to absolute position z_um (0.0 um = retracted reference)."""
        if not math.isfinite(float(z_um)):
            raise ValueError(f"z_um must be finite, got {z_um}")
        target_pulses = self._um_to_pulses(float(z_um))
        with self._motion_lock:
            with self._lock:
                self._require_connected()
                cur_pulses = self._z_pulses
            self._check_stop(stop_event)
            self._check_z_soft_limits(self._pulses_to_um(target_pulses))

            if self.config.simulation:
                delta_um = abs(self._pulses_to_um(target_pulses - cur_pulses))
                if delta_um > 0.0:
                    self._set_needle_retracted(False)
                    travel_s = (delta_um / self._SIM_TRAVEL_SPEED_UM_PER_S) * self._sim_time_scale
                    self._interruptible_sleep(travel_s, stop_event)
                with self._lock:
                    self._z_pulses = target_pulses
                    self._z_um = self._pulses_to_um(target_pulses)
                    self._last_sensors["org"] = target_pulses == 0
                    self._set_needle_retracted(target_pulses == 0)
                    return self._z_um

            self._set_needle_retracted(False)
            # Verified Kohzu SC-210 absolute move syntax: APS1/2/0/9/<target_pulses>/0/0/0
            cmd = f"APS1/2/0/9/{target_pulses}/0/0/0"
            reply = self._send_command(cmd, expect_reply=True, timeout_s=30.0, stop_event=stop_event)
            logger.info("SC-210 move_abs_um(%.2f um / %d pulses) reply=%r", z_um, target_pulses, reply)
            at_origin = self._wait_hardware_ready(stop_event)
            z_pulses = self._query_position_hardware(stop_event=stop_event)
            actual_um = self._pulses_to_um(z_pulses)
            with self._lock:
                self._z_pulses = z_pulses
                self._z_um = actual_um
                self._set_needle_retracted(self._is_retracted_state(at_origin, z_pulses))
                return actual_um

    def set_zero_position(self, stop_event: threading.Event | None = None) -> float:
        """Set current Z position counter to 0 (WRP1/0) without physical motion."""
        with self._motion_lock:
            with self._lock:
                self._require_connected()
            self._check_stop(stop_event)

            if self.config.simulation:
                with self._lock:
                    self._z_pulses = 0
                    self._z_um = 0.0
                    self._last_sensors["org"] = True
                    self._set_needle_retracted(True)
                    return 0.0

            pre_sensors = self._query_status_details_hardware(stop_event=stop_event, raise_on_err_code=False)
            if pre_sensors["moving"]:
                raise HardwareError("SC-210 is currently moving; cannot execute WRP1/0 (set_zero_position).")
            reply = self._send_command("WRP1/0", expect_reply=True, timeout_s=2.0, stop_event=stop_event)
            logger.info("SC-210 set_zero_position WRP1/0 reply=%r", reply)
            sensors = self._query_status_details_hardware(stop_event=stop_event, raise_on_err_code=False)
            z_pulses = self._query_position_hardware(stop_event=stop_event)
            z_um = self._pulses_to_um(z_pulses)
            with self._lock:
                self._z_pulses = z_pulses
                self._z_um = z_um
                self._set_needle_retracted((not bool(sensors["moving"])) and self._is_retracted_state(bool(sensors["org"]), z_pulses))
                return z_um

    def retract_needle(self, stop_event: threading.Event | None = None, force: bool = False) -> None:
        with self._motion_lock:
            with self._lock:
                self._require_connected()
            self._check_stop(stop_event)

            if self.config.simulation:
                if force or not self.needle_retracted or self._z_pulses != 0:
                    travel_um = abs(self._z_um) if self._z_um != 0.0 else self.config.default_drop_um
                    travel_s = (travel_um / self._SIM_TRAVEL_SPEED_UM_PER_S) * self._sim_time_scale
                    self._interruptible_sleep(travel_s, stop_event)
                with self._lock:
                    self._z_pulses = 0
                    self._z_um = 0.0
                    self._last_sensors["org"] = True
                self._set_needle_retracted(True)
                return

            moving, at_origin = self._query_status_hardware(stop_event=stop_event)
            z_pulses = self._query_position_hardware(stop_event=stop_event)
            with self._lock:
                self._z_pulses = z_pulses
                self._z_um = self._pulses_to_um(z_pulses)
            logger.info(
                "SC-210 retract pre-check STR1/1=%r RDP1/1=%d (moving=%s, at_origin=%s, force=%s)",
                self._last_status_reply,
                z_pulses,
                moving,
                at_origin,
                force,
            )
            if (not force) and (not moving) and self._is_retracted_state(at_origin, z_pulses):
                self._set_needle_retracted(True)
                return
            org_reply = self._send_command(
                "ORG1/1/0/9/8/0", expect_reply=True, timeout_s=30.0, stop_event=stop_event
            )
            logger.info("SC-210 retract ORG1/1/0/9/8/0 reply=%r", org_reply)
            at_origin_after = self._wait_hardware_ready(stop_event)
            z_pulses_after = self._query_position_hardware(stop_event=stop_event)
            with self._lock:
                self._z_pulses = z_pulses_after
                self._z_um = self._pulses_to_um(z_pulses_after)
            if not self._is_retracted_state(at_origin_after, z_pulses_after):
                self._set_needle_retracted(False)
                raise HardwareError(
                    "SC-210 retract completed without confirming origin or Z=0 "
                    f"(last STR1/1={self._last_status_reply!r}, RDP1/1={z_pulses_after})."
                )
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

        with self._motion_lock:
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
                        with self._lock:
                            self._z_pulses = 0
                            self._z_um = 0.0
                            self._last_sensors["org"] = True
                    else:
                        # Verified Kohzu SC-210 single round-trip oscillation (drop -> dwell -> retract)
                        osc_cmd = f"OSC1/2/0/9/1/{pulses}/2/{dwell_val}/0/0/0"
                        osc_reply = self._send_command(
                            osc_cmd, expect_reply=True, timeout_s=30.0, stop_event=stop_event
                        )
                        logger.info("SC-210 dispense %s reply=%r", osc_cmd, osc_reply)
                        at_origin_after = self._wait_hardware_ready(stop_event)
                        z_pulses_after = self._query_position_hardware(stop_event=stop_event)
                        with self._lock:
                            self._z_pulses = z_pulses_after
                            self._z_um = self._pulses_to_um(z_pulses_after)
                        if not self._is_retracted_state(at_origin_after, z_pulses_after):
                            raise HardwareError(
                                "SC-210 dispense finished without needle returning to origin or Z=0 "
                                f"(last STR1/1={self._last_status_reply!r}, RDP1/1={z_pulses_after})."
                            )

                    self._set_needle_retracted(True)
            finally:
                stop_active = self._stop_flag.is_set() or (stop_event is not None and stop_event.is_set())
                if not self.needle_retracted and not stop_active:
                    self._retract_safe()

    def reset_stop(self) -> None:
        """Clear latched emergency-stop state after operator recovery."""
        self._stop_flag.clear()

    def _send_stop_raw(self, emergency: bool = True) -> None:
        """Send SC-210 stop command without latching permanent E-STOP flag."""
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

    def stop(self, emergency: bool = False) -> None:
        self._stop_flag.set()
        self._send_stop_raw(emergency=emergency)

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
            with self._lock:
                self._z_pulses = 0
                self._z_um = 0.0
                self._last_sensors["org"] = True
            self._set_needle_retracted(True)
            return True
        retracted = False
        if self._serial is not None and self._connected:
            retracted = self._retract_hardware_safe()
        self._set_needle_retracted(retracted)
        return retracted

    def _retract_hardware_safe(self) -> bool:
        try:
            org_reply = self._send_command("ORG1/1/0/9/8/0", expect_reply=True, timeout_s=15.0)
            logger.info("SC-210 safe retract ORG1/1/0/9/8/0 reply=%r", org_reply)
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                moving, at_origin = self._query_status_hardware()
                if not moving:
                    z_pulses = self._query_position_hardware()
                    with self._lock:
                        self._z_pulses = z_pulses
                        self._z_um = self._pulses_to_um(z_pulses)
                    if self._is_retracted_state(at_origin, z_pulses):
                        return True
                    return False
                time.sleep(0.02)
        except Exception:
            return False
        return False

    def _write_raw(self, command: str) -> None:
        if self._serial is None:
            raise HardwareError("Serial port is not open.")
        payload = _STX + command.strip().encode("ascii") + _CRLF
        self._serial.write(payload)
        self._serial.flush()

    def _send_command(
        self,
        command: str,
        expect_reply: bool = True,
        timeout_s: float = 2.0,
        stop_event: threading.Event | None = None,
    ) -> str:
        with self._io_lock:
            if self._serial is None:
                raise HardwareError("Serial port is not open.")
            try:
                if expect_reply and hasattr(self._serial, "reset_input_buffer"):
                    self._serial.reset_input_buffer()
                self._write_raw(command)
                if not expect_reply:
                    return ""
            except (HardwareError, EmergencyStopError):
                raise
            except Exception as exc:
                raise HardwareError(f"SC-210 serial I/O failed for '{command}': {exc}") from exc

        deadline = time.monotonic() + max(0.2, timeout_s)
        buf = bytearray()
        complete_line = False
        try:
            while time.monotonic() < deadline:
                if self._stop_flag.is_set():
                    raise EmergencyStopError("DispenserSC210 operation aborted by emergency stop.")
                if stop_event is not None and stop_event.is_set():
                    self.stop(emergency=True)
                    raise EmergencyStopError("DispenserSC210 operation aborted by emergency stop.")

                with self._io_lock:
                    if self._serial is None:
                        raise HardwareError("Serial port is not open.")
                    waiting = getattr(self._serial, "in_waiting", None)
                    if isinstance(waiting, int):
                        chunk = self._serial.read(waiting) if waiting > 0 else b""
                    else:
                        chunk = self._serial.readline()

                if chunk:
                    buf.extend(chunk)
                    nl_idx = buf.find(b"\n")
                    if nl_idx >= 0:
                        buf = buf[: nl_idx + 1]
                        complete_line = True
                        break
                else:
                    time.sleep(0.005)
        except (HardwareError, EmergencyStopError):
            raise
        except Exception as exc:
            raise HardwareError(f"SC-210 serial I/O failed for '{command}': {exc}") from exc

        if not buf or not complete_line:
            raise HardwareError(f"SC-210 timed out waiting for reply to '{command}'.")
        reply = bytes(buf).decode("ascii", errors="replace").strip("\r\n\x02\x03 ")
        if not reply:
            raise HardwareError(f"SC-210 returned empty reply to '{command}'.")
        parts = [p.strip() for p in reply.split("\t")]
        if parts and parts[0] == "E":
            raise HardwareError(f"SC-210 rejected command '{command}': {reply}")
        if parts and parts[0] == "W":
            logger.info("SC-210 warning for '%s': %s", command, reply)
        return reply

    def _query_status_details_hardware(
        self,
        stop_event: threading.Event | None = None,
        raise_on_err_code: bool = True,
    ) -> dict[str, Any]:
        """Query Kohzu STR1/1 -> C\\tSTR1\\t1\\t<move>\\t<norg>\\t<org>\\t<cwlm>\\t<ccwl>\\t<swng>\\t<err>."""
        reply = self._send_command("STR1/1", expect_reply=True, timeout_s=2.0, stop_event=stop_event)
        self._last_status_reply = reply
        parts = [p.strip() for p in reply.split("\t")]
        if len(parts) < 6 or parts[0].upper() != "C" or parts[3] == "" or parts[5] == "":
            raise HardwareError(f"Unexpected SC-210 STR1/1 status response: {reply!r}")
        err_code = parts[9] if len(parts) >= 10 else "0"
        sensors = {
            "moving": parts[3] != "0",
            "norg": parts[4] != "0" if len(parts) > 4 else False,
            "org": parts[5] != "0",
            "cw_limit": parts[6] != "0" if len(parts) > 6 else False,
            "ccw_limit": parts[7] != "0" if len(parts) > 7 else False,
            "sw_limit": parts[8] != "0" if len(parts) > 8 else False,
            "err_code": err_code or "0",
            "raw_reply": reply,
        }
        with self._lock:
            self._last_sensors = dict(sensors)
        if err_code not in ("0", ""):
            if raise_on_err_code:
                raise HardwareError(f"SC-210 controller error code {err_code} (STR1/1={reply!r})")
            logger.warning("SC-210 controller error code %s reported (STR1/1=%r)", err_code, reply)
        return sensors

    def _query_status_hardware(self, stop_event: threading.Event | None = None) -> tuple[bool, bool]:
        """Return (is_moving, is_at_origin) via Kohzu STR1/1."""
        sensors = self._query_status_details_hardware(stop_event=stop_event)
        return (bool(sensors["moving"]), bool(sensors["org"]))

    def _query_position_hardware(self, stop_event: threading.Event | None = None) -> int:
        """Return current axis-1 pulse counter via Kohzu RDP1/1 (supports 3- or 4-field replies)."""
        reply = self._send_command("RDP1/1", expect_reply=True, timeout_s=2.0, stop_event=stop_event)
        parts = [p.strip() for p in reply.split("\t")]
        if len(parts) < 3 or parts[0].upper() != "C" or not parts[1].upper().startswith("RDP"):
            raise HardwareError(f"Unexpected SC-210 RDP1/1 position response: {reply!r}")
        tail = [p for p in parts[2:] if p != ""]
        if not tail:
            raise HardwareError(f"Missing pulse value in SC-210 RDP1/1 response: {reply!r}")
        try:
            return int(tail[-1])
        except ValueError as exc:
            raise HardwareError(f"Could not parse SC-210 RDP1/1 pulses from {reply!r}") from exc

    def _wait_hardware_ready(
        self,
        stop_event: threading.Event | None,
        max_wait_s: float = 60.0,
    ) -> bool:
        deadline = time.monotonic() + max(1.0, float(max_wait_s))
        prev_reply: str | None = None
        try:
            while True:
                self._check_stop(stop_event)
                if time.monotonic() >= deadline:
                    raise HardwareError(
                        f"SC-210 motion wait timed out after {max_wait_s:.1f} s "
                        f"(last STR1/1={self._last_status_reply!r})."
                    )
                moving, at_origin = self._query_status_hardware(stop_event=stop_event)
                cur_reply = self._last_status_reply
                if cur_reply != prev_reply:
                    logger.info(
                        "SC-210 wait STR1/1=%r (moving=%s, at_origin=%s)",
                        cur_reply,
                        moving,
                        at_origin,
                    )
                    prev_reply = cur_reply
                if not moving:
                    return at_origin
                time.sleep(0.02)
        except HardwareError:
            self._send_stop_raw(emergency=True)
            raise

    def _drain_serial_reply_quietly(self) -> None:
        if self._serial is None:
            return
        try:
            waiting = getattr(self._serial, "in_waiting", 0)
            if isinstance(waiting, int) and waiting > 0 and hasattr(self._serial, "read"):
                self._serial.read(waiting)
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
