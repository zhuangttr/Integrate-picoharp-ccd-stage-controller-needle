from __future__ import annotations

import importlib
import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

from src.config import StageConfig
from src.models import EmergencyStopError, HardwareError, SafetyInterlockError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.sim_world import VirtualSampleWorld


class StageFC401:
    """Thread-safe driver for the Sigma Koki FC-401 two-axis XY stage."""

    _SIM_SPEED_UM_PER_S: float = 5000.0
    _POLL_SLICE_S: float = 0.002

    def __init__(
        self,
        config: StageConfig,
        sim_world: VirtualSampleWorld | None = None,
        sim_time_scale: float = 0.01,
    ) -> None:
        self.config: StageConfig = config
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
        self._x_um: float = 0.0
        self._y_um: float = 0.0
        self._needle_interlock: Callable[[], bool] | None = None
        self._last_tx_cmd: str = ""
        self._tx_history: list[str] = []
        self._last_io_mono: float = 0.0

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def set_needle_interlock(self, checker: Callable[[], bool] | None) -> None:
        """Register a callable returning True when the dispenser needle is safely retracted."""
        with self._lock:
            self._needle_interlock = checker

    def connect(self) -> None:
        with self._motion_lock, self._lock:
            if self._connected:
                return
            self._stop_flag.clear()
            if self.config.simulation:
                if self._sim_world is not None:
                    x_um, y_um = self._sim_world.get_stage_position()
                    self._x_um = self._quantize_um(x_um)
                    self._y_um = self._quantize_um(y_um)
                    self._sim_world.set_stage_position(self._x_um, self._y_um)
                else:
                    self._x_um = 0.0
                    self._y_um = 0.0
                self._connected = True
                return

            try:
                serial_mod = importlib.import_module("serial")
            except ImportError as exc:
                raise HardwareError(
                    "pyserial is required for non-simulation StageFC401 operation."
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
                    rtscts=False,
                )
                self._serial.reset_input_buffer()
                time.sleep(0.20)
                self._connected = True
                self._last_io_mono = 0.0
                # 接続直後・LOCAL→REMOTE切替直後の残留コマンドエラー(1)を1回空読みでクリアする
                # ハードリミット 'L' 状態でも接続は維持し、解除方向へのジョグ脱出を可能にする
                self._warmup_clear_stale_error(allow_limit=True)
                self._x_um, self._y_um = self._query_position_hardware(allow_limit=True)
            except HardwareError:
                self._close_serial_quietly()
                self._connected = False
                raise
            except Exception as exc:
                self._close_serial_quietly()
                self._connected = False
                raise HardwareError(
                    f"Failed to connect to FC-401 stage on {self.config.port}: {exc}"
                ) from exc

    def disconnect(self) -> None:
        with self._motion_lock, self._lock:
            if not self._connected:
                return
            try:
                if not self.config.simulation and self._serial is not None:
                    self._close_serial_quietly()
            finally:
                self._connected = False

    def get_position_um(self) -> tuple[float, float]:
        with self._motion_lock, self._lock:
            self._require_connected()
            if self.config.simulation:
                return (self._x_um, self._y_um)
            self._x_um, self._y_um = self._query_position_hardware(allow_limit=True)
            return (self._x_um, self._y_um)

    def move_abs_um(
        self,
        x_um: float,
        y_um: float,
        wait: bool = True,
        stop_event: threading.Event | None = None,
    ) -> tuple[float, float]:
        req_x = float(x_um)
        req_y = float(y_um)
        target_x = self._quantize_um_in_bounds(req_x, self.config.x_min_um, self.config.x_max_um)
        target_y = self._quantize_um_in_bounds(req_y, self.config.y_min_um, self.config.y_max_um)

        with self._motion_lock:
            with self._lock:
                self._require_connected()
                self._check_soft_limits(target_x, target_y)
                self._check_interlock()
                self._check_stop(stop_event)
                cur_x, cur_y = self._x_um, self._y_um

            backlash = float(self.config.backlash_um)
            if backlash > 0.0:
                need_x = target_x < cur_x
                need_y = target_y < cur_y
                if need_x or need_y:
                    pre_x = (
                        self._quantize_um(max(self.config.x_min_um, target_x - backlash))
                        if need_x
                        else target_x
                    )
                    pre_y = (
                        self._quantize_um(max(self.config.y_min_um, target_y - backlash))
                        if need_y
                        else target_y
                    )
                    if pre_x != cur_x or pre_y != cur_y:
                        self._execute_single_move_abs(pre_x, pre_y, wait=True, stop_event=stop_event)
                    self._check_stop(stop_event)

            return self._execute_single_move_abs(target_x, target_y, wait=wait, stop_event=stop_event)

    def move_rel_um(
        self,
        dx_um: float,
        dy_um: float,
        wait: bool = True,
        stop_event: threading.Event | None = None,
    ) -> tuple[float, float]:
        with self._motion_lock:
            self._check_stop(stop_event)
            cur_x, cur_y = self.get_position_um()
            return self.move_abs_um(
                cur_x + float(dx_um),
                cur_y + float(dy_um),
                wait=wait,
                stop_event=stop_event,
            )

    def home(self, stop_event: threading.Event | None = None) -> tuple[float, float]:
        with self._motion_lock:
            with self._lock:
                self._require_connected()
                self._check_interlock()
                self._check_stop(stop_event)

            if self.config.simulation:
                return self._execute_single_move_abs(0.0, 0.0, wait=True, stop_event=stop_event)

            # リミット/停止状態('3','C','L')や残留コマンドエラー('1')からでも原点復帰を開始できるようにする
            self._wait_hardware_ready(stop_event, clear_stale_cmd_err=True, allow_limit=True)
            self._send_command("h:", expect_reply=False, stop_event=stop_event)
            go_delay_s = max(self.config.command_delay_ms, self.config.move_go_delay_ms, 500) / 1000.0
            try:
                self._interruptible_sleep(go_delay_s, stop_event)
                # 原点復帰動作中はリミット/原点センサ('L','C','3')を通過するのが正常のため allow_limit=True で完了待ち
                self._wait_hardware_ready(
                    stop_event,
                    allow_limit=True,
                    max_wait_s=180.0,
                    stop_on_error=True,
                )
                self._interruptible_sleep(self.config.settle_ms / 1000.0, stop_event)
                with self._lock:
                    self._x_um, self._y_um = self._query_position_hardware(stop_event=stop_event, allow_limit=True)
                    return (self._x_um, self._y_um)
            except HardwareError:
                self._send_stop_raw()
                raise

    def reset_stop(self) -> None:
        """Clear latched emergency-stop state after operator recovery."""
        self._stop_flag.clear()

    def _send_stop_raw(self) -> None:
        """Send FC-401 stop ('l:') without latching permanent E-STOP flag."""
        if self.config.simulation:
            return
        with self._io_lock:
            if self._serial is None or not self._connected:
                return
            try:
                self._write_raw("l:")
                # FC-401 l: returns no reply — drain only already-buffered bytes, never block on readline()
                self._drain_serial_reply_quietly()
            except Exception:
                pass
            finally:
                self._last_io_mono = time.monotonic()

    def stop(self, emergency: bool = False) -> None:
        _ = emergency
        self._stop_flag.set()
        self._send_stop_raw()

    def _require_connected(self) -> None:
        if not self._connected:
            raise HardwareError("StageFC401 is not connected.")

    def _check_interlock(self) -> None:
        checker = self._needle_interlock
        if checker is not None and not checker():
            raise SafetyInterlockError(
                "XY stage motion blocked: dispenser needle is not retracted."
            )

    def _check_soft_limits(self, x_um: float, y_um: float) -> None:
        if not (math.isfinite(x_um) and math.isfinite(y_um)):
            raise HardwareError(f"Non-finite stage target coordinates: ({x_um}, {y_um}).")
        if not (self.config.x_min_um <= x_um <= self.config.x_max_um):
            px = self._um_to_pulses(x_um)
            raise HardwareError(
                f"X target {x_um:.3f} um ({px:+d} pulses) exceeds soft limits "
                f"[{self.config.x_min_um:.3f}, {self.config.x_max_um:.3f}] um."
            )
        if not (self.config.y_min_um <= y_um <= self.config.y_max_um):
            py = self._um_to_pulses(y_um)
            raise HardwareError(
                f"Y target {y_um:.3f} um ({py:+d} pulses) exceeds soft limits "
                f"[{self.config.y_min_um:.3f}, {self.config.y_max_um:.3f}] um."
            )

    def _check_stop(self, stop_event: threading.Event | None) -> None:
        if self._stop_flag.is_set() or (stop_event is not None and stop_event.is_set()):
            self.stop(emergency=True)
            raise EmergencyStopError("StageFC401 motion aborted by emergency stop.")

    def _effective_pulse_quantum(self) -> int:
        """FC-401 実機は 50 nm (= 0.01 µm/pulse 時 5 パルス) 刻み以外の a:w を COMMAND ER(1) で拒否する。"""
        cfg_q = int(getattr(self.config, "pulse_quantum", 0))
        if cfg_q >= 1:
            return cfg_q
        step = float(self.config.um_per_pulse)
        if step <= 0.0:
            return 1
        return max(1, int(round(0.05 / step)))

    def _um_to_pulses(self, um: float) -> int:
        step = self.config.um_per_pulse
        if step <= 0:
            raise HardwareError(f"Invalid um_per_pulse configuration: {step}")
        quantum = self._effective_pulse_quantum()
        return int(round((um / step) / quantum)) * quantum

    def _pulses_to_um(self, pulses: int) -> float:
        return round(pulses * self.config.um_per_pulse, 6)

    def _quantize_um(self, um: float) -> float:
        if not math.isfinite(um):
            return um
        return self._pulses_to_um(self._um_to_pulses(um))

    def _quantize_um_in_bounds(self, um: float, lo_um: float, hi_um: float) -> float:
        """Quantize to FC-401 pulse quantum without nudging an in-range request past soft limits."""
        if not math.isfinite(um):
            return um
        q_um = self._quantize_um(um)
        if lo_um <= um <= hi_um:
            q_step_um = self._effective_pulse_quantum() * float(self.config.um_per_pulse)
            if q_um > hi_um and (q_um - q_step_um) >= lo_um:
                q_um = round(q_um - q_step_um, 6)
            elif q_um < lo_um and (q_um + q_step_um) <= hi_um:
                q_um = round(q_um + q_step_um, 6)
        return q_um

    @staticmethod
    def _format_pulse_axis(pulses: int) -> str:
        sign = "+" if pulses >= 0 else "-"
        return f"{sign}p{abs(pulses)}"

    def _execute_single_move_abs(
        self,
        target_x: float,
        target_y: float,
        wait: bool,
        stop_event: threading.Event | None,
    ) -> tuple[float, float]:
        with self._lock:
            self._check_interlock()
        self._check_stop(stop_event)

        if self.config.simulation:
            return self._simulate_move_abs(target_x, target_y, wait=wait, stop_event=stop_event)

        px = self._um_to_pulses(target_x)
        py = self._um_to_pulses(target_y)
        cmd = f"a:w{self._format_pulse_axis(px)}{self._format_pulse_axis(py)}"
        go_delay_s = max(self.config.command_delay_ms, self.config.move_go_delay_ms, 20) / 1000.0

        # 移動開始前に残留コマンドエラー(1)があればクリアしつつ Ready(R) を確認
        # リミット/停止状態('3','C','L')から脱出方向へ移動できるよう事前確認は allow_limit=True とする
        self._wait_hardware_ready(stop_event, clear_stale_cmd_err=True, allow_limit=True)

        already_ready_after_go = False
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            self._check_stop(stop_event)
            # Do NOT hold _io_lock across sleeps so stop() can preempt with l: immediately.
            # _motion_lock prevents concurrent moves/queries/disconnect from interleaving.
            # 1) a:w 送信後に q: で受付(K; リミット脱出時は持続ステータス3)を確認
            self._send_command(cmd, expect_reply=False, stop_event=stop_event)
            self._interruptible_sleep(go_delay_s, stop_event)
            q_aw = self._send_command("q:", expect_reply=True, stop_event=stop_event)
            parts_aw = [p.strip() for p in q_aw.split(",")] if q_aw else []
            if not q_aw or len(parts_aw) < 3:
                if attempt < max_attempts:
                    self._interruptible_sleep(go_delay_s, stop_event)
                    continue
                raise HardwareError(
                    f"FC-401 a:w 受理確認 q: 応答が不正/空のため g を送信せず中断しました (q:応答={q_aw!r})"
                )
            self._check_q_hardware_faults(q_aw, parts_aw, allow_limit=True)
            if parts_aw[2].upper() not in ("K", "3", ""):
                if attempt < max_attempts:
                    # q: が既にエラーフラグ(1)をクリアしているため待機後に再送
                    self._interruptible_sleep(go_delay_s, stop_event)
                    continue
                self._check_q_status_errors(q_aw, parts_aw, allow_limit=True)

            # 2) a:w 受理確認後に g を送信して駆動開始
            self._send_command("g", expect_reply=False, stop_event=stop_event)
            try:
                self._interruptible_sleep(go_delay_s, stop_event)
                q_go = ""
                parts_go: list[str] = []
                for q_try in range(3):
                    q_go = self._send_command("q:", expect_reply=True, stop_event=stop_event)
                    parts_go = [p.strip() for p in q_go.split(",")] if q_go else []
                    if q_go and len(parts_go) >= 3:
                        break
                    if q_try < 2:
                        self._interruptible_sleep(go_delay_s, stop_event)
                if not q_go or len(parts_go) < 3:
                    raise HardwareError(
                        f"FC-401 g 送信後の q: 応答が不正/空です。電源・COM ポート・REMOTE 切替を確認してください (q:応答={q_go!r})"
                    )
                self._check_q_hardware_faults(q_go, parts_go, allow_limit=True)
                if parts_go[2].upper() not in ("K", "3", ""):
                    if attempt < max_attempts and parts_go[-1].upper().startswith("R"):
                        self._interruptible_sleep(go_delay_s, stop_event)
                        continue
                    self._check_q_status_errors(q_go, parts_go, allow_limit=True)
            except HardwareError:
                self._send_stop_raw()
                raise
            already_ready_after_go = bool(parts_go[-1].upper().startswith("R"))
            break

        if wait:
            if not already_ready_after_go:
                self._wait_hardware_ready(stop_event, allow_limit=True, stop_on_error=True)
            self._interruptible_sleep(self.config.settle_ms / 1000.0, stop_event)
            with self._lock:
                self._x_um, self._y_um = self._query_position_hardware(stop_event=stop_event, allow_limit=True)
                return (self._x_um, self._y_um)

        # wait=False on hardware: do not overwrite cached position before arrival
        return (target_x, target_y)

    def _simulate_move_abs(
        self,
        target_x: float,
        target_y: float,
        wait: bool,
        stop_event: threading.Event | None,
    ) -> tuple[float, float]:
        with self._lock:
            start_x, start_y = self._x_um, self._y_um

        distance = math.hypot(target_x - start_x, target_y - start_y)
        travel_s = (distance / self._SIM_SPEED_UM_PER_S) * self._sim_time_scale
        settle_s = (max(0, self.config.settle_ms) / 1000.0) * self._sim_time_scale

        if wait and travel_s > 0.0:
            deadline = time.monotonic() + travel_s
            while True:
                self._check_stop(stop_event)
                now = time.monotonic()
                if now >= deadline:
                    break
                frac = max(0.0, min(1.0, 1.0 - (deadline - now) / travel_s))
                cur_x = self._quantize_um(start_x + (target_x - start_x) * frac)
                cur_y = self._quantize_um(start_y + (target_y - start_y) * frac)
                with self._lock:
                    self._x_um, self._y_um = cur_x, cur_y
                    if self._sim_world is not None:
                        self._sim_world.set_stage_position(cur_x, cur_y)
                time.sleep(min(self._POLL_SLICE_S, max(0.0, deadline - now)))

        self._check_stop(stop_event)
        with self._lock:
            self._x_um, self._y_um = target_x, target_y
            if self._sim_world is not None:
                self._sim_world.set_stage_position(target_x, target_y)

        if wait and settle_s > 0.0:
            self._interruptible_sleep(settle_s, stop_event)

        with self._lock:
            return (self._x_um, self._y_um)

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

    def _write_raw(self, command: str) -> None:
        if self._serial is None:
            raise HardwareError("Serial port is not open.")
        stripped = command.strip()
        if stripped != "q:":
            self._last_tx_cmd = stripped
            self._tx_history.append(stripped)
            if len(self._tx_history) > 4:
                self._tx_history = self._tx_history[-4:]
        payload = f"{command}\r\n".encode("ascii")
        self._serial.write(payload)
        self._serial.flush()

    def _wait_command_gap(self, stop_event: threading.Event | None = None) -> None:
        """FC-401のマイコン処理・9600bps通信に余裕を持たせるため命令間の最小休止時間を確保する。"""
        if self.config.simulation:
            return
        gap_s = max(0.0, float(self.config.command_delay_ms) / 1000.0)
        if gap_s <= 0.0 or self._last_io_mono <= 0.0:
            return
        remaining = (self._last_io_mono + gap_s) - time.monotonic()
        if remaining > 0.0:
            self._interruptible_sleep(remaining, stop_event)

    def _send_command(
        self,
        command: str,
        expect_reply: bool = True,
        stop_event: threading.Event | None = None,
    ) -> str:
        with self._io_lock:
            if self._serial is None:
                raise HardwareError("Serial port is not open.")
            wrote = False
            try:
                cmd_clean = command.strip()
                if cmd_clean != "l:":
                    self._wait_command_gap(stop_event=stop_event)
                if expect_reply and hasattr(self._serial, "reset_input_buffer"):
                    self._serial.reset_input_buffer()
                wrote = True
                self._write_raw(command)
                if not expect_reply:
                    return ""
                raw = self._serial.readline()
                reply = raw.decode("ascii", errors="replace").strip()
                if reply == "NG":
                    raise HardwareError(f"FC-401 rejected command '{command}' with NG.")
                return reply
            except (HardwareError, EmergencyStopError):
                raise
            except Exception as exc:
                raise HardwareError(f"FC-401 serial I/O failed for '{command}': {exc}") from exc
            finally:
                if wrote:
                    self._last_io_mono = time.monotonic()

    def _warmup_clear_stale_error(self, allow_limit: bool = False) -> None:
        """オープン直後のUSB-シリアルノイズやLOCAL→REMOTE切替直後の残留エラー(1)を安全にクリアする。"""
        for _ in range(2):
            reply = self._send_command("q:", expect_reply=True)
            if not reply:
                time.sleep(0.15)
                continue
            parts = [p.strip() for p in reply.split(",")]
            self._check_q_hardware_faults(reply, parts, allow_limit=allow_limit)
            if len(parts) < 3 or parts[2].upper() in ("K", ""):
                return
            time.sleep(0.15)

    def _check_q_hardware_faults(
        self,
        reply: str,
        parts: list[str],
        allow_limit: bool = False,
    ) -> None:
        if len(parts) >= 6 and parts[5].strip() not in ("0000", "0", ""):
            raise HardwareError(f"FC-401 ハードウェアエラーコード {parts[5]} (q:応答={reply!r})")
        for axis_name, idx in (("X", 3), ("Y", 4)):
            if len(parts) > idx:
                st = parts[idx].upper()
                if st == "E":
                    raise HardwareError(f"FC-401 {axis_name}軸異常検知 '{parts[idx]}' (q:応答={reply!r})")
                if st == "L":
                    if allow_limit:
                        logger.warning(
                            "FC-401 %s軸ハードリミット 'L' 検知中に接続しました。解除方向へジョグ脱出してください (q:応答=%r)",
                            axis_name,
                            reply,
                        )
                    else:
                        raise HardwareError(
                            f"FC-401 {axis_name}軸リミット/異常検知 '{parts[idx]}' (q:応答={reply!r})"
                        )

    def _check_q_status_errors(
        self,
        reply: str,
        parts: list[str],
        allow_limit: bool = False,
    ) -> None:
        self._check_q_hardware_faults(reply, parts, allow_limit=allow_limit)
        if len(parts) >= 3:
            st2 = parts[2].upper()
            if st2 in ("K", ""):
                return
            if st2 == "3" and allow_limit:
                logger.warning("FC-401 リミット/停止ステータス '3' を検出 (q:応答=%r)", reply)
                return
            hist = " -> ".join(self._tx_history[-3:]) if self._tx_history else self._last_tx_cmd
            raise HardwareError(
                f"FC-401 コマンドエラー (送信履歴={hist!r}, q:応答={reply!r})"
            )

    def _wait_hardware_ready(
        self,
        stop_event: threading.Event | None,
        clear_stale_cmd_err: bool = False,
        max_wait_s: float = 120.0,
        stop_on_error: bool = False,
        allow_limit: bool = False,
    ) -> None:
        poll_s = max(self.config.command_delay_ms, self.config.poll_interval_ms, 20) / 1000.0
        deadline = time.monotonic() + max(1.0, float(max_wait_s))
        empty_retries = 0
        invalid_retries = 0
        stale_cleared = False
        try:
            while True:
                self._check_stop(stop_event)
                if time.monotonic() >= deadline:
                    raise HardwareError(f"FC-401 移動完了待ちタイムアウト ({max_wait_s:.1f} s)")
                reply = self._send_command("q:", expect_reply=True, stop_event=stop_event)
                if not reply:
                    empty_retries += 1
                    if empty_retries >= 3:
                        raise HardwareError(
                            "FC-401 q: 応答タイムアウト（空応答が3回連続しました）。"
                            "ステージ電源・COM ポート番号・本体の REMOTE 切替状態を確認してください。"
                        )
                    self._interruptible_sleep(poll_s, stop_event)
                    continue
                empty_retries = 0
                parts = [p.strip() for p in reply.split(",")]
                if (
                    clear_stale_cmd_err
                    and not stale_cleared
                    and len(parts) >= 3
                    and parts[2].upper() not in ("K", "3", "")
                ):
                    self._check_q_hardware_faults(reply, parts, allow_limit=allow_limit)
                    stale_cleared = True
                    self._interruptible_sleep(poll_s, stop_event)
                    continue
                self._check_q_status_errors(reply, parts, allow_limit=allow_limit)
                state = parts[-1].upper() if len(parts) >= 3 else ""
                if state.startswith("R"):
                    return
                if state.startswith("B"):
                    invalid_retries = 0
                else:
                    invalid_retries += 1
                    if invalid_retries >= 3:
                        raise HardwareError(f"FC-401 q: 応答フォーマット異常が連続しました: {reply!r}")
                self._interruptible_sleep(poll_s, stop_event)
        except HardwareError:
            if stop_on_error:
                self._send_stop_raw()
            raise

    def _query_position_hardware(
        self,
        stop_event: threading.Event | None = None,
        allow_limit: bool = False,
    ) -> tuple[float, float]:
        reply = ""
        for _ in range(3):
            reply = self._send_command("q:", expect_reply=True, stop_event=stop_event)
            if reply:
                parts_try = [p.strip() for p in reply.split(",")]
                if len(parts_try) >= 3 and parts_try[2].upper() not in ("K", ""):
                    if parts_try[2].upper() == "3" and allow_limit:
                        self._check_q_hardware_faults(reply, parts_try, allow_limit=True)
                        break
                    # 位置問い合わせ時の残留エラー(1)は再問い合わせして回復を試みる
                    self._check_q_hardware_faults(reply, parts_try, allow_limit=allow_limit)
                    continue
                break
        if not reply:
            raise HardwareError(
                "FC-401 q: 応答タイムアウト（空応答が3回連続しました）。"
                "ステージ電源・COM ポート番号・本体の REMOTE 切替状態を確認してください。"
            )
        parts = [p.strip() for p in reply.split(",")]
        if len(parts) < 2:
            raise HardwareError(f"Unexpected FC-401 q: response: {reply!r}")
        self._check_q_status_errors(reply, parts, allow_limit=allow_limit)
        try:
            px = int(parts[0])
            py = int(parts[1])
        except ValueError as exc:
            raise HardwareError(f"Could not parse FC-401 position from {reply!r}") from exc
        return (self._pulses_to_um(px), self._pulses_to_um(py))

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
