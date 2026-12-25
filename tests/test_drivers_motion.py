from __future__ import annotations

import threading
import pytest

from src.config import DispenserConfig, StageConfig
from src.drivers.dispenser_sc210 import DispenserSC210
from src.drivers.stage_fc401 import StageFC401
from src.models import EmergencyStopError, HardwareError, SafetyInterlockError
from src.sim_world import VirtualSampleWorld


def test_stage_connect_move_resolution_and_sim_world_sync() -> None:
    world = VirtualSampleWorld()
    cfg = StageConfig(simulation=True, um_per_pulse=0.05, settle_ms=10)
    stage = StageFC401(cfg, sim_world=world, sim_time_scale=0.001)

    assert not stage.is_connected
    with pytest.raises(HardwareError):
        stage.get_position_um()

    stage.connect()
    assert stage.is_connected

    x, y = stage.move_abs_um(10.03, -20.07)
    assert x == pytest.approx(10.05, abs=1e-6)
    assert y == pytest.approx(-20.05, abs=1e-6)
    assert world.get_stage_position() == pytest.approx((10.05, -20.05), abs=1e-6)

    x2, y2 = stage.move_rel_um(0.10, -0.15)
    assert (x2, y2) == pytest.approx((10.15, -20.20), abs=1e-6)
    stage.disconnect()


def test_stage_soft_limits_and_interlock() -> None:
    cfg = StageConfig(simulation=True, x_min_um=-100.0, x_max_um=100.0, y_min_um=-100.0, y_max_um=100.0)
    stage = StageFC401(cfg, sim_time_scale=0.001)
    stage.connect()

    with pytest.raises(HardwareError):
        stage.move_abs_um(150.0, 0.0)

    stage.set_needle_interlock(lambda: False)
    with pytest.raises(SafetyInterlockError):
        stage.move_abs_um(10.0, 10.0)

    stage.set_needle_interlock(lambda: True)
    assert stage.move_abs_um(10.0, 10.0) == pytest.approx((10.0, 10.0), abs=1e-6)


def test_stage_backlash_and_estop() -> None:
    cfg = StageConfig(simulation=True, backlash_um=1.0, settle_ms=5)
    stage = StageFC401(cfg, sim_time_scale=0.001)
    stage.connect()
    stage.move_abs_um(20.0, 20.0)
    pos = stage.move_abs_um(10.0, 10.0)
    assert pos == pytest.approx((10.0, 10.0), abs=1e-6)

    stop_evt = threading.Event()
    stop_evt.set()
    with pytest.raises(EmergencyStopError):
        stage.move_abs_um(30.0, 30.0, stop_event=stop_evt)

    # E-STOP latched until explicit reset_stop()
    with pytest.raises(EmergencyStopError):
        stage.move_abs_um(15.0, 15.0)
    stage.reset_stop()
    assert stage.move_abs_um(15.0, 15.0) == pytest.approx((15.0, 15.0), abs=1e-6)


def test_dispenser_deposits_droplet_and_always_retracts() -> None:
    world = VirtualSampleWorld()
    stage = StageFC401(StageConfig(simulation=True, settle_ms=1), sim_world=world, sim_time_scale=0.001)
    disp = DispenserSC210(DispenserConfig(simulation=True, default_dwell_ms=5), sim_world=world, sim_time_scale=0.001)
    stage.connect()
    disp.connect()
    stage.set_needle_interlock(lambda: disp.needle_retracted)

    stage.move_abs_um(25.0, 35.0)
    assert len(world.get_emitters_snapshot()) == 0
    disp.dispense_once()
    assert disp.needle_retracted is True
    em = world.get_emitters_snapshot()
    assert len(em) == 1
    assert (em[0].x_um, em[0].y_um) == pytest.approx((25.0, 35.0), abs=1e-6)

    stop_evt = threading.Event()
    stop_evt.set()
    with pytest.raises(EmergencyStopError):
        disp.dispense_once(stop_event=stop_evt)
    assert disp.needle_retracted is True


def test_stage_fc401_hardware_pacing_and_10nm_resolution() -> None:
    import time

    class _FakeFC401Serial:
        def __init__(self) -> None:
            self.tx_log: list[tuple[float, str]] = []
            self._px = 0
            self._py = 0
            self._target = (0, 0)
            self._busy_polls = 0

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            cmd = data.decode("ascii").strip()
            self.tx_log.append((time.monotonic(), cmd))
            if cmd.startswith("a:w"):
                # parse a:w+p123-p456
                rest = cmd[3:]
                idx = rest.find("p")
                s1 = 1 if rest[0] == "+" else -1
                rest2 = rest[idx + 1 :]
                split_i = max(rest2.find("+"), rest2.find("-"))
                x_val = s1 * int(rest2[:split_i])
                s2 = 1 if rest2[split_i] == "+" else -1
                y_val = s2 * int(rest2[split_i + 2 :])
                self._target = (x_val, y_val)
            elif cmd == "g":
                self._busy_polls = 1
                self._px, self._py = self._target
            return len(data)

        def flush(self) -> None:
            pass

        def readline(self) -> bytes:
            if self._busy_polls > 0:
                self._busy_polls -= 1
                state = "B"
            else:
                state = "R"
            return f"{self._px:+09d},{self._py:+09d},K,K,K,0000,{state}\r\n".encode("ascii")

        def close(self) -> None:
            pass

    cfg = StageConfig(
        simulation=False,
        um_per_pulse=0.01,
        x_min_um=-15000.0,
        x_max_um=15000.0,
        y_min_um=-15000.0,
        y_max_um=15000.0,
        settle_ms=10,
        command_delay_ms=40,
        move_go_delay_ms=50,
        poll_interval_ms=60,
    )
    default_cfg = StageConfig()
    assert default_cfg.um_per_pulse == pytest.approx(0.01)
    assert default_cfg.command_delay_ms == 40
    assert default_cfg.move_go_delay_ms == 50
    assert default_cfg.poll_interval_ms == 50

    stage = StageFC401(cfg)
    fake = _FakeFC401Serial()
    stage._serial = fake
    stage._connected = True

    x_um, y_um = stage.move_abs_um(100.0, -50.0)
    assert (x_um, y_um) == pytest.approx((100.0, -50.0), abs=1e-6)

    # Non-multiple-of-5 pulse target (-14670.11 um -> -1467011 pulses) MUST quantize to 5-pulse (50nm) step (-1467010)
    qx, qy = stage.move_abs_um(-14670.11, 0.05)
    assert (qx, qy) == pytest.approx((-14670.10, 0.05), abs=1e-6)

    cmds = [c for _, c in fake.tx_log]
    assert "a:w+p10000-p5000" in cmds
    assert "a:w-p1467010+p5" in cmds
    assert "a:w-p1467011+p5" not in cmds
    assert "g" in cmds

    # Verify inter-command spacing >= ~35 ms (allowing OS timer jitter below 40 ms)
    for (t0, c0), (t1, c1) in zip(fake.tx_log, fake.tx_log[1:]):
        gap_ms = (t1 - t0) * 1000.0
        assert gap_ms >= 30.0, f"Gap too small between {c0!r} and {c1!r}: {gap_ms:.1f} ms"

    # Verify emergency stop l: is sent immediately without waiting for command_delay_ms
    t_before = time.monotonic()
    stage.stop(emergency=True)
    assert (time.monotonic() - t_before) < 0.03
    assert fake.tx_log[-1][1] == "l:"
    stage.disconnect()


def test_stage_fc401_last_io_mono_updated_on_stop_and_readline_error() -> None:
    import time

    class _ErrReadlineSerial:
        def __init__(self) -> None:
            self.in_waiting = 0

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            return len(data)

        def flush(self) -> None:
            pass

        def readline(self) -> bytes:
            raise OSError("transient read error")

        def close(self) -> None:
            pass

    stage = StageFC401(StageConfig(simulation=False, command_delay_ms=10))
    stage._serial = _ErrReadlineSerial()
    stage._connected = True

    stage._last_io_mono = 0.0
    t0 = time.monotonic()
    stage.stop(emergency=True)
    assert stage._last_io_mono >= t0

    stage._last_io_mono = 0.0
    t1 = time.monotonic()
    with pytest.raises(HardwareError, match="transient read error"):
        stage._send_command("q:", expect_reply=True)
    assert stage._last_io_mono >= t1
    stage.disconnect()


def test_stage_fc401_stop_does_not_block_on_readline() -> None:
    import time

    class _BlockingReadlineSerial:
        def __init__(self) -> None:
            self.tx: list[str] = []
            self.in_waiting = 0

        def write(self, data: bytes) -> int:
            self.tx.append(data.decode("ascii").strip())
            return len(data)

        def flush(self) -> None:
            pass

        def readline(self) -> bytes:
            raise AssertionError("stop() must not call blocking readline() after l:")

        def reset_input_buffer(self) -> None:
            pass

        def close(self) -> None:
            pass

    stage = StageFC401(StageConfig(simulation=False))
    fake = _BlockingReadlineSerial()
    stage._serial = fake
    stage._connected = True

    t0 = time.monotonic()
    stage.stop(emergency=True)
    assert (time.monotonic() - t0) < 0.05
    assert fake.tx == ["l:"]
    stage.disconnect()


def test_stage_fc401_empty_q_after_aw_does_not_send_go() -> None:
    class _EmptyAfterAwSerial:
        def __init__(self) -> None:
            self.tx: list[str] = []
            self._saw_aw = False

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            cmd = data.decode("ascii").strip()
            self.tx.append(cmd)
            if cmd.startswith("a:w"):
                self._saw_aw = True
            return len(data)

        def flush(self) -> None:
            pass

        def readline(self) -> bytes:
            if self._saw_aw:
                return b""
            return b"+000000000,+000000000,K,K,K,0000,R\r\n"

        def close(self) -> None:
            pass

    cfg = StageConfig(
        simulation=False,
        command_delay_ms=10,
        move_go_delay_ms=10,
        poll_interval_ms=10,
        settle_ms=1,
    )
    stage = StageFC401(cfg)
    fake = _EmptyAfterAwSerial()
    stage._serial = fake
    stage._connected = True

    with pytest.raises(HardwareError, match="g を送信せず中断"):
        stage.move_abs_um(10.0, 20.0)
    assert "g" not in fake.tx
    stage.disconnect()


def test_stage_fc401_estop_flag_latched_across_moves_and_home() -> None:
    stage = StageFC401(StageConfig(simulation=True, settle_ms=1), sim_time_scale=0.001)
    stage.connect()
    stage.stop(emergency=True)

    with pytest.raises(EmergencyStopError):
        stage.move_abs_um(5.0, 5.0)
    with pytest.raises(EmergencyStopError):
        stage.home()
    # Still latched until explicit reset_stop()
    with pytest.raises(EmergencyStopError):
        stage.move_abs_um(1.0, 1.0)

    stage.reset_stop()
    assert stage.move_abs_um(1.0, 2.0) == pytest.approx((1.0, 2.0), abs=1e-6)
    stage.disconnect()


def test_sc210_connect_at_origin_false_keeps_interlock_engaged() -> None:
    class _FakeSC210Serial:
        def __init__(self, status_line: bytes, pulses: int = 400) -> None:
            self.status_line = status_line
            self.pulses = pulses
            self.tx: list[str] = []
            self._next_reply = b""
            self.in_waiting = 0

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            cmd = data.decode("ascii").strip("\x02\r\n")
            self.tx.append(cmd)
            if cmd == "IDN":
                self._next_reply = b"C\tIDN0\t210\t3000\r\n"
            elif cmd == "STR1/1":
                self._next_reply = self.status_line
            elif cmd == "RDP1/1":
                self._next_reply = f"C\tRDP1\t{self.pulses}\r\n".encode("ascii")
            elif cmd == "WRP1/0":
                self.pulses = 0
                self._next_reply = b"C\tWRP1\r\n"
            elif cmd.startswith("RPS1/2/0/9/"):
                delta = int(cmd.split("/")[4])
                if delta == 0:
                    self._next_reply = b"W\tRPS1\t1\r\n"
                else:
                    self.pulses += delta
                    self._next_reply = b"C\tRPS1\r\n"
            elif cmd.startswith("APS1/2/0/9/"):
                target = int(cmd.split("/")[4])
                if target == self.pulses:
                    self._next_reply = b"W\tAPS1\t1\r\n"
                else:
                    self.pulses = target
                    self._next_reply = b"C\tAPS1\r\n"
            elif cmd.startswith(("WTB", "ORG", "OSC")):
                self._next_reply = b"C\tOK\r\n"
            else:
                self._next_reply = b""
            self.in_waiting = len(self._next_reply)
            return len(data)

        def read(self, n: int) -> bytes:
            out = self._next_reply[:n]
            self._next_reply = self._next_reply[n:]
            self.in_waiting = len(self._next_reply)
            return out

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    import importlib

    fake_serial_mod = type(
        "_FakeSerialMod",
        (),
        {
            "EIGHTBITS": 8,
            "PARITY_NONE": "N",
            "STOPBITS_ONE": 1,
            "Serial": staticmethod(lambda **_: fake_ser),
        },
    )
    # Lowered state (pulses=400, org=0) -> MUST keep interlock engaged
    fake_ser = _FakeSC210Serial(b"C\tSTR1\t1\t0\t0\t0\t0\t0\t0\t0\r\n", pulses=400)
    orig_import = importlib.import_module

    def _patched_import(name: str, package: str | None = None):
        if name == "serial":
            return fake_serial_mod
        return orig_import(name, package)

    disp = DispenserSC210(DispenserConfig(simulation=False))
    stage = StageFC401(StageConfig(simulation=True, settle_ms=1), sim_time_scale=0.001)
    stage.connect()
    stage.set_needle_interlock(lambda: disp.needle_retracted)

    import src.drivers.dispenser_sc210 as disp_mod

    old_imp = disp_mod.importlib.import_module
    disp_mod.importlib.import_module = _patched_import  # type: ignore[assignment]
    try:
        disp.connect()
    finally:
        disp_mod.importlib.import_module = old_imp  # type: ignore[assignment]

    assert disp.needle_retracted is False
    assert disp.get_position_um() == pytest.approx(100.0)
    with pytest.raises(SafetyInterlockError):
        stage.move_abs_um(10.0, 10.0)

    # Malformed / truncated / empty-field / controller-error STR1/1 must raise HardwareError
    fake_ser.status_line = b"C\tSTR1\t1\r\n"
    with pytest.raises(HardwareError):
        disp._query_status_hardware()

    fake_ser.status_line = b"C\tSTR1\t1\t\t0\t0\r\n"
    with pytest.raises(HardwareError):
        disp._query_status_hardware()

    fake_ser.status_line = b"C\tSTR1\t1\t0\t0\t0\t0\t0\t0\t5\r\n"
    with pytest.raises(HardwareError, match="error code 5"):
        disp._query_status_hardware()

    # retract_needle completing with org=0 AND non-zero Z must fail, keep interlock engaged, and include raw STR1/1
    raw_10field = b"C\tSTR1\t1\t0\t0\t0\t0\t0\t0\t0\r\n"
    fake_ser.status_line = raw_10field
    with pytest.raises(HardwareError, match=r"C\\tSTR1\\t1\\t0\\t0\\t0\\t0\\t0\\t0\\t0"):
        disp.retract_needle()
    assert disp.needle_retracted is False

    # Manual Z moves (RPS1/APS1/WRP1) and mode-8 Z=0 retracted state
    assert disp.move_rel_um(-50.0) == pytest.approx(50.0)
    assert "RPS1/2/0/9/-200/0/0/0" in fake_ser.tx
    assert disp.needle_retracted is False

    assert disp.move_abs_um(0.0) == pytest.approx(0.0)
    assert "APS1/2/0/9/0/0/0/0" in fake_ser.tx
    # Mode 8: STR1/1 org=0 AND RDP1/1=0 -> retracted OK, XY move permitted
    assert disp.needle_retracted is True
    assert stage.move_abs_um(10.0, 10.0) == pytest.approx((10.0, 10.0), abs=1e-6)

    # Warning reply (W\tAPS1\t1) when already at target 0 must not crash
    assert disp.move_abs_um(0.0) == pytest.approx(0.0)
    assert disp.needle_retracted is True

    # Lower then WRP1/0 sets current position as Z=0 reference
    assert disp.move_rel_um(25.0) == pytest.approx(25.0)
    assert disp.needle_retracted is False
    assert disp.set_zero_position() == pytest.approx(0.0)
    assert "WRP1/0" in fake_ser.tx
    assert disp.needle_retracted is True
    st = disp.get_status()
    assert st["z_pulses"] == 0 and st["err_code"] == "0"

    # err_code != 0 must NOT lock out get_status(), but MUST stop motion during wait
    fake_ser.status_line = b"C\tSTR1\t1\t0\t0\t0\t0\t0\t0\t12\r\n"
    st_err = disp.get_status()
    assert st_err["err_code"] == "12"
    assert "STR1" in st_err["raw_status"]
    fake_ser.tx.clear()
    with pytest.raises(HardwareError, match="error code 12"):
        disp._wait_hardware_ready(stop_event=None)
    assert "STP0/1" in fake_ser.tx

    # 4-field RDP1/1 parses cleanly; non-RDP echo rejected
    orig_write_rdp = fake_ser.write
    fake_ser.write = lambda d: (setattr(fake_ser, "_next_reply", b"C\tRDP1\t1\t400\r\n"), setattr(fake_ser, "in_waiting", 14), len(d))[-1] if b"RDP1/1" in d else orig_write_rdp(d)  # type: ignore[method-assign]
    assert disp._query_position_hardware() == 400
    fake_ser.write = lambda d: (setattr(fake_ser, "_next_reply", b"C\tSTR1\t1\t0\r\n"), setattr(fake_ser, "in_waiting", 12), len(d))[-1] if b"RDP1/1" in d else orig_write_rdp(d)  # type: ignore[method-assign]
    with pytest.raises(HardwareError, match="RDP1/1"):
        disp._query_position_hardware()
    fake_ser.write = orig_write_rdp  # type: ignore[method-assign]

    # set_zero_position() blocked while moving; Z soft limits enforced
    fake_ser.status_line = b"C\tSTR1\t1\t1\t0\t0\t0\t0\t0\t0\r\n"
    with pytest.raises(HardwareError, match="moving"):
        disp.set_zero_position()
    with pytest.raises(HardwareError, match="soft limits"):
        disp.move_abs_um(20000.0)
    with pytest.raises(HardwareError, match="soft limits"):
        disp.move_rel_um(-20000.0)

    # E-STOP during dispense must NOT send ORG1/1/0/9/8/0 in finally/disconnect
    fake_ser.status_line = b"C\tSTR1\t1\t0\t0\t0\t0\t0\t0\t0\r\n"
    fake_ser.tx.clear()
    stop_evt = threading.Event()
    orig_write = fake_ser.write

    def _write_and_estop(data: bytes) -> int:
        rc = orig_write(data)
        if b"OSC1/" in data:
            stop_evt.set()
        return rc

    fake_ser.write = _write_and_estop  # type: ignore[method-assign]
    with pytest.raises(EmergencyStopError):
        disp.dispense_once(stop_event=stop_evt)
    assert not any(c.startswith("ORG") for c in fake_ser.tx)
    assert disp.needle_retracted is False

    disp.disconnect()
    assert not any(c.startswith("ORG") for c in fake_ser.tx)
    stage.disconnect()


def test_app_config_unknown_keys_null_bom_and_model_guards(tmp_path) -> None:
    import json
    import numpy as np
    from src.config import AppConfig
    from src.models import CalibrationModel, StitchedMap

    # Unknown keys + null sections tolerated cleanly
    cfg = AppConfig.from_dict(
        {
            "stage": {"port": "COM9", "deprecated_old_flag": True},
            "dispenser": None,
            "camera": {"width_px": 1280, "unknown_future_key": 123},
            "calibration": None,
            "output_root": None,
        }
    )
    assert cfg.stage.port == "COM9"
    assert cfg.camera.width_px == 1280
    assert cfg.output_root == "sessions"

    with pytest.raises(ValueError):
        AppConfig.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    # Save atomically and load UTF-8 with BOM (PowerShell 5.1 / Notepad format)
    cfg_path = tmp_path / "config.local.json"
    cfg.save(cfg_path)
    loaded = AppConfig.load(cfg_path, require_exists=True)
    assert loaded.stage.port == "COM9"

    bom_path = tmp_path / "config_bom.json"
    bom_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8-sig")
    loaded_bom = AppConfig.load(bom_path, require_exists=True)
    assert loaded_bom.camera.width_px == 1280

    missing = tmp_path / "missing.json"
    assert AppConfig.load(missing).stage.um_per_pulse == pytest.approx(0.01)
    with pytest.raises(FileNotFoundError):
        AppConfig.load(missing, require_exists=True)

    # Singular matrix & non-positive um_per_px guards
    bad_cal = CalibrationModel(pixel_to_stage_matrix=((1.0, 2.0), (2.0, 4.0)))
    with pytest.raises(ValueError, match="singular"):
        bad_cal.stage_to_pixel(10.0, 10.0, 0.0, 0.0)

    bad_map = StitchedMap(np.zeros((4, 4), dtype=np.float32), 0.0, 1.0, 0.0, 1.0, um_per_px=0.0)
    with pytest.raises(ValueError, match="um_per_px"):
        bad_map.stage_to_map_px(0.5, 0.5)
    assert bad_map.bit_depth == 16

    for bad_data in (
        {"stage": {"um_per_pulse": 0.0}},
        {"stage": {"x_min_um": 10.0, "x_max_um": 10.0}},
        {"stage": {"command_delay_ms": -1}},
        {"camera": {"overlap_ratio": 1.0}},
        {"camera": {"exposure_ms": 0.0}},
    ):
        with pytest.raises(ValueError):
            AppConfig.from_dict(bad_data)

    norm_cfg = AppConfig.from_dict({"picoharp": {"sync_divider": 8}})
    assert norm_cfg.picoharp.sync_divider == 1


def test_stage_fc401_limit_on_connect_and_stop_raw_on_wait_error() -> None:
    import src.drivers.stage_fc401 as stage_mod

    class _LimitAndGoFailSerial:
        def __init__(self) -> None:
            self.tx: list[str] = []
            self.in_waiting = 0
            self.saw_go = False

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            cmd = data.decode("ascii").strip()
            self.tx.append(cmd)
            if cmd == "g":
                self.saw_go = True
            return len(data)

        def flush(self) -> None:
            pass

        def readline(self) -> bytes:
            if self.saw_go:
                return b""
            return b"+000010000,+000000000,K,L,K,0000,R\r\n"

        def close(self) -> None:
            pass

    fake = _LimitAndGoFailSerial()
    fake_serial_mod = type(
        "_FakeSerialMod",
        (),
        {
            "EIGHTBITS": 8,
            "PARITY_NONE": "N",
            "STOPBITS_ONE": 1,
            "Serial": staticmethod(lambda **_: fake),
        },
    )
    stage = StageFC401(
        StageConfig(simulation=False, command_delay_ms=10, move_go_delay_ms=10, poll_interval_ms=10, settle_ms=1)
    )
    orig_imp = stage_mod.importlib.import_module
    stage_mod.importlib.import_module = lambda name, pkg=None: fake_serial_mod if name == "serial" else orig_imp(name, pkg)  # type: ignore[assignment]
    try:
        stage.connect()
    finally:
        stage_mod.importlib.import_module = orig_imp  # type: ignore[assignment]

    assert stage.is_connected is True
    assert stage._x_um == pytest.approx(100.0)

    fake.readline = lambda: b"" if fake.saw_go else b"+000010000,+000000000,K,K,K,0000,R\r\n"  # type: ignore[method-assign]
    with pytest.raises(HardwareError, match="REMOTE"):
        stage.move_abs_um(50.0, 0.0)
    assert "g" in fake.tx
    assert "l:" in fake.tx
    assert fake.tx.index("l:") > fake.tx.index("g")
    assert stage._stop_flag.is_set() is False
    stage.disconnect()


def test_stage_fc401_home_completes_through_status_3_C_and_limit_L() -> None:
    """FC-401 connect/home must recover from persistent '3,C' state and not abort homing with 'l:' on '3'/'L'."""

    class _HomingSerial:
        def __init__(self) -> None:
            self.tx: list[str] = []
            self._homing_step = 0
            self._replies = [
                "+00000620,-01243460,3,C,K,0000,R",  # connect warmup 1
                "+00000620,-01243460,3,C,K,0000,R",  # connect warmup 2
                "+00000620,-01243460,3,C,K,0000,R",  # connect pos
                "+00000620,-01243460,3,C,K,0000,R",  # home pre-wait
                "+00000300,-00500000,3,L,K,0000,B",  # homing busy passing limit L
                "+00000000,+00000000,K,K,K,0000,R",  # homing finished Ready
                "+00000000,+00000000,K,K,K,0000,R",  # final pos query
            ]

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.tx.append(data.decode("ascii").strip())
            return len(data)

        def flush(self) -> None:
            pass

        def readline(self) -> bytes:
            idx = min(self._homing_step, len(self._replies) - 1)
            self._homing_step += 1
            return (self._replies[idx] + "\r\n").encode("ascii")

        def close(self) -> None:
            pass

    cfg = StageConfig(simulation=False, command_delay_ms=1, move_go_delay_ms=1, poll_interval_ms=1, settle_ms=1)
    stage = StageFC401(cfg)
    fake = _HomingSerial()
    stage._serial = fake
    stage._connected = True
    stage._warmup_clear_stale_error(allow_limit=True)
    x0, y0 = stage._query_position_hardware(allow_limit=True)
    assert (x0, y0) == pytest.approx((6.20, -12434.60), abs=1e-4)

    hx, hy = stage.home()
    assert (hx, hy) == pytest.approx((0.0, 0.0), abs=1e-6)
    assert "h:" in fake.tx
    assert "l:" not in fake.tx
