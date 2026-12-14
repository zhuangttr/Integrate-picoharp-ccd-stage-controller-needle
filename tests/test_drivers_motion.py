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
    assert default_cfg.command_delay_ms >= 500
    assert default_cfg.move_go_delay_ms >= 500
    assert default_cfg.poll_interval_ms >= 500

    stage = StageFC401(cfg)
    fake = _FakeFC401Serial()
    stage._serial = fake
    stage._connected = True

    x_um, y_um = stage.move_abs_um(100.0, -50.0)
    assert (x_um, y_um) == pytest.approx((100.0, -50.0), abs=1e-6)

    cmds = [c for _, c in fake.tx_log]
    assert "a:w+p10000-p5000" in cmds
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
