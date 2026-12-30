"""Unit tests for pure-PyTorch ``BamM6Core`` actuator physics."""

import torch

from microduck_isaaclab.actuators import BamM6Core, BamM6CoreCfg
from microduck_isaaclab.layout import JOINT_INDEX, JOINT_NAMES, METAL_GEAR_JOINTS


def test_metal_gear_current_limit_binds():
    cfg = BamM6CoreCfg(use_metal_gears=True, delay_min_lag=0, delay_max_lag=0)
    core = BamM6Core(num_envs=4, joint_names=JOINT_NAMES, cfg=cfg)
    core.reset(randomize=False)

    # Large position error at zero velocity drives motor to maximum voltage
    target = torch.full((4, len(JOINT_NAMES)), 2.0)
    pos = torch.zeros((4, len(JOINT_NAMES)))
    vel = torch.zeros((4, len(JOINT_NAMES)))

    torque, _ = core.compute_torque(target, pos, vel, use_delay=False)
    assert torch.isfinite(torque).all()

    # Metal-gear joints must respect kt * 1.0 A
    for name in METAL_GEAR_JOINTS:
        idx = JOINT_INDEX[name]
        max_expected = float(core.kt[idx] * 1.0) + 1e-5
        assert torch.all(torch.abs(torque[:, idx]) <= max_expected)


def test_battery_voltage_sag_and_floor():
    cfg = BamM6CoreCfg(vin_range=(7.4, 7.4), vin_drop_gain_range=(0.2, 0.2), vin_min=6.0)
    core = BamM6Core(num_envs=2, joint_names=JOINT_NAMES, cfg=cfg)
    core.reset(randomize=True)  # Samples vin=7.4 and vin_drop_gain=0.2 from fixed ranges

    core.prev_torque.fill_(0.5)  # total load = 15 * 0.5 = 7.5 N*m -> drop 1.5 V -> floor 6.0 V
    v_eff = core.compute_effective_voltage()
    assert torch.allclose(v_eff, torch.full_like(v_eff, 6.0))


def test_command_delay_ring_buffer():
    cfg = BamM6CoreCfg(delay_min_lag=3, delay_max_lag=3)
    core = BamM6Core(num_envs=1, joint_names=JOINT_NAMES, cfg=cfg)
    core.reset(randomize=False)

    outputs = []
    for step in range(1, 7):
        tgt = torch.full((1, len(JOINT_NAMES)), float(step))
        outputs.append(core.apply_command_delay(tgt)[0, 0].item())

    # Lag of 3 steps: steps 1..3 still see initial 0.0, step 4 sees 1.0, etc.
    assert outputs == [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]


def test_friction_scale_dr_increases_resistance():
    cfg = BamM6CoreCfg(delay_min_lag=0, delay_max_lag=0)
    core = BamM6Core(num_envs=2, joint_names=JOINT_NAMES, cfg=cfg)
    core.reset(randomize=False)
    core.friction_scale = torch.tensor([[0.5], [2.0]])

    motor_tau = torch.full((2, len(JOINT_NAMES)), 0.2)
    vel = torch.full((2, len(JOINT_NAMES)), 0.1)
    budget = core.compute_friction_budget(motor_tau, vel)
    assert torch.all(budget[1] > budget[0])
