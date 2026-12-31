"""Unit tests for ``SteepSlopeMetrics``."""

import math
import torch

from microduck_isaaclab.tasks.snowboard.eval_metrics import SteepSlopeMetrics


def test_metrics_all_succeed():
    m = SteepSlopeMetrics(num_envs=2, goal_distance_m=10.0, dt_ctrl=0.02)
    m.reset(torch.tensor([[1.0, 2.0], [1.0, 2.0]]))

    # Move both envs forward to x=11.5 (distance 10.5 >= 10.0) without falling
    for step in range(1, 6):
        pos = torch.tensor([[1.0 + 2.1 * step, 2.0 + 0.05 * step], [1.0 + 2.1 * step, 2.0 - 0.1 * step]])
        vel = torch.tensor([[2.0, 0.0, -0.5], [3.0, 0.0, -0.5]])
        m.update(pos, vel, torch.tensor([False, False]))

    assert m.all_done()
    s = m.summary()
    assert math.isclose(s["success_rate"], 1.0)
    assert math.isclose(s["fall_rate"], 0.0)
    assert s["mean_distance_m"] >= 10.0
    assert s["max_speed_mps"] >= 3.0


def test_metrics_mixed_fall_and_success_locks_early():
    m = SteepSlopeMetrics(num_envs=2, goal_distance_m=10.0, dt_ctrl=0.1)
    m.reset(torch.zeros((2, 2)))

    # Step 1: env 0 falls at x=2.0, env 1 continues at x=5.0
    m.update(
        torch.tensor([[2.0, 0.3], [5.0, 0.1]]),
        torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        torch.tensor([True, False]),
    )
    assert not m.all_done()

    # Step 2: env 0 auto-resets/teleports to x=99 (must be ignored!), env 1 reaches goal at x=10.5
    m.update(
        torch.tensor([[99.0, 99.0], [10.5, 0.2]]),
        torch.tensor([[99.0, 0.0, 0.0], [2.5, 0.0, 0.0]]),
        torch.tensor([False, False]),
    )
    assert m.all_done()

    s = m.summary()
    assert math.isclose(s["success_rate"], 0.5)
    assert math.isclose(s["fall_rate"], 0.5)
    assert math.isclose(s["mean_distance_m"], 0.5 * (2.0 + 10.5), abs_tol=1e-5)
    assert math.isclose(s["mean_survival_s"], 0.5 * (0.1 + 0.2), abs_tol=1e-5)
    assert math.isclose(s["mean_max_lateral_m"], 0.5 * (0.3 + 0.2), abs_tol=1e-5)
