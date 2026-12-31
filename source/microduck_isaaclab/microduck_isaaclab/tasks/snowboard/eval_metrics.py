"""Pure-PyTorch evaluation metrics tracker for steep long downhill snowboard runs."""

from __future__ import annotations

import torch


class SteepSlopeMetrics:
    """Tracks per-env glide distance, speed, survival, lateral drift, and completion.

    Each environment's metrics lock as soon as it terminates (falls) or reaches
    ``goal_distance_m`` (completes the full downhill ramp), so subsequent auto-resets
    do not pollute the single-run evaluation statistics.
    """

    def __init__(
        self,
        num_envs: int,
        goal_distance_m: float,
        dt_ctrl: float = 0.02,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_envs = int(num_envs)
        self.goal_distance_m = float(goal_distance_m)
        self.dt_ctrl = float(dt_ctrl)
        self.device = torch.device(device)

        self.start_xy = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        self.active = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self.reached_bottom = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.fell = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

        self.distance_m = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.max_speed_mps = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.speed_sum_mps = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.steps = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.max_lateral_m = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)

    def reset(self, start_pos_xy: torch.Tensor) -> None:
        """Initialize starting ``(x, y)`` coordinates for all environments."""
        self.start_xy = start_pos_xy[:, :2].detach().to(device=self.device, dtype=torch.float32).clone()
        self.active.fill_(True)
        self.reached_bottom.fill_(False)
        self.fell.fill_(False)
        self.distance_m.zero_()
        self.max_speed_mps.zero_()
        self.speed_sum_mps.zero_()
        self.steps.zero_()
        self.max_lateral_m.zero_()

    def update(
        self,
        pos_xy: torch.Tensor,
        lin_vel_w: torch.Tensor,
        terminated: torch.Tensor,
    ) -> None:
        """Update metrics for currently active environments."""
        if not self.active.any():
            return

        pos_xy = pos_xy[:, :2].detach().to(device=self.device, dtype=torch.float32)
        lin_vel_w = lin_vel_w.detach().to(device=self.device, dtype=torch.float32)
        terminated = terminated.detach().to(device=self.device, dtype=torch.bool).view(-1)

        dist = pos_xy[:, 0] - self.start_xy[:, 0]
        lateral = torch.abs(pos_xy[:, 1] - self.start_xy[:, 1])
        speed = torch.linalg.norm(lin_vel_w[:, :3], dim=-1)

        mask = self.active
        self.distance_m = torch.where(mask, torch.maximum(self.distance_m, dist), self.distance_m)
        self.max_speed_mps = torch.where(mask, torch.maximum(self.max_speed_mps, speed), self.max_speed_mps)
        self.speed_sum_mps = torch.where(mask, self.speed_sum_mps + speed, self.speed_sum_mps)
        self.steps = torch.where(mask, self.steps + 1, self.steps)
        self.max_lateral_m = torch.where(mask, torch.maximum(self.max_lateral_m, lateral), self.max_lateral_m)

        newly_reached = mask & (~terminated) & (dist >= self.goal_distance_m)
        newly_fell = mask & terminated

        self.reached_bottom = self.reached_bottom | newly_reached
        self.fell = self.fell | newly_fell
        self.active = mask & (~newly_reached) & (~newly_fell)

    def all_done(self) -> bool:
        """Return ``True`` when every environment has either reached the bottom or fallen."""
        return not bool(self.active.any().item())

    def summary(self) -> dict[str, float]:
        """Compute aggregate evaluation metrics across all environments."""
        mean_speeds = self.speed_sum_mps / self.steps.clamp(min=1).float()
        survival_s = self.steps.float() * self.dt_ctrl
        return {
            "num_envs": float(self.num_envs),
            "success_rate": float(self.reached_bottom.float().mean().item()),
            "fall_rate": float(self.fell.float().mean().item()),
            "mean_distance_m": float(self.distance_m.mean().item()),
            "max_distance_m": float(self.distance_m.max().item()),
            "mean_speed_mps": float(mean_speeds.mean().item()),
            "max_speed_mps": float(self.max_speed_mps.max().item()),
            "mean_survival_s": float(survival_s.mean().item()),
            "mean_max_lateral_m": float(self.max_lateral_m.mean().item()),
        }
