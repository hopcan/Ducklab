"""PyTorch BAM M6 actuator with battery sag, friction DR, and command delay.

Split into two layers:
1. ``BamM6Core``: pure-PyTorch batched ``(num_envs, num_joints)`` implementation that
   can be imported and unit-tested without Isaac Sim.
2. ``BamM6Actuator`` / ``BamM6ActuatorCfg``: thin Isaac Lab ``ActuatorBase`` wrapper
   (imports Isaac Lab lazily).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from microduck_isaaclab.actuators.bam_params import BamM6ServoParams, resolve_per_joint_params


@dataclass
class BamM6CoreCfg:
    """Configuration for ``BamM6Core`` matching ``microduck_rl`` defaults."""

    kp_fw: float = 200.0
    kp_to_duty: float = 0.004  # Maps firmware P-gain error [rad] into PWM duty ratio [-1, 1]
    vin_range: tuple[float, float] = (6.5, 8.2)
    vin_drop_gain_range: tuple[float, float] = (0.0, 0.2)
    vin_min: float = 6.0
    friction_scale_range: tuple[float, float] = (0.8, 1.2)
    delay_min_lag: int = 3
    delay_max_lag: int = 6
    use_metal_gears: bool = True
    stiction_tanh_gain: float = 25.0  # Smooth sign approximation for friction


class BamM6Core:
    """Vectorized BAM M6 voltage-control + friction + command-delay simulator.

    All joints share one battery per environment: voltage sag depends on the sum of
    absolute torques across all actuated joints in that environment.
    """

    def __init__(
        self,
        num_envs: int,
        joint_names: Sequence[str],
        cfg: BamM6CoreCfg | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_envs = int(num_envs)
        self.joint_names = tuple(joint_names)
        self.num_joints = len(self.joint_names)
        self.cfg = cfg if cfg is not None else BamM6CoreCfg()
        self.device = torch.device(device)
        self.dtype = dtype

        per_joint: list[BamM6ServoParams] = resolve_per_joint_params(
            self.joint_names, use_metal_gears=self.cfg.use_metal_gears
        )

        def _vec(attr: str) -> torch.Tensor:
            return torch.tensor([getattr(p, attr) for p in per_joint], device=self.device, dtype=self.dtype)

        self.kt = _vec("kt")
        self.R = _vec("R")
        self.ke = _vec("ke")
        self.viscous_damping = _vec("viscous_damping")
        self.friction_base = _vec("friction_base")
        self.friction_stribeck = _vec("friction_stribeck")
        self.stribeck_vel = _vec("stribeck_vel")
        self.friction_load_coeff = _vec("friction_load_coeff")
        self.current_limit = _vec("current_limit")
        self.max_voltage = _vec("max_voltage")
        self.torque_limit = (self.cfg.vin_range[1] * self.kt / self.R).clamp(min=1e-4)

        # Per-env domain randomization states
        v_nom = 0.5 * (self.cfg.vin_range[0] + self.cfg.vin_range[1])
        self.vin = torch.full((self.num_envs, 1), v_nom, device=self.device, dtype=self.dtype)
        self.vin_drop_gain = torch.zeros((self.num_envs, 1), device=self.device, dtype=self.dtype)
        self.friction_scale = torch.ones((self.num_envs, 1), device=self.device, dtype=self.dtype)
        self.prev_torque = torch.zeros((self.num_envs, self.num_joints), device=self.device, dtype=self.dtype)
        self.last_effective_vin = self.vin.clone()

        # Delay ring buffer: index 0 is oldest pushed, -1 is newest
        self.max_lag = max(0, int(self.cfg.delay_max_lag))
        self.min_lag = max(0, min(int(self.cfg.delay_min_lag), self.max_lag))
        self._buf_len = self.max_lag + 1
        self._cmd_buffer = torch.zeros(
            (self._buf_len, self.num_envs, self.num_joints), device=self.device, dtype=self.dtype
        )
        self._lag_steps = torch.full((self.num_envs,), self.min_lag, device=self.device, dtype=torch.long)
        self._env_arange = torch.arange(self.num_envs, device=self.device)
        self._ptr = 0

    def reset(
        self,
        env_ids: torch.Tensor | None = None,
        init_pos: torch.Tensor | None = None,
        randomize: bool = True,
    ) -> None:
        """Reset delay buffer, battery state, and DR multipliers for ``env_ids``."""
        if env_ids is None:
            env_ids = self._env_arange
        if env_ids.numel() == 0:
            return
        n = env_ids.numel()

        if randomize:
            v_lo, v_hi = self.cfg.vin_range
            g_lo, g_hi = self.cfg.vin_drop_gain_range
            f_lo, f_hi = self.cfg.friction_scale_range
            self.vin[env_ids] = torch.empty((n, 1), device=self.device, dtype=self.dtype).uniform_(v_lo, v_hi)
            self.vin_drop_gain[env_ids] = torch.empty((n, 1), device=self.device, dtype=self.dtype).uniform_(g_lo, g_hi)
            self.friction_scale[env_ids] = torch.empty((n, 1), device=self.device, dtype=self.dtype).uniform_(f_lo, f_hi)
            if self.max_lag > self.min_lag:
                self._lag_steps[env_ids] = torch.randint(
                    self.min_lag, self.max_lag + 1, (n,), device=self.device, dtype=torch.long
                )
            else:
                self._lag_steps[env_ids] = self.min_lag
        else:
            v_nom = 0.5 * (self.cfg.vin_range[0] + self.cfg.vin_range[1])
            self.vin[env_ids] = v_nom
            self.vin_drop_gain[env_ids] = 0.0
            self.friction_scale[env_ids] = 1.0
            self._lag_steps[env_ids] = self.min_lag

        self.prev_torque[env_ids] = 0.0
        self.last_effective_vin[env_ids] = self.vin[env_ids]

        if init_pos is not None:
            self._cmd_buffer[:, env_ids, :] = init_pos.unsqueeze(0)
        else:
            self._cmd_buffer[:, env_ids, :] = 0.0

    def apply_command_delay(self, target_pos: torch.Tensor) -> torch.Tensor:
        """Push newest target position into ring buffer and return delayed target."""
        self._ptr = (self._ptr + 1) % self._buf_len
        self._cmd_buffer[self._ptr] = target_pos
        read_idx = (self._ptr - self._lag_steps) % self._buf_len
        return self._cmd_buffer[read_idx, self._env_arange]

    def compute_effective_voltage(self) -> torch.Tensor:
        """Battery voltage after load-dependent sag across all joints in each env."""
        total_load = torch.abs(self.prev_torque).sum(dim=-1, keepdim=True)
        v_eff = self.vin - self.vin_drop_gain * total_load
        return torch.clamp(v_eff, min=self.cfg.vin_min)

    def compute_friction_budget(self, motor_torque: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        """Velocity-independent (Coulomb + Stribeck + load) friction budget scaled by DR."""
        stribeck_ratio = joint_vel / self.stribeck_vel
        stribeck_coeff = torch.exp(-(stribeck_ratio * stribeck_ratio))
        base = (
            self.friction_base
            + self.friction_stribeck * stribeck_coeff
            + self.friction_load_coeff * torch.abs(motor_torque)
        )
        return base * self.friction_scale

    def compute_torque(
        self,
        target_pos: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        use_delay: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute applied joint torques ``(N, J)`` and effective targets ``(N, J)``."""
        cmd_pos = self.apply_command_delay(target_pos) if use_delay else target_pos

        v_eff = self.compute_effective_voltage()
        self.last_effective_vin = v_eff

        # Firmware proportional position loop mapped to PWM duty cycle
        duty = torch.clamp(self.cfg.kp_fw * self.cfg.kp_to_duty * (cmd_pos - joint_pos), min=-1.0, max=1.0)
        voltage = torch.clamp(duty * v_eff, min=-self.max_voltage, max=self.max_voltage)

        # Motor current & supply current limit (metal-gear XL330-M288-T-MG = 1.0 A)
        current = (voltage - self.ke * joint_vel) / self.R
        current = torch.clamp(current, min=-self.current_limit, max=self.current_limit)
        motor_torque = self.kt * current

        # Friction (scaled Coulomb/Stribeck/load + nominal viscous damping)
        friction_budget = self.compute_friction_budget(motor_torque, joint_vel)
        vel_sign = torch.tanh(self.cfg.stiction_tanh_gain * joint_vel)
        friction_torque = friction_budget * vel_sign + self.viscous_damping * joint_vel

        net_torque = motor_torque - friction_torque
        net_torque = torch.clamp(net_torque, min=-self.torque_limit, max=self.torque_limit)
        self.prev_torque = net_torque.detach()
        return net_torque, cmd_pos


def make_isaaclab_bam_actuator_cfg(**kwargs):
    """Build an Isaac Lab ``ActuatorBaseCfg`` subclass wrapping ``BamM6Core``.

    Kept inside a factory function so importing this module does not require
    Isaac Sim / Isaac Lab to be installed locally.
    """
    from isaaclab.actuators import ActuatorBase, ActuatorBaseCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.types import ArticulationActions

    class BamM6Actuator(ActuatorBase):
        """Isaac Lab explicit-torque actuator using ``BamM6Core``."""

        def __init__(self, cfg, *args, **kwargs_inner) -> None:
            import inspect

            sig = inspect.signature(ActuatorBase.__init__)
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if accepts_var_kw:
                filtered_kw = kwargs_inner
            else:
                valid = set(sig.parameters.keys()) - {"self", "cfg"}
                filtered_kw = {k: v for k, v in kwargs_inner.items() if k in valid}
            super().__init__(cfg, *args, **filtered_kw)

            core_cfg = BamM6CoreCfg(
                kp_fw=cfg.kp_fw,
                kp_to_duty=cfg.kp_to_duty,
                vin_range=cfg.vin_range,
                vin_drop_gain_range=cfg.vin_drop_gain_range,
                vin_min=cfg.vin_min,
                friction_scale_range=cfg.friction_scale_range,
                delay_min_lag=cfg.delay_min_lag,
                delay_max_lag=cfg.delay_max_lag,
                use_metal_gears=cfg.use_metal_gears,
            )
            self._core = BamM6Core(
                num_envs=self._num_envs,
                joint_names=self.joint_names,
                cfg=core_cfg,
                device=self._device,
            )
            self._needs_buf_seed = torch.ones((self._num_envs,), dtype=torch.bool, device=self._device)
            # Zero out implicit PD gains if present so torque comes purely from BAM
            if hasattr(self, "stiffness") and isinstance(self.stiffness, torch.Tensor):
                self.stiffness.zero_()
            if hasattr(self, "damping") and isinstance(self.damping, torch.Tensor):
                self.damping.zero_()

        def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None, env_mask: torch.Tensor | None = None) -> None:
            if env_ids is None or isinstance(env_ids, slice):
                if env_mask is not None:
                    env_ids_t = torch.nonzero(env_mask, as_tuple=False).squeeze(-1).to(device=self._device, dtype=torch.long)
                else:
                    env_ids_t = None
            elif isinstance(env_ids, torch.Tensor):
                env_ids_t = env_ids.to(device=self._device, dtype=torch.long)
            else:
                env_ids_t = torch.tensor(list(env_ids), device=self._device, dtype=torch.long)
            self._core.reset(env_ids=env_ids_t, randomize=True)
            if env_ids_t is None:
                self._needs_buf_seed.fill_(True)
            elif env_ids_t.numel() > 0:
                self._needs_buf_seed[env_ids_t] = True

        def compute(
            self,
            control_action: ArticulationActions,
            joint_pos: torch.Tensor,
            joint_vel: torch.Tensor,
        ) -> ArticulationActions:
            target_pos = (
                control_action.joint_positions
                if control_action.joint_positions is not None
                else joint_pos
            )
            # Seed the delay buffer with actual current joint_pos on the first step after reset,
            # so delayed commands don't slam from 0.0 rad -> crouch pose and kick the robot airborne!
            if self._needs_buf_seed.any():
                seed_ids = torch.nonzero(self._needs_buf_seed, as_tuple=False).squeeze(-1)
                self._core._cmd_buffer[:, seed_ids, :] = joint_pos[seed_ids].unsqueeze(0)
                self._needs_buf_seed[seed_ids] = False
            torque, cmd_pos = self._core.compute_torque(target_pos, joint_pos, joint_vel, use_delay=True)
            self.computed_effort = torque
            self.applied_effort = self._clip_effort(torque) if hasattr(self, "_clip_effort") else torque
            control_action.joint_efforts = self.applied_effort
            control_action.joint_positions = cmd_pos
            control_action.joint_velocities = None
            return control_action

    @configclass
    class BamM6ActuatorCfg(ActuatorBaseCfg):
        class_type: type = BamM6Actuator
        stiffness: float = 0.0
        damping: float = 0.0
        kp_fw: float = 200.0
        kp_to_duty: float = 0.004
        vin_range: tuple[float, float] = (6.5, 8.2)
        vin_drop_gain_range: tuple[float, float] = (0.0, 0.2)
        vin_min: float = 6.0
        friction_scale_range: tuple[float, float] = (0.8, 1.2)
        delay_min_lag: int = 3
        delay_max_lag: int = 6
        use_metal_gears: bool = True

    import dataclasses

    valid_fields = {f.name for f in dataclasses.fields(BamM6ActuatorCfg)}
    # Map legacy limit names to Isaac Lab 3.1 field names if present
    effort_val = kwargs.pop("actuator_effort_limit", None)
    if effort_val is None:
        effort_val = kwargs.pop("effort_limit_sim", kwargs.pop("effort_limit", None))
    if effort_val is not None:
        for candidate in ("actuator_effort_limit", "effort_limit_sim", "effort_limit"):
            if candidate in valid_fields:
                kwargs[candidate] = effort_val
                break
    filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
    return BamM6ActuatorCfg(**filtered)
