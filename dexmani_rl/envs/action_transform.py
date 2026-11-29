"""Conversions between normalized policy actions and executable joint targets."""

from typing import Any

import torch


def joint_limits(limits: Any, action_dim: int, device) -> torch.Tensor:
    value = torch.as_tensor(limits, device=device, dtype=torch.float32)
    if value.shape != (action_dim, 2):
        raise ValueError(f"Expected joint limits [{action_dim}, 2], got {tuple(value.shape)}")
    if not torch.isfinite(value).all() or not (value[:, 0] <= value[:, 1]).all():
        raise ValueError("Joint limits must be finite with lower <= upper")
    return value


def joint_targets(window: torch.Tensor, normalizer: Any, limits: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Return requested and limit-clamped physical joint targets."""
    requested = normalizer.unnormalize(window)
    bounds = torch.as_tensor(limits, device=requested.device)
    executable = requested.clamp(bounds[:, 0], bounds[:, 1])
    return requested, executable


def executable_actions(window: torch.Tensor, normalizer: Any, limits: Any) -> torch.Tensor:
    """Express the actually executable action in the critic's normalized coordinates."""
    _, executable = joint_targets(window, normalizer, limits)
    return normalizer.normalize(executable)
