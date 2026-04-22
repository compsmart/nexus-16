from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm


@dataclass(slots=True)
class HSMState:
    position: torch.Tensor
    frame: torch.Tensor


@dataclass(slots=True)
class HSMConfig:
    d_model: int = 256
    n_layers: int = 2
    metric_hidden: int = 128
    scale_net_hidden: int = 128
    scale_net_depth: int = 2
    generator_scale: float = 0.01


class MetricNetwork(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.d_model = d_model
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(d_model, hidden)),
            nn.SiLU(),
            spectral_norm(nn.Linear(hidden, d_model * d_model)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_shape = x.shape[:-1]
        matrix = self.net(x).reshape(*batch_shape, self.d_model, self.d_model)
        return 0.5 * (matrix - matrix.transpose(-1, -2))


class ScaleNet(nn.Module):
    def __init__(self, d_model: int, hidden: int, depth: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = d_model
        for _ in range(max(1, depth - 1)):
            layers.extend([nn.Linear(in_dim, hidden), nn.SiLU()])
            in_dim = hidden
        layers.extend([nn.Linear(in_dim, 1), nn.Softplus()])
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).clamp_min(1e-6)


def cayley_transform(A: torch.Tensor) -> torch.Tensor:
    d_model = A.shape[-1]
    eye = torch.eye(d_model, dtype=A.dtype, device=A.device)
    eye = eye.expand(*A.shape[:-2], d_model, d_model)
    return torch.linalg.solve(eye - A, eye + A)


def combine_transforms(
    left: tuple[torch.Tensor, torch.Tensor], right: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    left_R, left_v = left
    right_R, right_v = right
    return left_R @ right_R, left_v + (left_R @ right_v.unsqueeze(-1)).squeeze(-1)


class HolonomicSequenceModel(nn.Module):
    def __init__(self, config: HSMConfig | None = None, **kwargs):
        super().__init__()
        if config is None:
            config = HSMConfig(**kwargs)
        self.config = config
        self.d_model = config.d_model
        self.metric_net = MetricNetwork(config.d_model, config.metric_hidden)
        self.scale_net = ScaleNet(config.d_model, config.scale_net_hidden, config.scale_net_depth)
        self.readout = nn.Linear(config.d_model, config.d_model)

    def initial_state(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> HSMState:
        position = torch.zeros(batch_size, self.d_model, device=device, dtype=dtype)
        frame = torch.eye(self.d_model, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        return HSMState(position=position, frame=frame)

    def token_transform(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.scale_net(x).unsqueeze(-1)
        generator = self.metric_net(x) * scale * self.config.generator_scale
        rotation = cayley_transform(generator)
        transport_delta = (rotation @ x.unsqueeze(-1)).squeeze(-1)
        return rotation, transport_delta

    def forward(
        self,
        x: torch.Tensor,
        state: HSMState | None = None,
        *,
        return_sequence: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, HSMState]:
        if x.ndim != 3:
            raise ValueError("HSM input must have shape (batch, sequence, d_model)")
        batch, _, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d_model}")
        state = state or self.initial_state(batch, device=x.device, dtype=x.dtype)
        positions = []
        position = state.position
        frame = state.frame
        for token in x.unbind(dim=1):
            rotation, _ = self.token_transform(token)
            frame = frame @ rotation
            position = position + (frame @ token.unsqueeze(-1)).squeeze(-1)
            if return_sequence:
                positions.append(self.readout(position))
        final_state = HSMState(position=position, frame=frame)
        if return_sequence:
            return torch.stack(positions, dim=1), final_state
        return self.readout(position), final_state

    def scan_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Associative transform evaluation used to verify scan semantics."""
        if x.ndim != 3:
            raise ValueError("HSM input must have shape (batch, sequence, d_model)")
        transforms = [self.token_transform(token) for token in x.unbind(dim=1)]
        if not transforms:
            return torch.zeros(x.shape[0], self.d_model, device=x.device, dtype=x.dtype)
        acc = transforms[0]
        for transform in transforms[1:]:
            acc = combine_transforms(acc, transform)
        _, value = acc
        return self.readout(value)
