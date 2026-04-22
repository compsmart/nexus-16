from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class AMMConfig:
    n_slots: int = 256
    d_key: int = 128
    d_value: int = 256
    top_k_read: int = 5


class AssociativeMemoryModule(nn.Module):
    def __init__(self, config: AMMConfig | None = None, **kwargs):
        super().__init__()
        if config is None:
            config = AMMConfig(**kwargs)
        self.config = config
        keys = torch.randn(config.n_slots, config.d_key)
        self.register_buffer("keys", F.normalize(keys, dim=-1))
        self.register_buffer("values", torch.zeros(config.n_slots, config.d_value))
        self.register_buffer("usage", torch.zeros(config.n_slots))
        self.write_key_proj = nn.Linear(config.d_value, config.d_key)
        self.write_value_proj = nn.Linear(config.d_value, config.d_value)
        self.read_key_proj = nn.Linear(config.d_value, config.d_key)
        self.write_gate_net = nn.Sequential(nn.Linear(config.d_value, 1), nn.Sigmoid())

    @torch.no_grad()
    def write(
        self,
        hsm_output: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
        *,
        force: bool = False,
    ) -> torch.Tensor:
        if hsm_output.ndim == 1:
            hsm_output = hsm_output.unsqueeze(0)
        input_embedding = hsm_output if input_embedding is None else input_embedding
        if input_embedding.ndim == 1:
            input_embedding = input_embedding.unsqueeze(0)
        gates = self.write_gate_net(hsm_output).squeeze(-1)
        write_mask = (gates >= 0.5) | force
        written_slots = []
        for row, should_write in enumerate(write_mask.tolist()):
            if not should_write:
                written_slots.append(torch.tensor(-1, device=hsm_output.device))
                continue
            key = F.normalize(self.write_key_proj(hsm_output[row]), dim=-1)
            value = self.write_value_proj(input_embedding[row])
            sims = self.keys @ key
            best = int(torch.argmax(sims).item())
            if sims[best] < 0.35:
                best = int(torch.argmin(self.usage).item())
            self.keys[best] = key.detach().to(self.keys.device)
            self.values[best] = value.detach().to(self.values.device)
            self.usage[best] += 1
            written_slots.append(torch.tensor(best, device=hsm_output.device))
        return torch.stack(written_slots)

    def read(self, query_embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.unsqueeze(0)
        query_key = F.normalize(self.read_key_proj(query_embedding), dim=-1)
        keys = F.normalize(self.keys, dim=-1)
        sims = query_key @ keys.T
        top_k = min(self.config.top_k_read, self.config.n_slots)
        scores, indices = torch.topk(sims, k=top_k, dim=-1)
        weights = torch.softmax(scores, dim=-1)
        selected_values = self.values[indices]
        value = torch.sum(weights.unsqueeze(-1) * selected_values, dim=1)
        return value, indices, weights

    def freeze_write_projections(self) -> None:
        for module in (self.write_key_proj, self.write_value_proj):
            for param in module.parameters():
                param.requires_grad = False
