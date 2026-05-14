import math

import torch

from src.config import DiffusionConfig


class AbsorbingDiffusion:
    def __init__(self, config: DiffusionConfig, mask_token_id: int):
        self.T = config.num_timesteps
        self.schedule = config.schedule
        self.mask_token_id = mask_token_id

        self._alphas = torch.tensor(
            [self._compute_mask_ratio(t) for t in range(self.T + 1)]
        )

    def _compute_mask_ratio(self, t: int) -> float:
        if self.schedule == "cosine":
            return 1.0 - math.cos(math.pi / 2.0 * t / self.T)
        elif self.schedule == "linear":
            return t / self.T
        raise ValueError(f"Unknown schedule: {self.schedule}")

    def mask_ratio_at_t(self, t: int) -> float:
        return self._alphas[t].item()

    def q_sample(
        self, x_0: torch.LongTensor, t: torch.LongTensor
    ) -> tuple[torch.LongTensor, torch.BoolTensor]:
        B, L = x_0.shape
        alphas = self._alphas.to(x_0.device)[t]  # (B,)
        rand = torch.rand(B, L, device=x_0.device)
        mask = rand < alphas.unsqueeze(1)  # (B, L)
        x_t = x_0.clone()
        x_t[mask] = self.mask_token_id
        return x_t, mask

    def sample_timesteps(self, batch_size: int) -> torch.LongTensor:
        return torch.randint(1, self.T + 1, (batch_size,))

    def sample_random_mask_ratio(
        self, batch_size: int, min_ratio: float = 0.1, max_ratio: float = 0.9
    ) -> torch.Tensor:
        return torch.rand(batch_size) * (max_ratio - min_ratio) + min_ratio

    def q_sample_with_ratio(
        self, x_0: torch.LongTensor, mask_ratios: torch.Tensor
    ) -> tuple[torch.LongTensor, torch.BoolTensor]:
        B, L = x_0.shape
        rand = torch.rand(B, L, device=x_0.device)
        mask = rand < mask_ratios.to(x_0.device).unsqueeze(1)
        x_t = x_0.clone()
        x_t[mask] = self.mask_token_id
        return x_t, mask

    def mask_ratio_to_timestep(self, mask_ratio: torch.Tensor) -> torch.LongTensor:
        if self.schedule == "cosine":
            t = self.T * (2.0 / math.pi) * torch.acos(1.0 - mask_ratio.clamp(0, 1))
        else:
            t = self.T * mask_ratio.clamp(0, 1)
        return t.round().long().clamp(0, self.T)
