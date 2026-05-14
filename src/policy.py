import math

import torch
import torch.nn as nn


class SinusoidalStepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, step: torch.LongTensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=step.device).float() / half
        )
        args = step.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DenoisingPolicy(nn.Module):
    def __init__(self, config, backbone_hidden_dim: int):
        super().__init__()
        self.config = config
        step_embed_dim = 64

        self.step_embed = SinusoidalStepEmbedding(step_embed_dim)
        self.step_proj = nn.Linear(step_embed_dim, backbone_hidden_dim)

        self.policy_head = nn.Sequential(
            nn.Linear(backbone_hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )

        self.value_head = nn.Sequential(
            nn.Linear(backbone_hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.BoolTensor,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = hidden_states.shape[0]
        device = hidden_states.device

        step_t = torch.tensor([step], device=device, dtype=torch.long).expand(B)
        step_emb = self.step_proj(self.step_embed(step_t))  # (B, H)
        h = hidden_states + step_emb.unsqueeze(1)

        unmask_logits = self.policy_head(h).squeeze(-1)  # (B, L)
        unmask_logits = unmask_logits.masked_fill(~mask, float("-inf"))
        unmask_probs = torch.sigmoid(unmask_logits)
        unmask_probs = unmask_probs * mask.float()

        value = self.value_head(h).squeeze(-1)  # (B, L)
        mask_counts = mask.float().sum(dim=-1).clamp(min=1)
        value = (value * mask.float()).sum(dim=-1) / mask_counts  # (B,)

        return unmask_probs, value

    def sample_actions(
        self,
        unmask_probs: torch.Tensor,
        mask: torch.BoolTensor,
    ) -> tuple[torch.BoolTensor, torch.Tensor]:
        B, L = unmask_probs.shape
        device = unmask_probs.device

        probs_clamped = unmask_probs.clamp(1e-7, 1.0 - 1e-7)
        actions = torch.bernoulli(probs_clamped).bool() & mask

        num_masked = mask.float().sum(dim=-1)  # (B,)
        min_unmask = (num_masked * self.config.min_unmask_ratio).ceil().long().clamp(min=1)
        max_unmask = (num_masked * self.config.max_unmask_ratio).ceil().long().clamp(min=1)

        for b in range(B):
            selected = actions[b].sum()
            if selected < min_unmask[b]:
                masked_positions = mask[b].nonzero(as_tuple=True)[0]
                probs_at_masked = probs_clamped[b, masked_positions]
                _, top_idx = probs_at_masked.topk(
                    min(min_unmask[b].item(), len(masked_positions))
                )
                actions[b] = False
                actions[b, masked_positions[top_idx]] = True
            elif selected > max_unmask[b]:
                selected_positions = actions[b].nonzero(as_tuple=True)[0]
                probs_at_selected = probs_clamped[b, selected_positions]
                _, top_idx = probs_at_selected.topk(max_unmask[b].item())
                actions[b] = False
                actions[b, selected_positions[top_idx]] = True

        log_probs = torch.zeros(B, device=device)
        for b in range(B):
            masked_pos = mask[b]
            p = probs_clamped[b, masked_pos]
            a = actions[b, masked_pos].float()
            lp = a * torch.log(p) + (1 - a) * torch.log(1 - p)
            log_probs[b] = lp.mean() if lp.numel() > 0 else torch.tensor(0.0, device=device)

        return actions, log_probs

    def evaluate_actions(
        self,
        hidden_states: torch.Tensor,
        mask: torch.BoolTensor,
        step: int,
        actions: torch.BoolTensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unmask_probs, value = self.forward(hidden_states, mask, step)
        probs_clamped = unmask_probs.clamp(1e-7, 1.0 - 1e-7)

        B = hidden_states.shape[0]
        device = hidden_states.device
        log_probs_list: list[torch.Tensor] = []
        entropy_list: list[torch.Tensor] = []

        for b in range(B):
            masked_pos = mask[b]
            p = probs_clamped[b, masked_pos]
            a = actions[b, masked_pos].float()
            lp = a * torch.log(p) + (1 - a) * torch.log(1 - p)
            if lp.numel() > 0:
                log_probs_list.append(lp.mean())
            else:
                log_probs_list.append(torch.zeros((), device=device))
            ent = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
            if ent.numel() > 0:
                entropy_list.append(ent.mean())
            else:
                entropy_list.append(torch.zeros((), device=device))

        log_probs = torch.stack(log_probs_list, dim=0)
        entropy = torch.stack(entropy_list, dim=0)

        return log_probs, value, entropy
