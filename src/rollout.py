from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from src.config import PolicyConfig
from src.backbone import DenoisingTransformer
from src.policy import DenoisingPolicy
from src.diffusion import AbsorbingDiffusion
from src.reward import GPT2RewardModel


@dataclass
class Trajectory:
    states_xt: list[torch.LongTensor] = field(default_factory=list)
    masks: list[torch.BoolTensor] = field(default_factory=list)
    actions: list[torch.BoolTensor] = field(default_factory=list)
    log_probs: list[torch.Tensor] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    terminal_reward: Optional[torch.Tensor] = None
    episode_lengths: Optional[torch.Tensor] = None


class RolloutGenerator:
    def __init__(
        self,
        backbone: DenoisingTransformer,
        policy: DenoisingPolicy,
        diffusion: AbsorbingDiffusion,
        reward_model: GPT2RewardModel,
        config: PolicyConfig,
        device: torch.device,
    ):
        self.backbone = backbone
        self.policy = policy
        self.diffusion = diffusion
        self.reward_model = reward_model
        self.config = config
        self.device = device

    @torch.no_grad()
    def generate_rollouts(self, batch_size: int, seq_len: int) -> Trajectory:
        traj = Trajectory()
        mask_id = self.diffusion.mask_token_id

        x_t = torch.full(
            (batch_size, seq_len), mask_id, dtype=torch.long, device=self.device
        )
        mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=self.device)
        done = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        ep_lengths = torch.zeros(batch_size, dtype=torch.long, device=self.device)

        for step in range(self.config.max_denoising_steps):
            if done.all():
                break

            traj.states_xt.append(x_t.clone())
            traj.masks.append(mask.clone())
            traj.steps.append(step)

            mask_ratio = mask.float().mean(dim=-1)
            t_equiv = self.diffusion.mask_ratio_to_timestep(mask_ratio)
            t_equiv = t_equiv.clamp(min=1)

            logits, hidden = self.backbone(x_t, t_equiv, return_hidden=True)
            unmask_probs, value = self.policy(hidden, mask & ~done.unsqueeze(1), step)
            actions, log_probs = self.policy.sample_actions(
                unmask_probs, mask & ~done.unsqueeze(1)
            )

            temperature = getattr(self.config, "temperature", 1.0)
            if temperature <= 0.0:
                predicted_tokens = logits.argmax(dim=-1)
            else:
                predicted_tokens = torch.multinomial(
                    torch.softmax(logits.view(-1, logits.size(-1)) / temperature, dim=-1), 1
                ).view(logits.shape[:-1])
            x_t = x_t.clone()
            x_t[actions] = predicted_tokens[actions]
            mask = mask & ~actions

            ep_lengths[~done] += 1
            done = done | (~mask.any(dim=-1))

            traj.actions.append(actions)
            traj.log_probs.append(log_probs)
            traj.values.append(value)

        # Force-unmask any remaining positions
        if mask.any():
            mask_ratio = mask.float().mean(dim=-1)
            t_equiv = self.diffusion.mask_ratio_to_timestep(mask_ratio).clamp(min=1)
            logits = self.backbone(x_t, t_equiv)
            temperature = getattr(self.config, "temperature", 1.0)
            if temperature <= 0.0:
                predicted_tokens = logits.argmax(dim=-1)
            else:
                predicted_tokens = torch.multinomial(
                    torch.softmax(logits.view(-1, logits.size(-1)) / temperature, dim=-1), 1
                ).view(logits.shape[:-1])
            x_t[mask] = predicted_tokens[mask]

        reward = self.reward_model.score(x_t)
        traj.terminal_reward = reward
        traj.episode_lengths = ep_lengths

        return traj

    @torch.no_grad()
    def generate_samples(
        self, batch_size: int, seq_len: int, deterministic: bool = False
    ) -> torch.LongTensor:
        mask_id = self.diffusion.mask_token_id
        x_t = torch.full(
            (batch_size, seq_len), mask_id, dtype=torch.long, device=self.device
        )
        mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=self.device)

        for step in range(self.config.max_denoising_steps):
            if not mask.any():
                break

            mask_ratio = mask.float().mean(dim=-1)
            t_equiv = self.diffusion.mask_ratio_to_timestep(mask_ratio).clamp(min=1)
            logits, hidden = self.backbone(x_t, t_equiv, return_hidden=True)
            unmask_probs, _ = self.policy(hidden, mask, step)

            if deterministic:
                num_to_unmask = (
                    (mask.float().sum(dim=-1) * 0.1).ceil().long().clamp(min=1)
                )
                for b in range(batch_size):
                    masked_pos = mask[b].nonzero(as_tuple=True)[0]
                    if len(masked_pos) == 0:
                        continue
                    probs = unmask_probs[b, masked_pos]
                    k = min(num_to_unmask[b].item(), len(masked_pos))
                    _, top_idx = probs.topk(k)
                    positions = masked_pos[top_idx]
                    x_t[b, positions] = logits[b, positions].argmax(dim=-1)
                    mask[b, positions] = False
            else:
                actions, _ = self.policy.sample_actions(unmask_probs, mask)
                temperature = getattr(self.config, "temperature", 1.0)
                if temperature <= 0.0:
                    predicted_tokens = logits.argmax(dim=-1)
                else:
                    predicted_tokens = torch.multinomial(
                        torch.softmax(logits.view(-1, logits.size(-1)) / temperature, dim=-1), 1
                    ).view(logits.shape[:-1])
                x_t[actions] = predicted_tokens[actions]
                mask = mask & ~actions

        if mask.any():
            mask_ratio = mask.float().mean(dim=-1)
            t_equiv = self.diffusion.mask_ratio_to_timestep(mask_ratio).clamp(min=1)
            logits = self.backbone(x_t, t_equiv)
            temperature = getattr(self.config, "temperature", 1.0)
            if temperature <= 0.0:
                predicted_tokens = logits.argmax(dim=-1)
            else:
                predicted_tokens = torch.multinomial(
                    torch.softmax(logits.view(-1, logits.size(-1)) / temperature, dim=-1), 1
                ).view(logits.shape[:-1])
            x_t[mask] = predicted_tokens[mask]

        return x_t
