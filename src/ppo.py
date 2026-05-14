import torch
import torch.nn as nn

from src.config import PPOConfig
from src.backbone import DenoisingTransformer
from src.policy import DenoisingPolicy
from src.rollout import Trajectory
from src.diffusion import AbsorbingDiffusion


def compute_gae(
    rewards: list[torch.Tensor],
    values: list[torch.Tensor],
    gamma: float,
    gae_lambda: float,
    done_at_step: torch.BoolTensor,
    episode_lengths: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_steps = len(values)
    B = values[0].shape[0]
    device = values[0].device

    advantages = torch.zeros(num_steps, B, device=device)
    returns = torch.zeros(num_steps, B, device=device)

    reward_per_step = []
    for s in range(num_steps):
        r = torch.zeros(B, device=device)
        if s == num_steps - 1:
            r = rewards
        reward_per_step.append(r)

    last_gae = torch.zeros(B, device=device)
    for s in reversed(range(num_steps)):
        if s == num_steps - 1:
            next_value = torch.zeros(B, device=device)
        else:
            next_value = values[s + 1]
        delta = reward_per_step[s] + gamma * next_value - values[s]
        last_gae = delta + gamma * gae_lambda * last_gae
        advantages[s] = last_gae
        returns[s] = advantages[s] + values[s]

    return advantages, returns


class PPOTrainer:
    def __init__(
        self,
        policy: DenoisingPolicy,
        backbone: DenoisingTransformer,
        diffusion: AbsorbingDiffusion,
        config: PPOConfig,
        optimizer: torch.optim.Optimizer,
    ):
        self.policy = policy
        self.backbone = backbone
        self.diffusion = diffusion
        self.config = config
        self.optimizer = optimizer
        self.use_amp = False
        self.scaler = torch.cuda.amp.GradScaler(enabled=False)

    def update(self, trajectory: Trajectory) -> dict[str, float]:
        num_steps = len(trajectory.values)
        B = trajectory.values[0].shape[0]
        device = trajectory.values[0].device

        values_list = [v.detach() for v in trajectory.values]
        advantages, returns = compute_gae(
            trajectory.terminal_reward.detach(),
            values_list,
            self.config.gamma,
            self.config.gae_lambda,
            done_at_step=None,
            episode_lengths=trajectory.episode_lengths,
        )

        old_log_probs = [lp.detach() for lp in trajectory.log_probs]

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        num_updates = 0

        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler(enabled=True)

        for epoch in range(self.config.ppo_epochs):
            for s in range(num_steps):
                x_t = trajectory.states_xt[s]
                mask = trajectory.masks[s]
                actions = trajectory.actions[s]
                step_idx = trajectory.steps[s]

                mask_ratio = mask.float().mean(dim=-1)
                t_equiv = self.diffusion.mask_ratio_to_timestep(mask_ratio).clamp(min=1)

                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    _, hidden = self.backbone(x_t, t_equiv, return_hidden=True)

                new_log_probs, new_values, entropy = self.policy.evaluate_actions(
                    hidden.detach(), mask, step_idx, actions
                )

                adv = advantages[s]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                log_ratio = (new_log_probs - old_log_probs[s]).clamp(-5.0, 5.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv
                surr2 = torch.clamp(
                    ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps
                ) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (new_values - returns[s]).pow(2).mean()

                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + self.config.value_loss_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.config.max_grad_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += (-entropy_loss).item()
                total_approx_kl += approx_kl
                num_updates += 1

        n = max(num_updates, 1)
        return {
            "policy_loss": total_policy_loss / n,
            "value_loss": total_value_loss / n,
            "entropy": total_entropy / n,
            "approx_kl": total_approx_kl / n,
        }
