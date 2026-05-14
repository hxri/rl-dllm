#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import torch
import yaml
from transformers import GPT2Tokenizer

from src.config import ModelConfig, DiffusionConfig, PolicyConfig, PPOConfig
from src.backbone import DenoisingTransformer
from src.policy import DenoisingPolicy
from src.diffusion import AbsorbingDiffusion
from src.reward import GPT2RewardModel
from src.rollout import RolloutGenerator
from src.ppo import PPOTrainer
from src.train_utils import save_checkpoint, load_checkpoint, Logger
from src.eval_utils import decode_and_display, compute_reward_stats


def make_config(cfg: dict, cls):
    return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rl_train.yaml")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_cfg = make_config(cfg["model"], ModelConfig)
    diff_cfg = make_config(cfg["diffusion"], DiffusionConfig)
    policy_cfg = make_config(cfg["policy"], PolicyConfig)
    ppo_cfg = make_config(cfg["ppo"], PPOConfig)

    use_amp = cfg.get("use_amp", False)
    compile_model = cfg.get("compile_model", False)

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    print(f"AMP: {use_amp}, torch.compile: {compile_model}")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    backbone = DenoisingTransformer(model_cfg).to(device)
    backbone_ckpt = cfg.get("backbone_checkpoint", "checkpoints/backbone/best.pt")
    if os.path.exists(backbone_ckpt):
        load_checkpoint(backbone_ckpt, backbone, device=device)
        print(f"Loaded backbone from {backbone_ckpt}")
    else:
        print(f"WARNING: No backbone checkpoint at {backbone_ckpt}, using random init")

    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    if compile_model and hasattr(torch, "compile"):
        print("Compiling backbone with torch.compile...")
        backbone = torch.compile(backbone)

    policy = DenoisingPolicy(policy_cfg, model_cfg.hidden_dim).to(device)
    diffusion = AbsorbingDiffusion(diff_cfg, model_cfg.mask_token_id)

    reward_model = GPT2RewardModel(device)
    if use_amp:
        reward_model.model = reward_model.model.half()

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    policy_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Policy parameters: {policy_params:,}")

    optimizer = torch.optim.AdamW(policy.parameters(), lr=ppo_cfg.lr)
    rollout_gen = RolloutGenerator(
        backbone, policy, diffusion, reward_model, policy_cfg, device
    )
    ppo_trainer = PPOTrainer(policy, backbone, diffusion, ppo_cfg, optimizer)
    ppo_trainer.use_amp = use_amp
    logger = Logger("outputs/logs/rl_train")

    best_mean_reward = float("-inf")

    for iteration in range(1, ppo_cfg.num_iterations + 1):
        policy.train()
        trajectory = rollout_gen.generate_rollouts(
            ppo_cfg.rollout_batch_size, model_cfg.max_seq_len
        )

        stats = ppo_trainer.update(trajectory)

        mean_reward = trajectory.terminal_reward.mean().item()
        mean_ep_len = trajectory.episode_lengths.float().mean().item()

        logger.log(
            {
                "mean_reward": mean_reward,
                "mean_ep_length": mean_ep_len,
                **stats,
            },
            iteration,
        )

        if iteration % ppo_cfg.eval_every == 0:
            policy.eval()
            samples = rollout_gen.generate_samples(
                batch_size=64, seq_len=model_cfg.max_seq_len
            )
            eval_rewards = reward_model.score(samples)
            reward_stats = compute_reward_stats(eval_rewards)
            logger.log(
                {f"eval_{k}": v for k, v in reward_stats.items()},
                iteration,
            )
            texts = decode_and_display(samples, tokenizer, num_display=3)
            for i, t in enumerate(texts):
                logger.log_text(f"sample_{i}", t, iteration)

            if reward_stats["mean"] > best_mean_reward:
                best_mean_reward = reward_stats["mean"]
                save_checkpoint(
                    "checkpoints/policy/best.pt", policy, optimizer, iteration,
                    mean_reward=best_mean_reward,
                )

        if iteration % ppo_cfg.save_every == 0:
            save_checkpoint(
                f"checkpoints/policy/iter_{iteration}.pt",
                policy, optimizer, iteration,
            )

    save_checkpoint(
        "checkpoints/policy/final.pt", policy, optimizer, ppo_cfg.num_iterations,
    )
    print(f"RL training complete. Best mean reward: {best_mean_reward:.4f}")


if __name__ == "__main__":
    main()
