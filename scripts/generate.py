#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json

import torch
import yaml
from transformers import GPT2Tokenizer

from src.config import ModelConfig, DiffusionConfig, PolicyConfig
from src.backbone import DenoisingTransformer
from src.policy import DenoisingPolicy
from src.diffusion import AbsorbingDiffusion
from src.reward import GPT2RewardModel
from src.rollout import RolloutGenerator
from src.train_utils import load_checkpoint
from src.eval_utils import (
    decode_and_display,
    compute_reward_stats,
    distinct_n,
    self_bleu,
)


def make_config(cfg: dict, cls):
    return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def generate_baseline_cosine(backbone, diffusion, reward_model, batch_size, seq_len, num_steps, device):
    mask_id = diffusion.mask_token_id
    x_t = torch.full((batch_size, seq_len), mask_id, dtype=torch.long, device=device)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)

    for step in range(num_steps):
        if not mask.any():
            break
        progress = (step + 1) / num_steps
        target_mask_ratio = max(0.0, 1.0 - progress)
        current_ratio = mask.float().mean(dim=-1)

        mask_ratio = mask.float().mean(dim=-1)
        t_equiv = diffusion.mask_ratio_to_timestep(mask_ratio).clamp(min=1)
        logits = backbone(x_t, t_equiv)

        for b in range(batch_size):
            masked_pos = mask[b].nonzero(as_tuple=True)[0]
            if len(masked_pos) == 0:
                continue
            num_to_reveal = max(
                1,
                int(len(masked_pos) - target_mask_ratio * seq_len),
            )
            probs = logits[b, masked_pos].softmax(dim=-1).max(dim=-1).values
            _, top_idx = probs.topk(min(num_to_reveal, len(masked_pos)))
            positions = masked_pos[top_idx]
            x_t[b, positions] = logits[b, positions].argmax(dim=-1)
            mask[b, positions] = False

    if mask.any():
        mask_ratio = mask.float().mean(dim=-1)
        t_equiv = diffusion.mask_ratio_to_timestep(mask_ratio).clamp(min=1)
        logits = backbone(x_t, t_equiv)
        x_t[mask] = logits.argmax(dim=-1)[mask]

    rewards = reward_model.score(x_t)
    return x_t, rewards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rl_train.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_cfg = make_config(cfg["model"], ModelConfig)
    diff_cfg = make_config(cfg["diffusion"], DiffusionConfig)
    policy_cfg = make_config(cfg["policy"], PolicyConfig)

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    backbone = DenoisingTransformer(model_cfg).to(device)
    diffusion = AbsorbingDiffusion(diff_cfg, model_cfg.mask_token_id)
    reward_model = GPT2RewardModel(device)

    backbone_ckpt = cfg.get("backbone_checkpoint", "checkpoints/backbone/best.pt")
    if os.path.exists(backbone_ckpt):
        load_checkpoint(backbone_ckpt, backbone, device=device)
    backbone.eval()

    if args.baseline:
        print("=== Baseline (cosine schedule, confidence-based unmasking) ===")
        with torch.no_grad():
            samples, rewards = generate_baseline_cosine(
                backbone, diffusion, reward_model,
                args.num_samples, model_cfg.max_seq_len, 50, device,
            )
    else:
        print("=== RL Policy ===")
        policy = DenoisingPolicy(policy_cfg, model_cfg.hidden_dim).to(device)
        policy_ckpt = "checkpoints/policy/best.pt"
        if os.path.exists(policy_ckpt):
            load_checkpoint(policy_ckpt, policy, device=device)
        policy.eval()

        rollout_gen = RolloutGenerator(
            backbone, policy, diffusion, reward_model, policy_cfg, device,
        )
        with torch.no_grad():
            samples = rollout_gen.generate_samples(
                args.num_samples, model_cfg.max_seq_len, deterministic=True,
            )
            rewards = reward_model.score(samples)

    reward_stats = compute_reward_stats(rewards)
    print(f"\nReward stats: {reward_stats}")

    texts = decode_and_display(samples, tokenizer, num_display=10)

    print(f"\nDistinct-1: {distinct_n(texts, 1):.4f}")
    print(f"Distinct-2: {distinct_n(texts, 2):.4f}")
    print(f"Distinct-3: {distinct_n(texts, 3):.4f}")

    if len(texts) >= 2:
        print(f"Self-BLEU-4: {self_bleu(texts, 4):.4f}")

    os.makedirs("outputs/samples", exist_ok=True)
    output = {
        "reward_stats": reward_stats,
        "samples": texts,
    }
    mode = "baseline" if args.baseline else "rl_policy"
    with open(f"outputs/samples/{mode}_samples.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to outputs/samples/{mode}_samples.json")


if __name__ == "__main__":
    main()
