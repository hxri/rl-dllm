#!/usr/bin/env python3
"""Smoke tests for all components."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import GPT2Tokenizer

from src.config import ModelConfig, DiffusionConfig, PolicyConfig, PPOConfig, DataConfig
from src.diffusion import AbsorbingDiffusion
from src.backbone import DenoisingTransformer
from src.policy import DenoisingPolicy
from src.reward import GPT2RewardModel
from src.rollout import RolloutGenerator
from src.ppo import PPOTrainer


DEVICE = torch.device("cpu")
SEQ_LEN = 32
BATCH = 4

# Use a small model for fast tests
SMALL_CFG = ModelConfig(
    hidden_dim=128, num_heads=4, num_layers=2, ff_dim=256,
    max_seq_len=SEQ_LEN, timestep_embed_dim=64,
)
DIFF_CFG = DiffusionConfig(num_timesteps=100, schedule="cosine")
POLICY_CFG = PolicyConfig(
    hidden_dim=64, min_unmask_ratio=0.05, max_unmask_ratio=0.4,
    max_denoising_steps=20,
)
PPO_CFG = PPOConfig(
    lr=3e-4, ppo_epochs=2, mini_batch_size=2, rollout_batch_size=BATCH,
)


def test_diffusion():
    print("Testing diffusion...")
    diff = AbsorbingDiffusion(DIFF_CFG, SMALL_CFG.mask_token_id)
    x_0 = torch.randint(0, SMALL_CFG.vocab_size, (BATCH, SEQ_LEN))

    x_t, mask = diff.q_sample(x_0, torch.zeros(BATCH, dtype=torch.long))
    assert mask.sum() == 0, f"t=0 should have no masking, got {mask.sum()}"

    x_t, mask = diff.q_sample(x_0, torch.full((BATCH,), 100, dtype=torch.long))
    assert mask.all(), "t=T should mask everything"
    assert (x_t == SMALL_CFG.mask_token_id).all()

    t = torch.full((BATCH,), 50, dtype=torch.long)
    x_t, mask = diff.q_sample(x_0, t)
    expected = diff.mask_ratio_at_t(50)
    actual = mask.float().mean().item()
    assert abs(actual - expected) < 0.15, f"Mask ratio mismatch: {actual:.3f} vs {expected:.3f}"

    ratio = torch.tensor([0.5])
    t_mapped = diff.mask_ratio_to_timestep(ratio)
    assert 0 <= t_mapped.item() <= 100

    print("  PASSED")


def test_backbone():
    print("Testing backbone...")
    model = DenoisingTransformer(SMALL_CFG).to(DEVICE)
    x_t = torch.randint(0, SMALL_CFG.total_vocab, (BATCH, SEQ_LEN))
    t = torch.randint(1, 101, (BATCH,))

    logits = model(x_t, t)
    assert logits.shape == (BATCH, SEQ_LEN, SMALL_CFG.vocab_size), f"Shape: {logits.shape}"

    logits, hidden = model(x_t, t, return_hidden=True)
    assert hidden.shape == (BATCH, SEQ_LEN, SMALL_CFG.hidden_dim)

    x_0 = torch.randint(0, SMALL_CFG.vocab_size, (BATCH, SEQ_LEN))
    mask = (x_t == SMALL_CFG.mask_token_id)
    if mask.any():
        loss = model.compute_loss(x_0, x_t, t, mask)
        assert loss.dim() == 0
        assert loss.item() > 0
        loss.backward()
    print("  PASSED")


def test_backbone_overfit():
    print("Testing backbone overfit on 1 batch...")
    model = DenoisingTransformer(SMALL_CFG).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    diff = AbsorbingDiffusion(DIFF_CFG, SMALL_CFG.mask_token_id)

    x_0 = torch.randint(0, SMALL_CFG.vocab_size, (8, SEQ_LEN))
    losses = []
    for step in range(100):
        t = diff.sample_timesteps(8)
        x_t, mask = diff.q_sample(x_0, t)
        if not mask.any():
            continue
        loss = model.compute_loss(x_0, x_t, t, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.5, f"Didn't overfit: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"  Overfit: {losses[0]:.3f} -> {losses[-1]:.3f} PASSED")


def test_policy():
    print("Testing policy...")
    backbone = DenoisingTransformer(SMALL_CFG).to(DEVICE)
    policy = DenoisingPolicy(POLICY_CFG, SMALL_CFG.hidden_dim).to(DEVICE)

    x_t = torch.randint(0, SMALL_CFG.total_vocab, (BATCH, SEQ_LEN))
    t = torch.randint(1, 101, (BATCH,))
    mask = (x_t == SMALL_CFG.mask_token_id)

    if not mask.any():
        x_t[:, :SEQ_LEN // 2] = SMALL_CFG.mask_token_id
        mask = (x_t == SMALL_CFG.mask_token_id)

    logits, hidden = backbone(x_t, t, return_hidden=True)
    unmask_probs, value = policy(hidden.detach(), mask, step=0)

    assert unmask_probs.shape == (BATCH, SEQ_LEN)
    assert value.shape == (BATCH,)

    actions, log_probs = policy.sample_actions(unmask_probs, mask)
    assert actions.shape == (BATCH, SEQ_LEN)
    assert log_probs.shape == (BATCH,)
    assert (actions & ~mask).sum() == 0, "Actions outside mask"
    assert actions.sum() >= BATCH, "At least 1 action per sequence"

    print("  PASSED")


def test_reward():
    print("Testing reward model (loading GPT-2)...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    reward = GPT2RewardModel(DEVICE)

    real_text = "The quick brown fox jumps over the lazy dog"
    real_ids = tokenizer.encode(real_text)
    real_tensor = torch.tensor([real_ids])

    random_tensor = torch.randint(0, 50257, (1, len(real_ids)))

    real_score = reward.score(real_tensor)
    random_score = reward.score(random_tensor)

    assert real_score.item() > random_score.item(), \
        f"Real: {real_score.item():.3f}, Random: {random_score.item():.3f}"
    print(f"  Real: {real_score.item():.3f}, Random: {random_score.item():.3f} PASSED")


def test_rollout():
    print("Testing rollout...")
    backbone = DenoisingTransformer(SMALL_CFG).to(DEVICE)
    policy = DenoisingPolicy(POLICY_CFG, SMALL_CFG.hidden_dim).to(DEVICE)
    diff = AbsorbingDiffusion(DIFF_CFG, SMALL_CFG.mask_token_id)
    reward = GPT2RewardModel(DEVICE)

    rollout_gen = RolloutGenerator(
        backbone, policy, diff, reward, POLICY_CFG, DEVICE,
    )

    traj = rollout_gen.generate_rollouts(BATCH, SEQ_LEN)

    assert len(traj.states_xt) > 0, "No trajectory steps"
    assert traj.terminal_reward.shape == (BATCH,)
    assert traj.episode_lengths is not None

    samples = rollout_gen.generate_samples(BATCH, SEQ_LEN)
    assert samples.shape == (BATCH, SEQ_LEN)
    assert (samples != SMALL_CFG.mask_token_id).all(), "Mask tokens remain in output"

    print(f"  Steps: {len(traj.states_xt)}, Reward: {traj.terminal_reward.mean():.3f} PASSED")


def test_ppo():
    print("Testing PPO update...")
    backbone = DenoisingTransformer(SMALL_CFG).to(DEVICE)
    policy = DenoisingPolicy(POLICY_CFG, SMALL_CFG.hidden_dim).to(DEVICE)
    diff = AbsorbingDiffusion(DIFF_CFG, SMALL_CFG.mask_token_id)
    reward = GPT2RewardModel(DEVICE)

    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4)
    ppo_trainer = PPOTrainer(policy, backbone, diff, PPO_CFG, optimizer)
    rollout_gen = RolloutGenerator(
        backbone, policy, diff, reward, POLICY_CFG, DEVICE,
    )

    traj = rollout_gen.generate_rollouts(BATCH, SEQ_LEN)
    stats = ppo_trainer.update(traj)

    assert "policy_loss" in stats
    assert "value_loss" in stats
    assert "entropy" in stats
    assert "approx_kl" in stats

    print(f"  Stats: {stats} PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("RL-Guided Diffusion Decoding — Component Tests")
    print("=" * 60)

    test_diffusion()
    test_backbone()
    test_backbone_overfit()
    test_policy()
    test_reward()
    test_rollout()
    test_ppo()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
