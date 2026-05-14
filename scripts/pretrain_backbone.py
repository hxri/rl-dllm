#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import torch
import yaml
from transformers import GPT2Tokenizer
from tqdm import tqdm

from src.config import ModelConfig, DiffusionConfig, DataConfig, PretrainConfig
from src.backbone import DenoisingTransformer
from src.diffusion import AbsorbingDiffusion
from src.data import get_dataloaders
from src.train_utils import (
    get_cosine_schedule_with_warmup,
    save_checkpoint,
    load_checkpoint,
    Logger,
)


def make_config(cfg: dict, cls):
    return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def evaluate(model, dataloader, diffusion, device, use_amp):
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            t = diffusion.sample_timesteps(batch.shape[0]).to(device)
            x_t, mask = diffusion.q_sample(batch, t)
            if not mask.any():
                continue
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = model.compute_loss(batch, x_t, t, mask)
            total_loss += loss.item() * batch.shape[0]
            count += batch.shape[0]
    model.train()
    return total_loss / max(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_cfg = make_config(cfg["model"], ModelConfig)
    diff_cfg = make_config(cfg["diffusion"], DiffusionConfig)
    data_cfg = make_config(cfg["data"], DataConfig)
    train_cfg = make_config(cfg["pretrain"], PretrainConfig)

    use_amp = cfg.get("use_amp", False)
    compile_model = cfg.get("compile_model", False)
    num_workers = cfg.get("num_workers", 0)

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    print(f"AMP: {use_amp}, torch.compile: {compile_model}, workers: {num_workers}")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    train_dl, val_dl, _ = get_dataloaders(
        data_cfg, tokenizer, train_cfg.batch_size, num_workers=num_workers
    )
    print(f"Train batches: {len(train_dl)}, Val batches: {len(val_dl)}")

    model = DenoisingTransformer(model_cfg).to(device)
    diffusion = AbsorbingDiffusion(diff_cfg, model_cfg.mask_token_id)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Backbone parameters: {num_params:,}")

    if compile_model and hasattr(torch, "compile"):
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    total_steps = len(train_dl) * train_cfg.num_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, train_cfg.warmup_steps, total_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    logger = Logger("outputs/logs/pretrain")
    global_step = 0

    if args.resume:
        state = load_checkpoint(args.resume, model, optimizer, device)
        global_step = state.get("step", 0)
        print(f"Resumed from step {global_step}")

    best_val_loss = float("inf")

    for epoch in range(train_cfg.num_epochs):
        model.train()
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{train_cfg.num_epochs}")
        for batch in pbar:
            batch = batch.to(device, non_blocking=True)

            mask_ratios = diffusion.sample_random_mask_ratio(
                batch.shape[0], train_cfg.mask_ratio_min, train_cfg.mask_ratio_max
            )
            x_t, mask = diffusion.q_sample_with_ratio(batch, mask_ratios)

            if not mask.any():
                continue

            t_equiv = diffusion.mask_ratio_to_timestep(mask_ratios).to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = model.compute_loss(batch, x_t, t_equiv, mask)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}")
            global_step += 1

            if global_step % train_cfg.eval_every == 0:
                val_loss = evaluate(model, val_dl, diffusion, device, use_amp)
                logger.log(
                    {"train_loss": loss.item(), "val_loss": val_loss, "lr": scheduler.get_last_lr()[0]},
                    global_step,
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        "checkpoints/backbone/best.pt", model, optimizer, global_step,
                        val_loss=val_loss,
                    )

            if global_step % train_cfg.save_every == 0:
                save_checkpoint(
                    f"checkpoints/backbone/step_{global_step}.pt",
                    model, optimizer, global_step,
                )

    save_checkpoint(
        "checkpoints/backbone/final.pt", model, optimizer, global_step,
        val_loss=best_val_loss,
    )
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
