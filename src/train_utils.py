from __future__ import annotations

import math
import os
import json
from datetime import datetime
from typing import Optional

import torch
import torch.nn as nn


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    **extra,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "model_state_dict": model.state_dict(),
        "step": step,
        **extra,
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device = torch.device("cpu"),
) -> dict:
    state = torch.load(path, map_location=device, weights_only=False)
    state_dict = state["model_state_dict"]
    # Strip _orig_mod. prefix added by torch.compile when saving
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    return state


class Logger:
    def __init__(self, log_dir: str, use_wandb: bool = False, project: str = ""):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, "metrics.jsonl")
        self.use_wandb = use_wandb
        if use_wandb:
            import wandb
            wandb.init(project=project)

    def log(self, metrics: dict, step: int):
        entry = {"step": step, "timestamp": datetime.now().isoformat(), **metrics}
        with open(self.log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

        formatted = " | ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in metrics.items())
        print(f"[step {step}] {formatted}")

        if self.use_wandb:
            import wandb
            wandb.log(metrics, step=step)

    def log_text(self, key: str, text: str, step: int):
        entry = {"step": step, "key": key, "text": text}
        text_file = os.path.join(self.log_dir, "texts.jsonl")
        with open(text_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
