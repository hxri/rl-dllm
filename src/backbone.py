import math
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.LongTensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DenoisingTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(config.total_vocab, config.hidden_dim)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.time_embed = SinusoidalTimestepEmbedding(config.timestep_embed_dim)
        self.time_proj = nn.Linear(config.timestep_embed_dim, config.hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=config.num_layers
        )
        self.layer_norm = nn.LayerNorm(config.hidden_dim)
        self.output_head = TiedLinear(self.token_embed, config.vocab_size)

    def forward(
        self,
        x_t: torch.LongTensor,
        t: torch.LongTensor,
        return_hidden: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L = x_t.shape
        positions = torch.arange(L, device=x_t.device).unsqueeze(0).expand(B, L)

        h = self.token_embed(x_t) + self.pos_embed(positions)
        t_emb = self.time_proj(self.time_embed(t))  # (B, H)
        h = h + t_emb.unsqueeze(1)

        h = self.transformer(h)
        h = self.layer_norm(h)

        logits = self.output_head(h)

        if return_hidden:
            return logits, h
        return logits

    def compute_loss(
        self,
        x_0: torch.LongTensor,
        x_t: torch.LongTensor,
        t: torch.LongTensor,
        mask: torch.BoolTensor,
    ) -> torch.Tensor:
        logits = self.forward(x_t, t)
        logits_flat = logits[mask]  # (num_masked, vocab_size)
        targets_flat = x_0[mask]  # (num_masked,)
        return F.cross_entropy(logits_flat, targets_flat)


class TiedLinear(nn.Module):
    def __init__(self, embedding: nn.Embedding, num_classes: int):
        super().__init__()
        self.embedding = embedding
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.embedding.weight[: self.num_classes])
