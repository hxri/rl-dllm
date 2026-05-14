from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    mask_token_id: int = 50257
    total_vocab: int = 50258
    hidden_dim: int = 512
    num_heads: int = 8
    num_layers: int = 6
    ff_dim: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 128
    timestep_embed_dim: int = 128


@dataclass
class DiffusionConfig:
    num_timesteps: int = 100
    schedule: str = "cosine"


@dataclass
class PolicyConfig:
    hidden_dim: int = 256
    min_unmask_ratio: float = 0.02
    max_unmask_ratio: float = 0.3
    max_denoising_steps: int = 50
    temperature: float = 1.0


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    mini_batch_size: int = 8
    rollout_batch_size: int = 16
    num_iterations: int = 1000
    eval_every: int = 20
    save_every: int = 100


@dataclass
class PretrainConfig:
    lr: float = 1e-4
    batch_size: int = 32
    num_epochs: int = 20
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    eval_every: int = 500
    save_every: int = 2000
    mask_ratio_min: float = 0.1
    mask_ratio_max: float = 0.9


@dataclass
class DataConfig:
    dataset: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    max_seq_len: int = 128
    min_seq_len: int = 16
