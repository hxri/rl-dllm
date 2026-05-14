import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel


class GPT2RewardModel:
    def __init__(self, device: torch.device, length_normalize: bool = True):
        self.device = device
        self.length_normalize = length_normalize
        self.model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def score(self, token_ids: torch.LongTensor) -> torch.Tensor:
        token_ids = token_ids.to(self.device)
        outputs = self.model(token_ids)
        logits = outputs.logits[:, :-1, :]
        targets = token_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_ll = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        seq_ll = token_ll.sum(dim=-1)
        if self.length_normalize:
            seq_ll = seq_ll / (token_ids.shape[1] - 1)
        return seq_ll

    @torch.no_grad()
    def perplexity(self, token_ids: torch.LongTensor) -> torch.Tensor:
        return torch.exp(-self.score(token_ids))
