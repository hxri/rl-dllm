import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from datasets import load_dataset

from src.config import DataConfig


class WikiTextDataset(Dataset):
    def __init__(self, split: str, tokenizer: GPT2Tokenizer, config: DataConfig):
        raw = load_dataset(config.dataset, config.dataset_config, split=split)
        texts = [row["text"].strip() for row in raw if row["text"].strip()]
        batch_enc = tokenizer(
            texts,
            truncation=False,
            max_length=None,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        all_ids = []
        for ids in batch_enc["input_ids"]:
            all_ids.extend(ids)

        self.sequences = []
        for i in range(0, len(all_ids) - config.max_seq_len, config.max_seq_len):
            seq = all_ids[i : i + config.max_seq_len]
            if len(seq) == config.max_seq_len:
                self.sequences.append(torch.tensor(seq, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> torch.LongTensor:
        return self.sequences[idx]


def get_dataloaders(
    config: DataConfig,
    tokenizer: GPT2Tokenizer,
    batch_size: int,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = WikiTextDataset("train", tokenizer, config)
    val_ds = WikiTextDataset("validation", tokenizer, config)
    test_ds = WikiTextDataset("test", tokenizer, config)

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        drop_last=True,
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    test_dl = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    return train_dl, val_dl, test_dl
