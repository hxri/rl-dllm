from collections import Counter

import torch


def distinct_n(texts: list[str], n: int) -> float:
    all_ngrams = []
    for text in texts:
        words = text.split()
        ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
        all_ngrams.extend(ngrams)
    if len(all_ngrams) == 0:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def self_bleu(texts: list[str], n: int = 4) -> float:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    if len(texts) < 2:
        return 0.0

    smooth = SmoothingFunction().method1
    scores = []
    for i, hyp in enumerate(texts):
        refs = [texts[j].split() for j in range(len(texts)) if j != i]
        hyp_tokens = hyp.split()
        if len(hyp_tokens) == 0:
            continue
        weights = tuple([1.0 / n] * n)
        score = sentence_bleu(refs, hyp_tokens, weights=weights, smoothing_function=smooth)
        scores.append(score)
    return sum(scores) / len(scores) if scores else 0.0


def compute_reward_stats(rewards: torch.Tensor) -> dict:
    return {
        "mean": rewards.mean().item(),
        "std": rewards.std().item(),
        "min": rewards.min().item(),
        "max": rewards.max().item(),
        "median": rewards.median().item(),
    }


def decode_and_display(
    token_ids: torch.LongTensor,
    tokenizer,
    num_display: int = 10,
) -> list[str]:
    texts = []
    for i in range(min(len(token_ids), num_display)):
        text = tokenizer.decode(token_ids[i].tolist(), skip_special_tokens=True)
        texts.append(text)
        print(f"--- Sample {i} ---")
        print(text)
        print()
    return texts
