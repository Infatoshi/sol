"""
Torch-side physical layer replacements for the 64x64 falsification branch.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _extract_logits(output):
    return output.logits if hasattr(output, "logits") else output


class PhysicalSignedLinearTorch(nn.Module):
    def __init__(self, positive: np.ndarray, negative: np.ndarray, gains: np.ndarray):
        super().__init__()
        self.register_buffer("positive", torch.from_numpy(positive.astype(np.float32)))
        self.register_buffer("negative", torch.from_numpy(negative.astype(np.float32)))
        self.register_buffer("gains", torch.from_numpy(gains.astype(np.float32)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pos = torch.clamp(x, min=0.0)
        x_neg = torch.clamp(-x, min=0.0)
        u_pos = x_pos * self.gains
        u_neg = x_neg * self.gains
        return (
            F.linear(u_pos, self.positive)
            - F.linear(u_neg, self.positive)
            - F.linear(u_pos, self.negative)
            + F.linear(u_neg, self.negative)
        )


def set_module_by_name(
    root: nn.Module, dotted_name: str, replacement: nn.Module
) -> None:
    tokens = dotted_name.split(".")
    parent = root
    for token in tokens[:-1]:
        if token.isdigit():
            parent = parent[int(token)]  # type: ignore[index]
        else:
            parent = getattr(parent, token)
    setattr(parent, tokens[-1], replacement)


@torch.no_grad()
def evaluate_replaced_model(
    model: nn.Module,
    token_shard: np.ndarray,
    seq_len: int,
    device: str,
    max_windows: int = 32,
) -> dict[str, float]:
    model = copy.deepcopy(model).to(device).eval()
    tokens = torch.from_numpy(token_shard.astype(np.int64))
    windows = []
    for start in range(0, max(1, len(tokens) - seq_len - 1), seq_len):
        if len(windows) >= max_windows:
            break
        x = tokens[start : start + seq_len]
        y = tokens[start + 1 : start + seq_len + 1]
        if len(x) == seq_len and len(y) == seq_len:
            windows.append((x.unsqueeze(0).to(device), y.unsqueeze(0).to(device)))

    if not windows:
        raise ValueError("Token shard too short for evaluation window")

    losses = []
    top1_matches = []
    for x, y in windows:
        logits = _extract_logits(model(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
        ref_top1 = logits[:, -1, :].argmax(dim=-1)
        top1_matches.append(float((ref_top1 == y[:, -1]).float().mean().item()))

    if not losses:
        raise ValueError("No valid evaluation windows produced from token shard")

    return {
        "loss": float(np.mean(losses)),
        "top1_next_token_accuracy": float(np.mean(top1_matches) * 100.0),
    }


@torch.no_grad()
def compare_models_on_token_shard(
    reference_model: nn.Module,
    test_model: nn.Module,
    token_shard: np.ndarray,
    seq_len: int,
    device: str,
    max_windows: int = 32,
) -> dict[str, float]:
    ref = copy.deepcopy(reference_model).to(device).eval()
    test = copy.deepcopy(test_model).to(device).eval()
    tokens = torch.from_numpy(token_shard.astype(np.int64))

    loss_deltas = []
    top1_agreement = []
    top5_overlap = []
    for start in range(0, max(1, len(tokens) - seq_len - 1), seq_len):
        if len(loss_deltas) >= max_windows:
            break
        x = tokens[start : start + seq_len]
        y = tokens[start + 1 : start + seq_len + 1]
        if len(x) != seq_len or len(y) != seq_len:
            continue
        x = x.unsqueeze(0).to(device)
        y = y.unsqueeze(0).to(device)
        ref_logits = _extract_logits(ref(x))
        test_logits = _extract_logits(test(x))
        ref_loss = F.cross_entropy(ref_logits.view(-1, ref_logits.size(-1)), y.view(-1))
        test_loss = F.cross_entropy(
            test_logits.view(-1, test_logits.size(-1)), y.view(-1)
        )
        loss_deltas.append(float(test_loss.item() - ref_loss.item()))

        ref_last = ref_logits[:, -1, :]
        test_last = test_logits[:, -1, :]
        ref_top1 = ref_last.argmax(dim=-1)
        test_top1 = test_last.argmax(dim=-1)
        top1_agreement.append(float((ref_top1 == test_top1).float().mean().item()))

        ref_top5 = set(torch.topk(ref_last, 5, dim=-1).indices[0].tolist())
        test_top5 = set(torch.topk(test_last, 5, dim=-1).indices[0].tolist())
        top5_overlap.append(len(ref_top5 & test_top5) / 5.0)

    if not loss_deltas:
        raise ValueError("No valid comparison windows produced from token shard")

    return {
        "loss_delta": float(np.mean(loss_deltas)),
        "top1_agreement": float(np.mean(top1_agreement) * 100.0),
        "top5_overlap": float(np.mean(top5_overlap) * 100.0),
    }
