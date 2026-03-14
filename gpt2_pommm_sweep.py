"""
GPT-2 signed POMMM error-budget sweep
=====================================

Sweeps optical operator error for frozen GPT-2 small under the surviving
signed POMMM-style operator family.

Metrics:
  - next-token cosine
  - next-token KL divergence
  - top-1 match
  - top-5 overlap
  - greedy decode agreement
  - prefix length before first mismatch
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"


def compile_signed_weight(weight: torch.Tensor):
    W = weight.detach().float().cpu()
    W_pos = torch.clamp(W, min=0.0)
    W_neg = torch.clamp(-W, min=0.0)
    pos_colsum = W_pos.sum(dim=0)
    neg_colsum = W_neg.sum(dim=0)
    gains = torch.maximum(
        torch.maximum(pos_colsum, neg_colsum),
        torch.ones_like(pos_colsum),
    )
    P = W_pos / gains.unsqueeze(0)
    N = W_neg / gains.unsqueeze(0)
    return P, N, gains


class POMMMSignedLinear(nn.Module):
    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor | None, noise_rmse: float = 0.0
    ):
        super().__init__()
        P, N, gains = compile_signed_weight(weight)
        self.register_buffer("P", P)
        self.register_buffer("N", N)
        self.register_buffer("gains", gains)
        if bias is not None:
            self.register_buffer("bias", bias.detach().float().cpu())
        else:
            self.bias = None
        self.noise_rmse = noise_rmse

    def _add_noise(self, y: torch.Tensor) -> torch.Tensor:
        if self.noise_rmse <= 0:
            return y
        scale = y.norm(dim=-1, keepdim=True) / math.sqrt(y.shape[-1] + 1e-10)
        return y + torch.randn_like(y) * (self.noise_rmse * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gains = self.gains.to(x.device)
        P = self.P.to(x.device)
        N = self.N.to(x.device)
        x_scaled = x * gains
        y_pos = self._add_noise(F.linear(x_scaled, P, None))
        y_neg = self._add_noise(F.linear(x_scaled, N, None))
        y = y_pos - y_neg
        if self.bias is not None:
            y = y + self.bias.to(x.device)
        return y


class POMMMSignedConv1D(nn.Module):
    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor | None, noise_rmse: float = 0.0
    ):
        super().__init__()
        P, N, gains = compile_signed_weight(weight.T)
        self.register_buffer("P", P)
        self.register_buffer("N", N)
        self.register_buffer("gains", gains)
        if bias is not None:
            self.register_buffer("bias", bias.detach().float().cpu())
        else:
            self.bias = None
        self.noise_rmse = noise_rmse

    def _add_noise(self, y: torch.Tensor) -> torch.Tensor:
        if self.noise_rmse <= 0:
            return y
        scale = y.norm(dim=-1, keepdim=True) / math.sqrt(y.shape[-1] + 1e-10)
        return y + torch.randn_like(y) * (self.noise_rmse * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        gains = self.gains.to(x2.device)
        P = self.P.to(x2.device)
        N = self.N.to(x2.device)
        x_scaled = x2 * gains
        y_pos = self._add_noise(F.linear(x_scaled, P, None))
        y_neg = self._add_noise(F.linear(x_scaled, N, None))
        y = y_pos - y_neg
        if self.bias is not None:
            y = y + self.bias.to(x2.device)
        return y.reshape(*orig_shape, -1)


def opticalize_model(model: nn.Module, noise_rmse: float = 0.0) -> nn.Module:
    from transformers.pytorch_utils import Conv1D

    model = copy.deepcopy(model).cpu().eval()

    def recurse(module: nn.Module):
        for name, child in list(module.named_children()):
            replacement = None
            if isinstance(child, nn.Linear):
                replacement = POMMMSignedLinear(child.weight, child.bias, noise_rmse)
            elif isinstance(child, Conv1D):
                replacement = POMMMSignedConv1D(child.weight, child.bias, noise_rmse)
            if replacement is not None:
                setattr(module, name, replacement)
            else:
                recurse(child)

    recurse(model)
    return model


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().float()
    b = b.flatten().float()
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def kl_divergence(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    p = F.softmax(ref_logits, dim=-1)
    log_p = F.log_softmax(ref_logits, dim=-1)
    log_q = F.log_softmax(test_logits, dim=-1)
    return (p * (log_p - log_q)).sum(dim=-1).mean().item()


def greedy_generate(model, input_ids: torch.Tensor, max_new_tokens: int = 32):
    ids = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(ids).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
    return ids


def prefix_match_length(a: torch.Tensor, b: torch.Tensor) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i].item() != b[i].item():
            return i
    return n


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.pytorch_utils import Conv1D

    model_id = "openai-community/gpt2"
    print(f"Device: {device}")
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ref_model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()

    dense_maps = sum(
        1 for _n, m in ref_model.named_modules() if isinstance(m, (nn.Linear, Conv1D))
    )
    print(f"Dense maps to opticalize: {dense_maps}")

    prompts = [
        "The future of optical computing is",
        "In a shocking finding, scientists discovered that",
        "Once upon a time, there was a machine made of light that",
        "Artificial intelligence researchers now believe that",
        "The most important property of frozen inference is",
    ]
    noise_levels = [0.0, 0.002, 0.005, 0.01, 0.02]

    rows = []

    for noise in noise_levels:
        print(f"\nNoise RMSE = {noise}")
        model = opticalize_model(ref_model, noise_rmse=noise).to(device).eval()

        cos_vals = []
        kl_vals = []
        top1_vals = []
        top5_vals = []
        decode_agreements = []
        prefix_lengths = []

        for prompt in prompts:
            toks = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                ref_logits = ref_model(**toks).logits[:, -1, :]
                test_logits = model(**toks).logits[:, -1, :]

            cos_vals.append(cosine_sim(ref_logits, test_logits))
            kl_vals.append(kl_divergence(ref_logits, test_logits))

            ref_top1 = ref_logits.argmax(dim=-1)
            test_top1 = test_logits.argmax(dim=-1)
            top1_vals.append((ref_top1 == test_top1).float().mean().item() * 100.0)

            ref_top5 = set(torch.topk(ref_logits, 5, dim=-1).indices[0].tolist())
            test_top5 = set(torch.topk(test_logits, 5, dim=-1).indices[0].tolist())
            top5_vals.append(len(ref_top5 & test_top5) / 5.0 * 100.0)

            ref_ids = greedy_generate(ref_model, toks["input_ids"], max_new_tokens=32)
            test_ids = greedy_generate(model, toks["input_ids"], max_new_tokens=32)
            ref_new = ref_ids[0, toks["input_ids"].shape[1] :]
            test_new = test_ids[0, toks["input_ids"].shape[1] :]
            decode_agreements.append(
                (ref_new == test_new).float().mean().item() * 100.0
            )
            prefix_lengths.append(prefix_match_length(ref_new, test_new))

        row = {
            "noise": noise,
            "cos": float(np.mean(cos_vals)),
            "kl": float(np.mean(kl_vals)),
            "top1": float(np.mean(top1_vals)),
            "top5": float(np.mean(top5_vals)),
            "decode_agree": float(np.mean(decode_agreements)),
            "prefix_match": float(np.mean(prefix_lengths)),
        }
        rows.append(row)
        print(
            f"  cos={row['cos']:.6f} | kl={row['kl']:.4f} | "
            f"top1={row['top1']:.1f}% | top5={row['top5']:.1f}% | "
            f"decode={row['decode_agree']:.1f}% | prefix={row['prefix_match']:.1f}/32"
        )

    print("\nSummary:")
    print(
        f"{'rmse':>7s} | {'cos':>8s} | {'kl':>8s} | {'top1':>7s} | {'top5':>7s} | {'decode':>7s} | {'prefix':>7s}"
    )
    print("-" * 70)
    for r in rows:
        print(
            f"{r['noise']:7.3f} | {r['cos']:8.6f} | {r['kl']:8.4f} | {r['top1']:6.1f}% | "
            f"{r['top5']:6.1f}% | {r['decode_agree']:6.1f}% | {r['prefix_match']:6.1f}"
        )

    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(15, 8), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    xs = [r["noise"] for r in rows]
    axs[0, 0].plot(xs, [r["cos"] for r in rows], marker="o", color="#00d4ff")
    axs[0, 0].set_title("Next-token cosine", color="#e0e0e0")
    axs[0, 0].set_ylim(0.99, 1.001)

    axs[0, 1].plot(xs, [r["kl"] for r in rows], marker="o", color="#facc15")
    axs[0, 1].set_title("Next-token KL", color="#e0e0e0")

    axs[0, 2].plot(xs, [r["top1"] for r in rows], marker="o", color="#22c55e")
    axs[0, 2].set_title("Top-1 match", color="#e0e0e0")
    axs[0, 2].set_ylim(0, 105)

    axs[1, 0].plot(xs, [r["top5"] for r in rows], marker="o", color="#a855f7")
    axs[1, 0].set_title("Top-5 overlap", color="#e0e0e0")
    axs[1, 0].set_ylim(0, 105)

    axs[1, 1].plot(xs, [r["decode_agree"] for r in rows], marker="o", color="#f97316")
    axs[1, 1].set_title("32-token decode agreement", color="#e0e0e0")
    axs[1, 1].set_ylim(0, 105)

    axs[1, 2].plot(xs, [r["prefix_match"] for r in rows], marker="o", color="#ef4444")
    axs[1, 2].set_title("Prefix match before first error", color="#e0e0e0")
    axs[1, 2].set_ylim(0, 32)

    for ax in axs.flat:
        ax.set_xlabel("operator RMSE", color="#ccc")

    plt.tight_layout()
    plt.savefig(
        "gpt2_pommm_sweep.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("Saved: gpt2_pommm_sweep.png")


if __name__ == "__main__":
    main()
