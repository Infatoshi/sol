"""
Qwen small frozen-model verification under signed POMMM-style optics.

Default target:
  Qwen/Qwen3-0.6B

Closest available public checkpoint to the requested "Qwen 3.x ~0.8B".
This script compares Hugging Face baseline vs opticalized dense maps on:
  - next-token logits
  - top-1 / top-5 stability
  - greedy decode agreement
  - prefix length before divergence
  - perplexity on short natural-language and code corpora
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import math
import gc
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
    try:
        from transformers.pytorch_utils import Conv1D

        conv_types = (Conv1D,)
    except Exception:
        conv_types = ()

    model = copy.deepcopy(model).cpu().eval()

    def recurse(module: nn.Module):
        for name, child in list(module.named_children()):
            replacement = None
            if isinstance(child, nn.Linear):
                replacement = POMMMSignedLinear(child.weight, child.bias, noise_rmse)
            elif conv_types and isinstance(child, conv_types):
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


def compute_perplexity(model, tokenizer, texts):
    losses = []
    with torch.no_grad():
        for text in texts:
            toks = tokenizer(text, return_tensors="pt").to(device)
            logits = model(**toks).logits[:, :-1, :]
            labels = toks["input_ids"][:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                reduction="mean",
            )
            losses.append(loss.item())
    mean_nll = float(np.mean(losses))
    return math.exp(mean_nll)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = os.environ.get("QWEN_MODEL_ID", "Qwen/Qwen3-0.6B")
    print(f"Device: {device}")
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ref_model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )
        .to(device)
        .eval()
    )

    dense_maps = sum(
        1 for _n, m in ref_model.named_modules() if isinstance(m, nn.Linear)
    )
    print(f"Dense maps to opticalize: {dense_maps}")

    prompts = [
        "The future of optical computing is",
        "In a shocking finding, scientists discovered that",
        "Once upon a time, there was a machine made of light that",
        "Write a Python function that reverses a linked list:",
        "Implement quicksort in Python:",
    ]

    general_texts = [
        "The future of optical computing depends on precision, calibration, and the ability to preserve useful transforms across many operations.",
        "Frozen inference differs from training because the weights do not change, so a static physical substrate can potentially encode the model.",
        "A good optical operator family must match the natural structure of the computation rather than forcing arbitrary dense weights into the wrong substrate.",
    ]
    code_texts = [
        "def reverse_list(head):\n    prev = None\n    curr = head\n    while curr is not None:\n        nxt = curr.next\n        curr.next = prev\n        prev = curr\n        curr = nxt\n    return prev\n",
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n",
    ]

    # Precompute reference outputs once.
    ref_prompt_logits = []
    ref_generations = []
    with torch.no_grad():
        for prompt in prompts:
            toks = tokenizer(prompt, return_tensors="pt").to(device)
            ref_prompt_logits.append(ref_model(**toks).logits[:, -1, :].detach().cpu())
            ref_generations.append(
                greedy_generate(ref_model, toks["input_ids"], max_new_tokens=32)
                .detach()
                .cpu()
            )
    ref_ppl_general = compute_perplexity(ref_model, tokenizer, general_texts)
    ref_ppl_code = compute_perplexity(ref_model, tokenizer, code_texts)

    noise_levels = [0.0, 0.0002, 0.0005, 0.001, 0.002]
    rows = []

    for noise in noise_levels:
        print(f"\nNoise RMSE = {noise}")
        model = opticalize_model(ref_model, noise_rmse=noise).to(device).eval()

        cos_vals, kl_vals, top1_vals, top5_vals = [], [], [], []
        decode_agreements, prefix_lengths = [], []

        with torch.no_grad():
            for i, prompt in enumerate(prompts):
                toks = tokenizer(prompt, return_tensors="pt").to(device)
                test_logits = model(**toks).logits[:, -1, :]
                ref_logits = ref_prompt_logits[i].to(device)

                cos_vals.append(cosine_sim(ref_logits, test_logits))
                kl_vals.append(kl_divergence(ref_logits, test_logits))

                ref_top1 = ref_logits.argmax(dim=-1)
                test_top1 = test_logits.argmax(dim=-1)
                top1_vals.append((ref_top1 == test_top1).float().mean().item() * 100.0)

                ref_top5 = set(torch.topk(ref_logits, 5, dim=-1).indices[0].tolist())
                test_top5 = set(torch.topk(test_logits, 5, dim=-1).indices[0].tolist())
                top5_vals.append(len(ref_top5 & test_top5) / 5.0 * 100.0)

                test_ids = (
                    greedy_generate(model, toks["input_ids"], max_new_tokens=32)
                    .detach()
                    .cpu()
                )
                ref_ids = ref_generations[i]
                ref_new = ref_ids[0, toks["input_ids"].shape[1] :]
                test_new = test_ids[0, toks["input_ids"].shape[1] :]
                decode_agreements.append(
                    (ref_new == test_new).float().mean().item() * 100.0
                )
                prefix_lengths.append(prefix_match_length(ref_new, test_new))

        ppl_general = compute_perplexity(model, tokenizer, general_texts)
        ppl_code = compute_perplexity(model, tokenizer, code_texts)

        row = {
            "noise": noise,
            "cos": float(np.mean(cos_vals)),
            "kl": float(np.mean(kl_vals)),
            "top1": float(np.mean(top1_vals)),
            "top5": float(np.mean(top5_vals)),
            "decode_agree": float(np.mean(decode_agreements)),
            "prefix_match": float(np.mean(prefix_lengths)),
            "ppl_general": ppl_general,
            "ppl_code": ppl_code,
            "ppl_general_delta": ppl_general - ref_ppl_general,
            "ppl_code_delta": ppl_code - ref_ppl_code,
        }
        rows.append(row)
        print(
            f"  cos={row['cos']:.6f} | kl={row['kl']:.4f} | "
            f"top1={row['top1']:.1f}% | top5={row['top5']:.1f}% | "
            f"decode={row['decode_agree']:.1f}% | prefix={row['prefix_match']:.1f}/32 | "
            f"pplΔ(general)={row['ppl_general_delta']:+.3f} | pplΔ(code)={row['ppl_code_delta']:+.3f}"
        )

        del model
        torch.cuda.empty_cache()
        gc.collect()

    print("\nSummary:")
    print(
        f"{'rmse':>7s} | {'cos':>8s} | {'kl':>8s} | {'top1':>7s} | {'top5':>7s} | {'decode':>7s} | {'prefix':>7s} | {'Δppl-g':>8s} | {'Δppl-c':>8s}"
    )
    print("-" * 96)
    for r in rows:
        print(
            f"{r['noise']:7.4f} | {r['cos']:8.6f} | {r['kl']:8.4f} | "
            f"{r['top1']:6.1f}% | {r['top5']:6.1f}% | {r['decode_agree']:6.1f}% | "
            f"{r['prefix_match']:6.1f} | {r['ppl_general_delta']:>+8.3f} | {r['ppl_code_delta']:>+8.3f}"
        )

    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 4, figsize=(18, 8), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    xs = [r["noise"] for r in rows]
    axs[0, 0].plot(xs, [r["cos"] for r in rows], marker="o", color="#00d4ff")
    axs[0, 0].set_title("Next-token cosine", color="#e0e0e0")
    axs[0, 0].set_ylim(0.999, 1.001)

    axs[0, 1].plot(xs, [r["kl"] for r in rows], marker="o", color="#facc15")
    axs[0, 1].set_title("Next-token KL", color="#e0e0e0")

    axs[0, 2].plot(xs, [r["top1"] for r in rows], marker="o", color="#22c55e")
    axs[0, 2].set_title("Top-1 match", color="#e0e0e0")
    axs[0, 2].set_ylim(0, 105)

    axs[0, 3].plot(xs, [r["top5"] for r in rows], marker="o", color="#a855f7")
    axs[0, 3].set_title("Top-5 overlap", color="#e0e0e0")
    axs[0, 3].set_ylim(0, 105)

    axs[1, 0].plot(xs, [r["decode_agree"] for r in rows], marker="o", color="#f97316")
    axs[1, 0].set_title("32-token decode agreement", color="#e0e0e0")
    axs[1, 0].set_ylim(0, 105)

    axs[1, 1].plot(xs, [r["prefix_match"] for r in rows], marker="o", color="#ef4444")
    axs[1, 1].set_title("Prefix before first error", color="#e0e0e0")
    axs[1, 1].set_ylim(0, 32)

    axs[1, 2].plot(
        xs, [r["ppl_general_delta"] for r in rows], marker="o", color="#38bdf8"
    )
    axs[1, 2].set_title("Δ perplexity (general)", color="#e0e0e0")

    axs[1, 3].plot(xs, [r["ppl_code_delta"] for r in rows], marker="o", color="#fb7185")
    axs[1, 3].set_title("Δ perplexity (code)", color="#e0e0e0")

    for ax in axs.flat:
        ax.set_xlabel("operator RMSE", color="#ccc")

    plt.tight_layout()
    plt.savefig(
        "qwen_pommm_eval.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("Saved: qwen_pommm_eval.png")


if __name__ == "__main__":
    main()
