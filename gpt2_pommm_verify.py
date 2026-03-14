"""
GPT-2 small: PyTorch vs signed POMMM-style opticalized inference
=================================================================

Loads frozen GPT-2 small weights and replaces every dense map with a
signed POMMM-style operator:

  W = P - N
  y = P(g ⊙ x) - N(g ⊙ x) + bias

where P and N are passive/nonnegative optical operators and g is a
per-input electronic gain normalization.

This verifies the operator family on a real frozen transformer, not a toy MLP.
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class EvalResult:
    label: str
    max_abs: float
    mean_abs: float
    cosine: float
    kl: float
    top1_match: float


def compile_signed_weight(weight: torch.Tensor):
    """
    Compile a signed dense operator into passive/nonnegative rails plus gains.

    Supports operator in output-input orientation: y = x @ W^T or F.linear(x, W).
    """
    W = weight.detach().float().cpu()
    W_pos = torch.clamp(W, min=0.0)
    W_neg = torch.clamp(-W, min=0.0)

    pos_colsum = W_pos.sum(dim=0)
    neg_colsum = W_neg.sum(dim=0)
    gains = torch.maximum(
        torch.maximum(pos_colsum, neg_colsum), torch.ones_like(pos_colsum)
    )

    P = W_pos / gains.unsqueeze(0)
    N = W_neg / gains.unsqueeze(0)
    return P, N, gains


class POMMMSignedLinear(nn.Module):
    """
    Exact arithmetic implementation of a signed POMMM-style dense map.

    For nn.Linear-style weights:
      weight shape = (out, in)
      y = F.linear(x, weight, bias)

    Optional normalized RMSE noise is added after each positive rail output
    to emulate optical operator error.
    """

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

    def _add_rmse_noise(self, y: torch.Tensor) -> torch.Tensor:
        if self.noise_rmse <= 0:
            return y
        scale = y.norm(dim=-1, keepdim=True) / math.sqrt(y.shape[-1] + 1e-10)
        noise = torch.randn_like(y) * (self.noise_rmse * scale)
        return y + noise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gains = self.gains.to(x.device)
        P = self.P.to(x.device)
        N = self.N.to(x.device)
        x_scaled = x * gains
        y_pos = F.linear(x_scaled, P, None)
        y_neg = F.linear(x_scaled, N, None)
        y_pos = self._add_rmse_noise(y_pos)
        y_neg = self._add_rmse_noise(y_neg)
        y = y_pos - y_neg
        if self.bias is not None:
            y = y + self.bias.to(x.device)
        return y


class POMMMSignedConv1D(nn.Module):
    """
    HF GPT-2 Conv1D replacement.
    Original Conv1D semantics:
      weight shape = (in, out)
      y = x @ weight + bias
    """

    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor | None, noise_rmse: float = 0.0
    ):
        super().__init__()
        # transpose to (out, in) for compile
        P, N, gains = compile_signed_weight(weight.T)
        self.register_buffer("P", P)
        self.register_buffer("N", N)
        self.register_buffer("gains", gains)
        if bias is not None:
            self.register_buffer("bias", bias.detach().float().cpu())
        else:
            self.bias = None
        self.noise_rmse = noise_rmse

    def _add_rmse_noise(self, y: torch.Tensor) -> torch.Tensor:
        if self.noise_rmse <= 0:
            return y
        scale = y.norm(dim=-1, keepdim=True) / math.sqrt(y.shape[-1] + 1e-10)
        noise = torch.randn_like(y) * (self.noise_rmse * scale)
        return y + noise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        gains = self.gains.to(x2.device)
        P = self.P.to(x2.device)
        N = self.N.to(x2.device)
        x_scaled = x2 * gains
        y_pos = F.linear(x_scaled, P, None)
        y_neg = F.linear(x_scaled, N, None)
        y_pos = self._add_rmse_noise(y_pos)
        y_neg = self._add_rmse_noise(y_neg)
        y = y_pos - y_neg
        if self.bias is not None:
            y = y + self.bias.to(x2.device)
        return y.reshape(*orig_shape, -1)


def opticalize_model(model: nn.Module, noise_rmse: float = 0.0) -> nn.Module:
    """
    Deep-copy model and replace dense maps with signed POMMM-style operators.
    """
    from transformers.pytorch_utils import Conv1D

    model = copy.deepcopy(model).cpu().eval()

    def recurse(module: nn.Module):
        for name, child in list(module.named_children()):
            replacement = None
            if isinstance(child, nn.Linear):
                replacement = POMMMSignedLinear(
                    child.weight, child.bias, noise_rmse=noise_rmse
                )
            elif isinstance(child, Conv1D):
                replacement = POMMMSignedConv1D(
                    child.weight, child.bias, noise_rmse=noise_rmse
                )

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


def compare_logits(
    label: str, ref_logits: torch.Tensor, test_logits: torch.Tensor
) -> EvalResult:
    max_abs = (ref_logits - test_logits).abs().max().item()
    mean_abs = (ref_logits - test_logits).abs().mean().item()
    cosine = cosine_sim(ref_logits, test_logits)
    kl = kl_divergence(ref_logits, test_logits)
    ref_top1 = ref_logits.argmax(dim=-1)
    test_top1 = test_logits.argmax(dim=-1)
    top1_match = (ref_top1 == test_top1).float().mean().item() * 100.0
    return EvalResult(label, max_abs, mean_abs, cosine, kl, top1_match)


def generate_greedy(model, input_ids: torch.Tensor, max_new_tokens: int = 32):
    ids = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(ids).logits[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_tok], dim=1)
    return ids


def main():
    print(f"Device: {device}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "openai-community/gpt2"
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ref_model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()

    prompts = [
        "The future of optical computing is",
        "In a shocking finding, scientists discovered that",
        "Once upon a time, there was a machine made of light that",
    ]

    # Ideal signed POMMM arithmetic
    print("\nOpticalizing GPT-2 (ideal signed POMMM arithmetic)...")
    ideal_model = opticalize_model(ref_model, noise_rmse=0.0).to(device).eval()

    # Noisy optical operator family
    print("Opticalizing GPT-2 (noisy signed POMMM arithmetic, rmse=0.02)...")
    noisy_model = opticalize_model(ref_model, noise_rmse=0.02).to(device).eval()

    exact_results = []
    noisy_results = []

    for prompt in prompts:
        toks = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            ref_logits = ref_model(**toks).logits[:, -1, :]
            ideal_logits = ideal_model(**toks).logits[:, -1, :]
            noisy_logits = noisy_model(**toks).logits[:, -1, :]

        exact_results.append(compare_logits(prompt, ref_logits, ideal_logits))
        noisy_results.append(compare_logits(prompt, ref_logits, noisy_logits))

    print("\nPer-prompt next-token verification:")
    for exact, noisy in zip(exact_results, noisy_results):
        print(f"\nPrompt: {exact.label!r}")
        print(
            f"  Ideal  | max_abs={exact.max_abs:.3e} mean_abs={exact.mean_abs:.3e} cos={exact.cosine:.6f} kl={exact.kl:.3e} top1={exact.top1_match:.1f}%"
        )
        print(
            f"  Noisy  | max_abs={noisy.max_abs:.3e} mean_abs={noisy.mean_abs:.3e} cos={noisy.cosine:.6f} kl={noisy.kl:.3e} top1={noisy.top1_match:.1f}%"
        )

    # Greedy generation check
    prompt = "The future of optical computing is"
    toks = tokenizer(prompt, return_tensors="pt").to(device)
    ref_ids = generate_greedy(ref_model, toks["input_ids"], max_new_tokens=32)
    ideal_ids = generate_greedy(ideal_model, toks["input_ids"], max_new_tokens=32)
    noisy_ids = generate_greedy(noisy_model, toks["input_ids"], max_new_tokens=32)

    ref_new = ref_ids[0, toks["input_ids"].shape[1] :]
    ideal_new = ideal_ids[0, toks["input_ids"].shape[1] :]
    noisy_new = noisy_ids[0, toks["input_ids"].shape[1] :]

    ideal_agree = (ref_new == ideal_new).float().mean().item() * 100.0
    noisy_agree = (ref_new == noisy_new).float().mean().item() * 100.0

    print("\nGreedy decode comparison (32 tokens):")
    print(f"  Ideal agreement: {ideal_agree:.1f}%")
    print(f"  Noisy agreement: {noisy_agree:.1f}%")
    print("\nReference:")
    print(tokenizer.decode(ref_ids[0]))
    print("\nIdeal opticalized:")
    print(tokenizer.decode(ideal_ids[0]))
    print("\nNoisy opticalized:")
    print(tokenizer.decode(noisy_ids[0]))

    # Count replaced modules
    from transformers.pytorch_utils import Conv1D

    linear_count = sum(
        1 for _n, m in ref_model.named_modules() if isinstance(m, (nn.Linear, Conv1D))
    )
    print(f"\nDense maps opticalized: {linear_count}")

    # Save summary figure
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), facecolor="#0a0a1a")
    for ax in axs:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    labels = [f"p{i + 1}" for i in range(len(prompts))]
    axs[0].bar(
        labels,
        [r.cosine for r in exact_results],
        color="#00d4ff",
        alpha=0.8,
        label="ideal",
    )
    axs[0].bar(
        labels,
        [r.cosine for r in noisy_results],
        color="#facc15",
        alpha=0.8,
        label="rmse=0.02",
    )
    axs[0].set_ylim(0, 1.01)
    axs[0].set_title("Next-token cosine", color="#e0e0e0")
    axs[0].legend(fontsize=8, facecolor="#151525", edgecolor="#333")

    axs[1].bar(
        labels, [r.kl for r in exact_results], color="#00d4ff", alpha=0.8, label="ideal"
    )
    axs[1].bar(
        labels,
        [r.kl for r in noisy_results],
        color="#facc15",
        alpha=0.8,
        label="rmse=0.02",
    )
    axs[1].set_title("Next-token KL", color="#e0e0e0")

    axs[2].bar(
        ["ideal", "rmse=0.02"],
        [ideal_agree, noisy_agree],
        color=["#22c55e", "#f97316"],
        alpha=0.8,
    )
    axs[2].set_ylim(0, 100)
    axs[2].set_title("32-token greedy agreement", color="#e0e0e0")

    plt.tight_layout()
    plt.savefig(
        "gpt2_pommm_verify.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("Saved: gpt2_pommm_verify.png")


if __name__ == "__main__":
    main()
