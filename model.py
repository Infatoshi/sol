"""
Reference Transformer — PyTorch Baseline
=========================================
Small transformer with RMSNorm + SwiGLU matching modern LLM architectures
(Llama/Qwen style). This serves as the ground-truth reference for comparing
against the photonic crystal simulation.

Configurable: num_layers, d_model, num_heads, d_ff, vocab_size.
Supports both standard softmax attention and flash linear attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class TransformerConfig:
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    d_ff: int = 512
    vocab_size: int = 256
    max_seq_len: int = 512
    use_linear_attention: bool = False
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class SwiGLU(nn.Module):
    """SwiGLU FFN: gate(x) * up(x), then down-project."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Attention(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.d_head = config.d_model // config.num_heads
        self.use_linear = config.use_linear_attention

        self.w_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.w_k = nn.Linear(config.d_model, config.d_model, bias=False)
        self.w_v = nn.Linear(config.d_model, config.d_model, bias=False)
        self.w_o = nn.Linear(config.d_model, config.d_model, bias=False)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.d_head).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = (
            self._reshape(self.w_q(x)),
            self._reshape(self.w_k(x)),
            self._reshape(self.w_v(x)),
        )

        if self.use_linear:
            phi_q = F.elu(q, alpha=1.0) + 1.0
            phi_k = F.elu(k, alpha=1.0) + 1.0
            kv = torch.einsum("bhnd,bhne->bhde", phi_k, v)
            z = 1.0 / (torch.einsum("bhnd,bhd->bhn", phi_q, phi_k.sum(dim=2)) + 1e-6)
            out = torch.einsum("bhnd,bhde,bhn->bhne", phi_q, kv, z)
        else:
            scale = 1.0 / math.sqrt(self.d_head)
            attn = torch.matmul(q, k.transpose(-2, -1)) * scale
            if mask is not None:
                attn = attn.masked_fill(mask[:, :, :T, :T] == 0, float("-inf"))
            attn = F.softmax(attn, dim=-1)
            out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.w_o(out)


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = Attention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config.d_model, config.d_ff)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.ffn(self.norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.tok_emb.weight = self.lm_head.weight  # weight tying

        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer(
            "causal_mask", mask.view(1, 1, config.max_seq_len, config.max_seq_len)
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x, self.causal_mask)
        x = self.norm_f(x)
        return self.lm_head(x)

    def generate(
        self, idx: torch.Tensor, max_new: int = 64, temperature: float = 1.0
    ) -> torch.Tensor:
        for _ in range(max_new):
            idx_cond = idx[:, -self.config.max_seq_len :]
            logits = self(idx_cond)[:, -1, :]
            probs = F.softmax(logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_linear_layers(self) -> list:
        """Return all (name, module) pairs for nn.Linear layers."""
        return [(n, m) for n, m in self.named_modules() if isinstance(m, nn.Linear)]


if __name__ == "__main__":
    config = TransformerConfig()
    model = Transformer(config)
    print(
        f"Model: {config.num_layers}L, d={config.d_model}, {config.num_heads}H, d_ff={config.d_ff}"
    )
    print(f"Parameters: {model.count_params():,}")
    print(f"Linear layers: {len(model.get_linear_layers())}")
    for name, layer in model.get_linear_layers():
        print(f"  {name}: {layer.weight.shape}")

    x = torch.randint(0, config.vocab_size, (1, 32))
    logits = model(x)
    print(f"\nForward pass: input {x.shape} -> logits {logits.shape}")
