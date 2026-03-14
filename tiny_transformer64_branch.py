"""
Tiny 64-dim transformer branch for the volumetric-glass falsification test.

This branch is intentionally small and explicit:
  - real learned 64x64 MLP layers
  - real activation distributions from TinyShakespeare
  - explicit mlp_in / GELU / mlp_out symbols for optical replacement tests
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = "data/tinyshakespeare.txt"


@dataclass
class TinyBranchConfig:
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    d_ff: int = 64
    vocab_size: int = 256
    max_seq_len: int = 128
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, config: TinyBranchConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.d_head = config.d_model // config.num_heads
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.d_head).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        q = self._reshape(self.q_proj(x))
        k = self._reshape(self.k_proj(x))
        v = self._reshape(self.v_proj(x))
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head**0.5)
        if causal_mask is not None:
            attn = attn.masked_fill(causal_mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(x.shape[0], x.shape[1], -1)
        return self.o_proj(out)


class BranchBlock(nn.Module):
    def __init__(self, config: TinyBranchConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp_in = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.mlp_out = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), causal_mask)
        x = x + self.mlp_out(F.gelu(self.mlp_in(self.norm2(x))))
        return x


class TinyBranchTransformer(nn.Module):
    def __init__(self, config: TinyBranchConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList(
            [BranchBlock(config) for _ in range(config.num_layers)]
        )
        self.norm_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        causal = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer(
            "causal_mask",
            causal.view(1, 1, config.max_seq_len, config.max_seq_len),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        pos = torch.arange(seq_len, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm_f(x)
        return self.lm_head(x)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def download_tinyshakespeare() -> str:
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    with open(DATA_PATH, "r", encoding="utf-8") as handle:
        return handle.read()


def encode_text(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def decode_tokens(tokens: list[int]) -> str:
    return bytes(tokens).decode("utf-8", errors="replace")


def load_encoded_data() -> torch.Tensor:
    return encode_text(download_tinyshakespeare())


def split_train_val(
    data: torch.Tensor, train_fraction: float = 0.9
) -> tuple[torch.Tensor, torch.Tensor]:
    split = int(len(data) * train_fraction)
    return data[:split], data[split:]


def get_batch(
    data: torch.Tensor, batch_size: int, seq_len: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def evaluate_next_token_loss(
    model: nn.Module,
    data: torch.Tensor,
    seq_len: int,
    batch_size: int,
    eval_steps: int,
    device: str,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_steps):
        x, y = get_batch(data, batch_size, seq_len, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    return float(sum(losses) / max(len(losses), 1))


@torch.no_grad()
def greedy_generate(
    model: nn.Module, prompt: str, max_new_tokens: int, device: str
) -> str:
    model.eval()
    idx = encode_text(prompt).unsqueeze(0).to(device)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.max_seq_len :]
        logits = model(idx_cond)[:, -1, :]
        next_token = logits.argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_token], dim=1)
    return decode_tokens(idx[0].tolist())


def checkpoint_payload(
    model: TinyBranchTransformer, extra: Optional[dict] = None
) -> dict:
    payload = {
        "config": asdict(model.config),
        "model_state": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    return payload


def load_checkpoint(path: str, map_location: str = "cpu") -> TinyBranchTransformer:
    payload = torch.load(path, map_location=map_location)
    config = TinyBranchConfig(**payload["config"])
    model = TinyBranchTransformer(config)
    model.load_state_dict(payload["model_state"])
    return model
