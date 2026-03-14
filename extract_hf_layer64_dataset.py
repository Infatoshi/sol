"""
Extract a real learned 64x64 layer dataset from a Hugging Face causal LM.

Default target:
  calum/tinystories-gpt2-3M
  transformer.h.0.attn.c_proj   (64x64)
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_module(root: torch.nn.Module, dotted_name: str) -> torch.nn.Module:
    module = root
    for token in dotted_name.split("."):
        if token.isdigit():
            module = module[int(token)]  # type: ignore[index]
        else:
            module = getattr(module, token)
    return module


def flatten_feature_batches(chunks: Iterable[torch.Tensor]) -> np.ndarray:
    arrays = [
        chunk.detach().cpu().reshape(-1, chunk.shape[-1]).numpy() for chunk in chunks
    ]
    return (
        np.concatenate(arrays, axis=0)
        if arrays
        else np.zeros((0, 64), dtype=np.float32)
    )


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract HF learned 64x64 layer dataset"
    )
    parser.add_argument("--model-id", type=str, default="calum/tinystories-gpt2-3M")
    parser.add_argument("--layer", type=str, default="transformer.h.0.attn.c_proj")
    parser.add_argument("--text-path", type=str, default="data/tinyshakespeare.txt")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="artifacts/hf64")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_id).to(args.device).eval()
    layer_module = resolve_module(model, args.layer)

    text = load_text(args.text_path)
    token_ids = tokenizer(text, return_tensors="pt").input_ids[0]

    layer_inputs: list[torch.Tensor] = []
    layer_outputs: list[torch.Tensor] = []

    def capture_layer_input(module, inputs):
        layer_inputs.append(inputs[0].detach().cpu())

    def capture_layer_output(module, inputs, output):
        layer_outputs.append(output.detach().cpu())

    handles = [
        layer_module.register_forward_pre_hook(capture_layer_input),
        layer_module.register_forward_hook(capture_layer_output),
    ]

    try:
        total = 0
        with torch.no_grad():
            for start in range(
                0, max(1, len(token_ids) - args.seq_len - 1), args.seq_len
            ):
                x = token_ids[start : start + args.seq_len]
                if len(x) != args.seq_len:
                    continue
                _ = model(x.unsqueeze(0).to(args.device))
                total += args.seq_len
                if total >= args.max_samples:
                    break
    finally:
        for handle in handles:
            handle.remove()

    x_layer = flatten_feature_batches(layer_inputs)[: args.max_samples].astype(
        np.float32
    )
    y_layer = flatten_feature_batches(layer_outputs)[: args.max_samples].astype(
        np.float32
    )

    weight = layer_module.weight.detach().cpu().numpy()
    if weight.shape[0] == weight.shape[1]:
        layer_weight = weight.T.astype(np.float32)
    else:
        raise ValueError(f"Target layer is not square: {weight.shape}")

    np.savez(
        os.path.join(args.out_dir, "hf_layer64_dataset.npz"),
        x_layer=x_layer,
        y_layer=y_layer,
        layer_weight=layer_weight,
        layer_name=args.layer,
        model_id=args.model_id,
    )
    np.save(
        os.path.join(args.out_dir, "eval_tokens.npy"),
        token_ids[: max(args.seq_len * 8, args.seq_len + 1)].numpy().astype(np.int64),
    )
    print(
        f"Saved HF layer dataset: {os.path.join(args.out_dir, 'hf_layer64_dataset.npz')}"
    )
    print(
        f"x_layer: {x_layer.shape} | y_layer: {y_layer.shape} | weight: {layer_weight.shape}"
    )


if __name__ == "__main__":
    main()
