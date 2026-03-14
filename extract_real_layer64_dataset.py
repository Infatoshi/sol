"""
Extract real activation datasets for the 64x64 volumetric-glass branch.

Outputs:
  - layer dataset for one learned layer
  - two-layer MLP block dataset
  - held-out token shard for model replacement tests
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable

import numpy as np
import torch

from tiny_transformer64_branch import (
    TinyBranchTransformer,
    get_batch,
    load_checkpoint,
    load_encoded_data,
    split_train_val,
)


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract real 64x64 layer/block datasets"
    )
    parser.add_argument(
        "--ckpt", type=str, default="checkpoints/tiny_transformer64_branch.pt"
    )
    parser.add_argument("--layer", type=str, default="blocks.0.mlp_in")
    parser.add_argument("--block", type=str, default="blocks.0")
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="artifacts/branch64")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    model: TinyBranchTransformer = load_checkpoint(args.ckpt).eval()
    data = load_encoded_data()
    _, val_data = split_train_val(data)

    layer_module = resolve_module(model, args.layer)
    block_module = resolve_module(model, args.block)
    block_out_module = block_module.mlp_out

    layer_inputs: list[torch.Tensor] = []
    layer_outputs: list[torch.Tensor] = []
    block_outputs: list[torch.Tensor] = []
    mlp_out_inputs: list[torch.Tensor] = []

    def capture_layer_input(module, inputs):
        layer_inputs.append(inputs[0].detach().cpu())

    def capture_layer_output(module, inputs, output):
        layer_outputs.append(output.detach().cpu())

    def capture_mlp_out_input(module, inputs):
        mlp_out_inputs.append(inputs[0].detach().cpu())

    def capture_mlp_out_output(module, inputs, output):
        block_outputs.append(output.detach().cpu())

    handles = [
        layer_module.register_forward_pre_hook(capture_layer_input),
        layer_module.register_forward_hook(capture_layer_output),
        block_out_module.register_forward_pre_hook(capture_mlp_out_input),
        block_out_module.register_forward_hook(capture_mlp_out_output),
    ]

    try:
        total = 0
        with torch.no_grad():
            while total < args.max_samples:
                x, _ = get_batch(val_data, args.batch_size, args.seq_len, device="cpu")
                _ = model(x)
                total += x.shape[0] * x.shape[1]
    finally:
        for handle in handles:
            handle.remove()

    x_layer = flatten_feature_batches(layer_inputs)[: args.max_samples].astype(
        np.float32
    )
    y_layer = flatten_feature_batches(layer_outputs)[: args.max_samples].astype(
        np.float32
    )
    h_post_gelu = flatten_feature_batches(mlp_out_inputs)[: args.max_samples].astype(
        np.float32
    )
    y_block = flatten_feature_batches(block_outputs)[: args.max_samples].astype(
        np.float32
    )

    layer_weight = layer_module.weight.detach().cpu().numpy().astype(np.float32)
    block_out_weight = block_out_module.weight.detach().cpu().numpy().astype(np.float32)

    layer_out_path = os.path.join(args.out_dir, "mlp64_layer_dataset.npz")
    np.savez(
        layer_out_path,
        x_layer=x_layer,
        y_layer=y_layer,
        layer_weight=layer_weight,
        layer_name=args.layer,
        block_name=args.block,
    )

    block_out_path = os.path.join(args.out_dir, "mlp64_block_dataset.npz")
    np.savez(
        block_out_path,
        x_block=x_layer,
        h_post_gelu=h_post_gelu,
        y_block=y_block,
        mlp_in_weight=layer_weight,
        mlp_out_weight=block_out_weight,
        block_name=args.block,
    )

    eval_tokens = val_data[: 4 * args.seq_len].numpy().astype(np.int64)
    np.save(os.path.join(args.out_dir, "eval_tokens.npy"), eval_tokens)

    print(f"Saved layer dataset: {layer_out_path}")
    print(f"Saved block dataset: {block_out_path}")
    print(
        f"x_layer: {x_layer.shape} | y_layer: {y_layer.shape} | y_block: {y_block.shape}"
    )


if __name__ == "__main__":
    main()
