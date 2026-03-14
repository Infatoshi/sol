"""
Compose two fitted physical layers with electronic GELU between them.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from physical_replacement64 import (
    PhysicalSignedLinearTorch,
    compare_models_on_token_shard,
    set_module_by_name,
)
from tiny_transformer64_branch import load_checkpoint


def metric_summary(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref_norm = np.linalg.norm(reference, axis=1) + 1e-8
    cand_norm = np.linalg.norm(candidate, axis=1) + 1e-8
    cos = np.sum(reference * candidate, axis=1) / (ref_norm * cand_norm)
    top1 = np.argmax(reference, axis=1) == np.argmax(candidate, axis=1)
    return {
        "mean_cosine": float(np.mean(cos)),
        "p05_cosine": float(np.percentile(cos, 5)),
        "mae": float(np.mean(np.abs(reference - candidate))),
        "max_abs_err": float(np.max(np.abs(reference - candidate))),
        "top1_agreement": float(np.mean(top1) * 100.0),
    }


def gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))


def apply_physical_signed(artifact: np.lib.npyio.NpzFile, x: np.ndarray) -> np.ndarray:
    p = artifact["positive_T"].astype(np.float32)
    n = artifact["negative_T"].astype(np.float32)
    g = artifact["gains"].astype(np.float32)
    x_pos = np.maximum(x, 0.0)
    x_neg = np.maximum(-x, 0.0)
    u_pos = x_pos * g[None, :]
    u_neg = x_neg * g[None, :]
    return (u_pos @ p.T - u_neg @ p.T - u_pos @ n.T + u_neg @ n.T).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compose a fitted 64x64 optical MLP block"
    )
    parser.add_argument(
        "--block-dataset",
        type=str,
        default="artifacts/branch64/mlp64_block_dataset.npz",
    )
    parser.add_argument(
        "--mlp-in-artifact",
        type=str,
        default="artifacts/branch64/layer_fit/signed_layer_artifact.npz",
    )
    parser.add_argument(
        "--mlp-out-artifact",
        type=str,
        default="artifacts/branch64/mlp_out_fit/signed_layer_artifact.npz",
    )
    parser.add_argument(
        "--ckpt", type=str, default="checkpoints/tiny_transformer64_branch.pt"
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="artifacts/branch64/block_eval")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    block_ds = np.load(args.block_dataset)
    mlp_in = np.load(args.mlp_in_artifact)
    mlp_out = np.load(args.mlp_out_artifact)

    x_block = block_ds["x_block"].astype(np.float32)
    y_block = block_ds["y_block"].astype(np.float32)

    h_phys = apply_physical_signed(mlp_in, x_block)
    y_phys = apply_physical_signed(mlp_out, gelu_np(h_phys))
    block_metrics = metric_summary(y_block, y_phys)

    model_ref = load_checkpoint(args.ckpt).eval()
    model_test = load_checkpoint(args.ckpt).eval()
    set_module_by_name(
        model_test,
        "blocks.0.mlp_in",
        PhysicalSignedLinearTorch(
            mlp_in["positive_T"], mlp_in["negative_T"], mlp_in["gains"]
        ),
    )
    set_module_by_name(
        model_test,
        "blocks.0.mlp_out",
        PhysicalSignedLinearTorch(
            mlp_out["positive_T"], mlp_out["negative_T"], mlp_out["gains"]
        ),
    )
    token_shard = np.load(
        os.path.join(os.path.dirname(args.block_dataset), "eval_tokens.npy")
    )
    replacement_metrics = compare_models_on_token_shard(
        model_ref,
        model_test,
        token_shard,
        seq_len=model_ref.config.max_seq_len,
        device=args.device,
    )

    summary = {
        "block_metrics": block_metrics,
        "model_replacement_metrics": replacement_metrics,
    }
    np.savez(
        os.path.join(args.out_dir, "block_eval_artifact.npz"),
        x_block=x_block,
        y_ref=y_block,
        y_phys=y_phys,
    )
    with open(
        os.path.join(args.out_dir, "block_summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
