"""
Fit one real learned 64x64 layer into the new volumetric-glass substrate.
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
from signed_passive_compile import (
    apply_compiled_operator,
    compile_signed_weight,
    split_signed_inputs,
    verify_exactness,
)
from tiny_transformer64_branch import load_checkpoint
from volumetric_glass64 import GlassDesignConfig, fit_positive_operator


def metric_summary(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref_norm = np.linalg.norm(reference, axis=1) + 1e-8
    cand_norm = np.linalg.norm(candidate, axis=1) + 1e-8
    cos = np.sum(reference * candidate, axis=1) / (ref_norm * cand_norm)
    top1 = np.argmax(reference, axis=1) == np.argmax(candidate, axis=1)
    rel_rmse = np.sqrt(np.mean((reference - candidate) ** 2, axis=1)) / (
        np.sqrt(np.mean(reference**2, axis=1)) + 1e-8
    )
    return {
        "mean_cosine": float(np.mean(cos)),
        "p05_cosine": float(np.percentile(cos, 5)),
        "mae": float(np.mean(np.abs(reference - candidate))),
        "max_abs_err": float(np.max(np.abs(reference - candidate))),
        "mean_rel_rmse": float(np.mean(rel_rmse)),
        "top1_agreement": float(np.mean(top1) * 100.0),
    }


def make_split_indices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(n)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    return idx[:n_train], idx[n_train : n_train + n_val], idx[n_train + n_val :]


def build_positive_dataset(
    inputs_signed: np.ndarray, positive_matrix: np.ndarray, gains: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x_pos, x_neg = split_signed_inputs(inputs_signed)
    u_pos = x_pos * gains[None, :]
    u_neg = x_neg * gains[None, :]
    x_nonneg = np.concatenate([u_pos, u_neg], axis=0).astype(np.float32)
    y_nonneg = np.concatenate(
        [u_pos @ positive_matrix.T, u_neg @ positive_matrix.T], axis=0
    ).astype(np.float32)
    return x_nonneg, y_nonneg


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a real learned 64x64 layer")
    parser.add_argument(
        "--dataset", type=str, default="artifacts/branch64/mlp64_layer_dataset.npz"
    )
    parser.add_argument(
        "--ckpt", type=str, default="checkpoints/tiny_transformer64_branch.pt"
    )
    parser.add_argument("--weight-key", type=str, default="layer_weight")
    parser.add_argument("--input-key", type=str, default="x_layer")
    parser.add_argument("--output-key", type=str, default="y_layer")
    parser.add_argument("--layer-name", type=str, default="blocks.0.mlp_in")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--snapshot-every", type=int, default=50)
    parser.add_argument("--delta-n-max", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="artifacts/branch64/layer_fit")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--hf-model-id", type=str, default="")
    parser.add_argument("--eval-seq-len", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dataset = np.load(args.dataset)
    x = dataset[args.input_key].astype(np.float32)
    y_ref = dataset[args.output_key].astype(np.float32)
    weight = dataset[args.weight_key].astype(np.float32)
    layer_name = (
        str(dataset["layer_name"]) if "layer_name" in dataset else args.layer_name
    )

    exact_stats = verify_exactness(weight)
    compiled = compile_signed_weight(weight)
    train_idx, val_idx, test_idx = make_split_indices(len(x))

    pos_inputs, pos_targets = build_positive_dataset(
        x, compiled.positive, compiled.gains
    )
    neg_inputs, neg_targets = build_positive_dataset(
        x, compiled.negative, compiled.gains
    )

    n = len(x)
    pos_train = np.concatenate([train_idx, train_idx + n])
    pos_val = np.concatenate([val_idx, val_idx + n])
    pos_test = np.concatenate([test_idx, test_idx + n])

    basis_inputs = np.diag(compiled.gains).astype(np.float32)
    basis_targets_pos = np.maximum(weight, 0.0).T.astype(np.float32)
    basis_targets_neg = np.maximum(-weight, 0.0).T.astype(np.float32)

    config = GlassDesignConfig(delta_n_max=args.delta_n_max)

    pos_result = fit_positive_operator(
        pos_inputs[pos_train],
        pos_targets[pos_train],
        pos_inputs[pos_val],
        pos_targets[pos_val],
        basis_inputs,
        basis_targets_pos,
        output_dir=os.path.join(args.out_dir, "positive"),
        config=config,
        steps=args.steps,
        batch_size=args.batch_size,
        log_every=args.log_every,
        snapshot_every=args.snapshot_every,
        seed=args.seed,
    )
    neg_result = fit_positive_operator(
        neg_inputs[pos_train],
        neg_targets[pos_train],
        neg_inputs[pos_val],
        neg_targets[pos_val],
        basis_inputs,
        basis_targets_neg,
        output_dir=os.path.join(args.out_dir, "negative"),
        config=config,
        steps=args.steps,
        batch_size=args.batch_size,
        log_every=args.log_every,
        snapshot_every=args.snapshot_every,
        seed=args.seed + 1,
    )

    y_test_phys = apply_compiled_operator(
        compiled,
        x[test_idx],
        positive_operator=pos_result["T_phys"],
        negative_operator=neg_result["T_phys"],
    )
    layer_metrics = metric_summary(y_ref[test_idx], y_test_phys)

    if args.hf_model_id:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(args.hf_model_id).eval()
        ref_model = AutoModelForCausalLM.from_pretrained(args.hf_model_id).eval()
        seq_len = args.eval_seq_len
    else:
        model = load_checkpoint(args.ckpt).eval()
        ref_model = load_checkpoint(args.ckpt).eval()
        seq_len = int(ref_model.config.max_seq_len)

    replacement = PhysicalSignedLinearTorch(
        pos_result["T_phys"], neg_result["T_phys"], compiled.gains
    )
    set_module_by_name(model, layer_name, replacement)
    token_shard = np.load(
        os.path.join(os.path.dirname(args.dataset), "eval_tokens.npy")
    )
    replacement_metrics = compare_models_on_token_shard(
        ref_model,
        model,
        token_shard,
        seq_len=seq_len,
        device=args.device,
    )

    summary = {
        "layer_name": layer_name,
        "exact_compile": exact_stats,
        "compiled_max_gain": compiled.max_gain,
        "positive_fit": {
            "best_val_cos": pos_result["best_val_cos"],
            **pos_result["final_metrics"],
        },
        "negative_fit": {
            "best_val_cos": neg_result["best_val_cos"],
            **neg_result["final_metrics"],
        },
        "heldout_layer_metrics": layer_metrics,
        "model_replacement_metrics": replacement_metrics,
    }
    np.savez(
        os.path.join(args.out_dir, "signed_layer_artifact.npz"),
        positive_T=pos_result["T_phys"].astype(np.float32),
        negative_T=neg_result["T_phys"].astype(np.float32),
        gains=compiled.gains.astype(np.float32),
        weight=weight.astype(np.float32),
        x_test=x[test_idx].astype(np.float32),
        y_ref_test=y_ref[test_idx].astype(np.float32),
        y_phys_test=y_test_phys.astype(np.float32),
    )
    with open(
        os.path.join(args.out_dir, "layer_summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
