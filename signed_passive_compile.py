"""
Signed/passive arithmetic compiler for the 64x64 falsification branch.

Supports:
  - signed weights
  - signed activations via x+ / x- split
  - passive column constraints via per-input gains
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CompiledSignedMatrix:
    positive: np.ndarray
    negative: np.ndarray
    gains: np.ndarray
    max_gain: float


def compile_signed_weight(weight: np.ndarray) -> CompiledSignedMatrix:
    w = weight.astype(np.float32)
    w_pos = np.maximum(w, 0.0)
    w_neg = np.maximum(-w, 0.0)
    pos_colsum = w_pos.sum(axis=0)
    neg_colsum = w_neg.sum(axis=0)
    gains = np.maximum.reduce([pos_colsum, neg_colsum, np.ones_like(pos_colsum)])
    p = (w_pos / gains[None, :]).astype(np.float32)
    n = (w_neg / gains[None, :]).astype(np.float32)
    if not np.all(p.sum(axis=0) <= 1.000001):
        raise ValueError("Positive rail violates passive column constraint")
    if not np.all(n.sum(axis=0) <= 1.000001):
        raise ValueError("Negative rail violates passive column constraint")
    return CompiledSignedMatrix(
        positive=p,
        negative=n,
        gains=gains.astype(np.float32),
        max_gain=float(gains.max()),
    )


def split_signed_inputs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = x.astype(np.float32)
    return np.maximum(x, 0.0), np.maximum(-x, 0.0)


def apply_compiled_operator(
    compiled: CompiledSignedMatrix,
    x: np.ndarray,
    positive_operator: np.ndarray | None = None,
    negative_operator: np.ndarray | None = None,
) -> np.ndarray:
    x_pos, x_neg = split_signed_inputs(x)
    p = positive_operator if positive_operator is not None else compiled.positive
    n = negative_operator if negative_operator is not None else compiled.negative
    u_pos = x_pos * compiled.gains
    u_neg = x_neg * compiled.gains
    return (u_pos @ p.T - u_neg @ p.T - u_pos @ n.T + u_neg @ n.T).astype(np.float32)


def exact_compiled_matrix(compiled: CompiledSignedMatrix) -> np.ndarray:
    return ((compiled.positive - compiled.negative) * compiled.gains[None, :]).astype(
        np.float32
    )


def verify_exactness(
    weight: np.ndarray, trials: int = 64, seed: int = 0
) -> dict[str, float]:
    rng = np.random.RandomState(seed)
    compiled = compile_signed_weight(weight)
    max_abs = 0.0
    rel_errs = []
    for _ in range(trials):
        x = rng.randn(weight.shape[1]).astype(np.float32)
        y_ref = weight @ x
        y_cmp = apply_compiled_operator(compiled, x)
        max_abs = max(max_abs, float(np.max(np.abs(y_ref - y_cmp))))
        rel = np.linalg.norm(y_ref - y_cmp) / (np.linalg.norm(y_ref) + 1e-10)
        rel_errs.append(float(rel))
    return {
        "max_abs_err": max_abs,
        "mean_rel_err": float(np.mean(rel_errs)),
        "max_gain": compiled.max_gain,
    }


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    w = rng.randn(64, 64).astype(np.float32)
    stats = verify_exactness(w)
    print(stats)
