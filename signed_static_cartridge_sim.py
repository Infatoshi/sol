"""
Signed stacked static mask/lens cartridge simulator.

This extends the nonnegative cartridge primitive to signed frozen weights using
the exact arithmetic compile already validated elsewhere in the repo:

  W = P - N
  y = P(g ⊙ x) - N(g ⊙ x)

where:
  - P and N are passive, nonnegative optical masks
  - g is a per-input electronic gain vector that enforces passivity
  - subtraction happens electronically after optical readout

Scope of this stage:
  - signed weights
  - nonnegative inputs / activations
  - ReLU between optical layers

This is the right next step after the nonnegative Fourier-style cartridge:
it preserves the surviving optical operator family while solving the sign issue
without pretending a single passive optical rail can measure negative values.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from stacked_static_cartridge_sim import (
    OUT_DIR,
    PlaneCapture,
    StaticFourierLinear,
    cosine_similarity,
)


def make_signed_matrix(
    rng: np.random.RandomState, rows: int, cols: int, scale: float = 1.0
) -> np.ndarray:
    return (rng.randn(rows, cols).astype(np.float32) * scale).astype(np.float32)


def compile_signed_matrix(w: np.ndarray) -> dict[str, np.ndarray | float]:
    """
    Compile signed weights into passive positive and negative rails plus gains.

    For nonnegative input x:
      y = W x = (P (g ⊙ x)) - (N (g ⊙ x))

    with column-wise passivity constraints:
      sum_i P_ij <= 1
      sum_i N_ij <= 1
    """
    w_pos = np.maximum(w, 0.0).astype(np.float32)
    w_neg = np.maximum(-w, 0.0).astype(np.float32)

    pos_colsum = w_pos.sum(axis=0)
    neg_colsum = w_neg.sum(axis=0)
    gains = np.maximum.reduce([pos_colsum, neg_colsum, np.ones_like(pos_colsum)])

    p = (w_pos / gains[None, :]).astype(np.float32)
    n = (w_neg / gains[None, :]).astype(np.float32)

    assert np.all(p >= -1e-7)
    assert np.all(n >= -1e-7)
    assert np.all(p.sum(axis=0) <= 1.000001)
    assert np.all(n.sum(axis=0) <= 1.000001)

    return {
        "P": p,
        "N": n,
        "gains": gains.astype(np.float32),
        "W": w.astype(np.float32),
        "max_gain": float(gains.max()),
    }


def direct_two_layer_forward_signed(
    x_batch: np.ndarray, w1: np.ndarray, w2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    hidden = np.maximum(x_batch @ w1.T, 0.0).astype(np.float32)
    logits = (hidden @ w2.T).astype(np.float32)
    return hidden, logits


@dataclass
class DualRailCapture:
    positive: PlaneCapture
    negative: PlaneCapture
    gains: np.ndarray
    output: np.ndarray


class SignedStaticFourierLinear:
    def __init__(
        self,
        w: np.ndarray,
        pad_factor: int = 4,
        mask_rmse: float = 0.0,
        phase_sigma: float = 0.0,
        detector_noise: float = 0.0,
        seed: int = 0,
    ) -> None:
        compiled = compile_signed_matrix(w.astype(np.float32))
        self.compiled = compiled
        self.gains = compiled["gains"]
        self.positive = StaticFourierLinear(
            compiled["P"],
            pad_factor=pad_factor,
            mask_rmse=mask_rmse,
            phase_sigma=phase_sigma,
            detector_noise=detector_noise,
            seed=seed,
        )
        self.negative = StaticFourierLinear(
            compiled["N"],
            pad_factor=pad_factor,
            mask_rmse=mask_rmse,
            phase_sigma=phase_sigma,
            detector_noise=detector_noise,
            seed=seed + 1,
        )

    def forward(
        self, x: np.ndarray, capture: bool = False
    ) -> tuple[np.ndarray, DualRailCapture | None]:
        x_scaled = (x * self.gains).astype(np.float32)
        y_pos, cap_pos = self.positive.forward(x_scaled, capture=capture)
        y_neg, cap_neg = self.negative.forward(x_scaled, capture=capture)
        output = (y_pos - y_neg).astype(np.float32)
        if capture:
            assert cap_pos is not None and cap_neg is not None
            return output, DualRailCapture(
                positive=cap_pos,
                negative=cap_neg,
                gains=self.gains,
                output=output,
            )
        return output, None

    def forward_batch(self, x_batch: np.ndarray) -> np.ndarray:
        outputs = [self.forward(x, capture=False)[0] for x in x_batch]
        return np.stack(outputs, axis=0)


class SignedTwoLayerStaticCartridge:
    def __init__(
        self,
        w1: np.ndarray,
        w2: np.ndarray,
        pad_factor: int = 4,
        mask_rmse1: float = 0.0,
        mask_rmse2: float = 0.0,
        phase_sigma1: float = 0.0,
        phase_sigma2: float = 0.0,
        detector_noise1: float = 0.0,
        detector_noise2: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.layer1 = SignedStaticFourierLinear(
            w1,
            pad_factor=pad_factor,
            mask_rmse=mask_rmse1,
            phase_sigma=phase_sigma1,
            detector_noise=detector_noise1,
            seed=seed,
        )
        self.layer2 = SignedStaticFourierLinear(
            w2,
            pad_factor=pad_factor,
            mask_rmse=mask_rmse2,
            phase_sigma=phase_sigma2,
            detector_noise=detector_noise2,
            seed=seed + 11,
        )

    def predict(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = self.layer1.forward_batch(x_batch)
        hidden = np.maximum(hidden, 0.0).astype(np.float32)
        logits = self.layer2.forward_batch(hidden)
        return hidden, logits

    def capture_single(self, x: np.ndarray) -> tuple[DualRailCapture, DualRailCapture]:
        hidden, cap1 = self.layer1.forward(x, capture=True)
        hidden = np.maximum(hidden, 0.0).astype(np.float32)
        _, cap2 = self.layer2.forward(hidden, capture=True)
        assert cap1 is not None and cap2 is not None
        return cap1, cap2


def summarize_logits(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref_pred = reference.argmax(axis=1)
    cand_pred = candidate.argmax(axis=1)
    return {
        "mean_cosine": float(cosine_similarity(reference, candidate).mean()),
        "mae": float(np.mean(np.abs(reference - candidate))),
        "max_abs_err": float(np.max(np.abs(reference - candidate))),
        "top1_agreement": float((ref_pred == cand_pred).mean() * 100.0),
    }


def format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"cos={metrics['mean_cosine']:.6f} | "
        f"mae={metrics['mae']:.6f} | "
        f"max_err={metrics['max_abs_err']:.6f} | "
        f"top1={metrics['top1_agreement']:.2f}%"
    )


def build_synthetic_problem(
    seed: int, n_samples: int, n_in: int, n_hidden: int, n_out: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    x_batch = rng.rand(n_samples, n_in).astype(np.float32)
    w1 = make_signed_matrix(rng, n_hidden, n_in, scale=0.8)
    w2 = make_signed_matrix(rng, n_out, n_hidden, scale=0.8)
    return x_batch, w1, w2


def save_visualization(
    path: str,
    cap1: DualRailCapture,
    cap2: DualRailCapture,
    direct_logits: np.ndarray,
    optical_logits: np.ndarray,
) -> None:
    fig, axs = plt.subplots(2, 6, figsize=(20, 8), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    captures = [cap1, cap2]
    row_titles = ["Layer 1", "Layer 2"]
    titles = [
        "Positive mask",
        "Negative mask",
        "Positive Fourier",
        "Negative Fourier",
        "Differential output",
        "Input gains",
    ]

    for row, (cap, row_title) in enumerate(zip(captures, row_titles)):
        axs[row, 0].imshow(np.abs(cap.positive.mask), aspect="auto", cmap="viridis")
        axs[row, 1].imshow(np.abs(cap.negative.mask), aspect="auto", cmap="magma")
        axs[row, 2].imshow(np.abs(cap.positive.fourier), aspect="auto", cmap="inferno")
        axs[row, 3].imshow(np.abs(cap.negative.fourier), aspect="auto", cmap="inferno")
        axs[row, 4].bar(
            np.arange(cap.output.size),
            cap.output,
            color="#00d4ff" if row == 0 else "#22c55e",
            alpha=0.85,
        )
        axs[row, 5].bar(
            np.arange(cap.gains.size),
            cap.gains,
            color="#facc15",
            alpha=0.85,
        )
        axs[row, 0].set_ylabel(row_title, color="#e0e0e0")

    for col, title in enumerate(titles):
        axs[0, col].set_title(title, color="#e0e0e0")

    fig.suptitle(
        (
            "Signed stacked static cartridge\n"
            f"direct argmax={int(direct_logits.argmax())}, optical argmax={int(optical_logits.argmax())}"
        ),
        color="#f5f5f5",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Signed stacked static cartridge simulator"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--in-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--out-dim", type=int, default=4)
    parser.add_argument("--pad-factor", type=int, default=4)
    parser.add_argument(
        "--figure-name", type=str, default="signed_static_cartridge.png"
    )
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    x_batch, w1, w2 = build_synthetic_problem(
        seed=args.seed,
        n_samples=args.samples,
        n_in=args.in_dim,
        n_hidden=args.hidden_dim,
        n_out=args.out_dim,
    )
    _, direct_logits = direct_two_layer_forward_signed(x_batch, w1, w2)

    ideal_capture = None
    ideal_logits = None

    configs = [
        {"name": "ideal", "kwargs": {}},
        {"name": "mask_rmse=0.02", "kwargs": {"mask_rmse1": 0.02, "mask_rmse2": 0.02}},
        {
            "name": "phase_sigma=0.02",
            "kwargs": {"phase_sigma1": 0.02, "phase_sigma2": 0.02},
        },
        {
            "name": "mixed_noise",
            "kwargs": {
                "mask_rmse1": 0.02,
                "mask_rmse2": 0.02,
                "phase_sigma1": 0.02,
                "phase_sigma2": 0.02,
                "detector_noise1": 0.01,
                "detector_noise2": 0.01,
            },
        },
    ]

    print("Signed frozen two-layer static cartridge benchmark")
    print(
        f"  shapes: x=({args.in_dim},) -> signed W1=({args.hidden_dim}, {args.in_dim})"
        f" -> ReLU -> signed W2=({args.out_dim}, {args.hidden_dim})"
    )

    compiled1 = compile_signed_matrix(w1)
    compiled2 = compile_signed_matrix(w2)
    print(
        "  gains:"
        f" layer1 max={compiled1['max_gain']:.3f},"
        f" layer2 max={compiled2['max_gain']:.3f}"
    )

    for idx, config in enumerate(configs):
        cartridge = SignedTwoLayerStaticCartridge(
            w1,
            w2,
            pad_factor=args.pad_factor,
            seed=args.seed + idx * 17,
            **config["kwargs"],
        )
        _, optical_logits = cartridge.predict(x_batch)
        metrics = summarize_logits(direct_logits, optical_logits)
        print(f"  {config['name']:16s} | {format_metrics(metrics)}")
        if config["name"] == "ideal":
            ideal_capture = cartridge.capture_single(x_batch[0])
            ideal_logits = optical_logits[0]

    assert ideal_capture is not None and ideal_logits is not None
    figure_path = os.path.join(OUT_DIR, args.figure_name)
    save_visualization(
        figure_path,
        ideal_capture[0],
        ideal_capture[1],
        direct_logits[0],
        ideal_logits,
    )
    print(f"Saved: {figure_path}")


if __name__ == "__main__":
    main()
