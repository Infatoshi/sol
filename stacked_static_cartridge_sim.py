"""
Stacked static mask/lens cartridge simulator.

This script is the first concrete implementation of the post-pivot path:
  static modulation planes + Fourier propagation + coherent readout

It does not try to model a magical monolithic crystal. Instead, it models a
rigid write-once optical cartridge whose internals are physically closer to the
surviving POMMM / Fourier-style operator family:

  input amplitudes -> fanout plane -> frozen mask -> cylindrical-lens FFT
  -> coherent detector readout -> electronic glue -> next optical layer

The first implementation keeps the problem intentionally small:
  - nonnegative frozen weights
  - synthetic frozen two-layer network
  - electronic ReLU between optical layers
  - noise sweeps over mask RMSE / phase jitter / detector noise

The goal is not to claim "single crystal solved". The goal is to establish a
reusable, inspectable optical primitive for the next scaling step.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = "figures"


def rms(x: np.ndarray) -> float:
    return float(np.linalg.norm(x) / np.sqrt(x.size + 1e-12))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_flat = a.reshape(a.shape[0], -1)
    b_flat = b.reshape(b.shape[0], -1)
    num = np.sum(a_flat * b_flat, axis=1)
    den = np.linalg.norm(a_flat, axis=1) * np.linalg.norm(b_flat, axis=1) + 1e-12
    return num / den


def make_nonnegative_matrix(
    rng: np.random.RandomState, rows: int, cols: int, scale: float = 1.0
) -> np.ndarray:
    raw = rng.randn(rows, cols).astype(np.float32) * scale
    return np.log1p(np.exp(raw)).astype(np.float32)


def direct_two_layer_forward(
    x_batch: np.ndarray, w1: np.ndarray, w2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    hidden = np.maximum(x_batch @ w1.T, 0.0).astype(np.float32)
    logits = (hidden @ w2.T).astype(np.float32)
    return hidden, logits


def build_fanout_field(x: np.ndarray, n_out: int, pad_factor: int) -> np.ndarray:
    n_in = x.shape[0]
    padded_cols = n_in * pad_factor
    field = np.zeros((n_out, padded_cols), dtype=np.complex64)
    field[:, :n_in] = x[None, :].astype(np.complex64)
    return field


def compile_mask(
    w: np.ndarray,
    pad_factor: int,
    rng: np.random.RandomState,
    mask_rmse: float = 0.0,
    phase_sigma: float = 0.0,
) -> np.ndarray:
    n_out, n_in = w.shape
    padded_cols = n_in * pad_factor

    active = w.astype(np.float32).copy()
    if mask_rmse > 0:
        active = np.maximum(
            active
            + rng.randn(*active.shape).astype(np.float32) * (mask_rmse * rms(active)),
            0.0,
        )

    if phase_sigma > 0:
        phase = rng.randn(*active.shape).astype(np.float32) * phase_sigma
        active = active.astype(np.complex64) * np.exp(1j * phase).astype(np.complex64)
    else:
        active = active.astype(np.complex64)

    mask = np.zeros((n_out, padded_cols), dtype=np.complex64)
    mask[:, :n_in] = active
    return mask


@dataclass
class PlaneCapture:
    fanout: np.ndarray
    mask: np.ndarray
    modulated: np.ndarray
    fourier: np.ndarray
    output: np.ndarray


class StaticFourierLinear:
    """
    A single frozen optical layer:
      fanout -> static mask -> row-wise Fourier propagation -> coherent DC readout

    The row-wise FFT is the cylindrical-lens abstraction. Each output row gets
    its own replicated copy of the input vector, the mask applies the row's
    weights, and the DC component performs the optical summation.
    """

    def __init__(
        self,
        w: np.ndarray,
        pad_factor: int = 4,
        mask_rmse: float = 0.0,
        phase_sigma: float = 0.0,
        detector_noise: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.w = w.astype(np.float32)
        self.pad_factor = pad_factor
        self.mask_rmse = mask_rmse
        self.phase_sigma = phase_sigma
        self.detector_noise = detector_noise
        self.rng = np.random.RandomState(seed)
        self.mask = compile_mask(
            self.w,
            pad_factor=self.pad_factor,
            rng=self.rng,
            mask_rmse=self.mask_rmse,
            phase_sigma=self.phase_sigma,
        )

    def forward(
        self, x: np.ndarray, capture: bool = False
    ) -> tuple[np.ndarray, PlaneCapture | None]:
        field = build_fanout_field(x, self.w.shape[0], self.pad_factor)
        modulated = field * self.mask
        fourier = np.fft.fftshift(np.fft.fft(modulated, axis=1), axes=1).astype(
            np.complex64
        )

        dc_col = fourier.shape[1] // 2
        output = np.real(fourier[:, dc_col]).astype(np.float32)

        if self.detector_noise > 0:
            output = output + self.rng.randn(*output.shape).astype(np.float32) * (
                self.detector_noise * rms(output)
            )

        if capture:
            return output, PlaneCapture(
                fanout=field,
                mask=self.mask,
                modulated=modulated,
                fourier=fourier,
                output=output,
            )
        return output, None

    def forward_batch(self, x_batch: np.ndarray) -> np.ndarray:
        outputs = [self.forward(x, capture=False)[0] for x in x_batch]
        return np.stack(outputs, axis=0)


class TwoLayerStaticCartridge:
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
        self.layer1 = StaticFourierLinear(
            w1,
            pad_factor=pad_factor,
            mask_rmse=mask_rmse1,
            phase_sigma=phase_sigma1,
            detector_noise=detector_noise1,
            seed=seed,
        )
        self.layer2 = StaticFourierLinear(
            w2,
            pad_factor=pad_factor,
            mask_rmse=mask_rmse2,
            phase_sigma=phase_sigma2,
            detector_noise=detector_noise2,
            seed=seed + 1,
        )

    def predict(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = self.layer1.forward_batch(x_batch)
        hidden = np.maximum(hidden, 0.0).astype(np.float32)
        logits = self.layer2.forward_batch(hidden)
        return hidden, logits

    def capture_single(self, x: np.ndarray) -> tuple[PlaneCapture, PlaneCapture]:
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
    w1 = make_nonnegative_matrix(rng, n_hidden, n_in, scale=0.8)
    w2 = make_nonnegative_matrix(rng, n_out, n_hidden, scale=0.8)
    return x_batch, w1, w2


def save_visualization(
    path: str,
    cap1: PlaneCapture,
    cap2: PlaneCapture,
    direct_logits: np.ndarray,
    optical_logits: np.ndarray,
) -> None:
    fig, axs = plt.subplots(2, 5, figsize=(18, 8), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    plane_titles = [
        "Fanout amplitude",
        "Mask amplitude",
        "Mask phase",
        "Fourier magnitude",
        "Detector output",
    ]

    captures = [cap1, cap2]
    row_titles = ["Layer 1", "Layer 2"]

    for row, (cap, row_title) in enumerate(zip(captures, row_titles)):
        axs[row, 0].imshow(np.abs(cap.fanout), aspect="auto", cmap="magma")
        axs[row, 1].imshow(np.abs(cap.mask), aspect="auto", cmap="viridis")
        axs[row, 2].imshow(np.angle(cap.mask), aspect="auto", cmap="twilight")
        axs[row, 3].imshow(np.abs(cap.fourier), aspect="auto", cmap="inferno")
        axs[row, 4].bar(
            np.arange(cap.output.size),
            cap.output,
            color="#22c55e" if row == 0 else "#00d4ff",
            alpha=0.85,
        )
        axs[row, 4].set_ylim(0, max(1.0, float(cap.output.max()) * 1.15))
        axs[row, 0].set_ylabel(row_title, color="#e0e0e0")

    for col, title in enumerate(plane_titles):
        axs[0, col].set_title(title, color="#e0e0e0")

    fig.suptitle(
        (
            "Stacked static cartridge planes\n"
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
        description="Stacked static Fourier cartridge simulator"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--in-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--out-dim", type=int, default=4)
    parser.add_argument("--pad-factor", type=int, default=4)
    parser.add_argument(
        "--figure-name", type=str, default="stacked_static_cartridge.png"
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
    _, direct_logits = direct_two_layer_forward(x_batch, w1, w2)

    configs = [
        {
            "name": "ideal",
            "kwargs": {},
        },
        {
            "name": "mask_rmse=0.02",
            "kwargs": {"mask_rmse1": 0.02, "mask_rmse2": 0.02},
        },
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

    print("Frozen two-layer static cartridge benchmark")
    print(
        f"  shapes: x=({args.in_dim},) -> W1=({args.hidden_dim}, {args.in_dim})"
        f" -> ReLU -> W2=({args.out_dim}, {args.hidden_dim})"
    )
    print(f"  samples: {args.samples}")

    ideal_capture = None
    ideal_logits = None

    for idx, config in enumerate(configs):
        cartridge = TwoLayerStaticCartridge(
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
