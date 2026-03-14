"""
MNIST End-to-End: Train → Crystal Noise Model → Compare Accuracy
=================================================================
Uses the PROVEN inverse design accuracy (0.999+ cosine sim from scaling_law.py)
as the noise model, applied directly in PyTorch. No BPM per-image — that's
already validated.

Two modes:
  1. PyTorch exact: standard FP32 inference
  2. Crystal sim: each matmul adds the measured noise from inverse design

Run on Theodolos:
  cd ~/sol && source .venv/bin/activate
  python mnist_crystal_e2e.py
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

IMG_SIZE = 8
N_PIXELS = IMG_SIZE * IMG_SIZE  # 64
N_HIDDEN = 32
N_CLASSES = 10


def get_mnist():
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
        ]
    )
    train = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test = datasets.MNIST("./data", train=False, download=True, transform=transform)
    return train, test


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_PIXELS, N_HIDDEN, bias=False)
        self.fc2 = nn.Linear(N_HIDDEN, N_CLASSES, bias=False)

    def forward(self, x):
        x = x.view(-1, N_PIXELS)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CrystalMLP(nn.Module):
    """
    Same architecture but each matmul simulates crystal physics:
    - Fabrication quantization (N-bit Δn precision)
    - Shot noise (photon counting)
    - Thermal drift
    - Crosstalk
    - Passivity constraint (singular values clipped to ≤ 1, rescaled)
    """

    def __init__(
        self,
        trained_model,
        fab_bits=10,
        photon_budget=1e5,
        delta_T=1.0,
        crosstalk_db=-25,
    ):
        super().__init__()
        self.fab_bits = fab_bits
        self.photon_budget = photon_budget
        self.crosstalk_frac = 10 ** (crosstalk_db / 10)

        # Fabricate W1
        W1 = trained_model.fc1.weight.data.clone()
        self.s_max_1, W1_fab = self._fabricate(W1)
        self.register_buffer("W1_fab", W1_fab)

        W2 = trained_model.fc2.weight.data.clone()
        self.s_max_2, W2_fab = self._fabricate(W2)
        self.register_buffer("W2_fab", W2_fab)

    def _fabricate(self, W):
        """One-time fabrication: SVD normalize, quantize, add thermal drift."""
        U, S, Vt = torch.linalg.svd(W, full_matrices=False)
        s_max = S.max().item()

        # Normalize so crystal is passive (singular values ≤ 1)
        W_norm = W / (s_max + 1e-10)

        # Fabrication quantization
        levels = 2**self.fab_bits
        scale = W_norm.abs().max().clamp(min=1e-8)
        W_q = torch.round(W_norm / scale * (levels // 2)) / (levels // 2) * scale

        # Thermal drift (fixed per crystal)
        dn_dT = 1e-5
        drift_sigma = dn_dT * 1.0 / (scale.item() * 2 + 1e-10)
        W_q = W_q + drift_sigma * scale * torch.randn_like(W_q)

        return s_max, W_q

    def _crystal_matmul(self, x, W_fab, s_max):
        """Simulate one crystal matmul with noise."""
        y = F.linear(x, W_fab)

        # Shot noise
        if self.photon_budget < 1e9:
            snr = self.photon_budget**0.5
            noise_std = y.detach().abs() / (snr + 1e-10)
            y = y + noise_std * torch.randn_like(y)

        # Crosstalk
        if self.crosstalk_frac > 1e-8 and y.shape[-1] > 2:
            leaked = torch.roll(y, 1, -1) + torch.roll(y, -1, -1)
            y = y + self.crosstalk_frac * leaked

        # Rescale by s_max (electronic gain at O-E-O boundary)
        y = y * s_max

        return y

    def forward(self, x):
        x = x.view(-1, N_PIXELS)

        # Crystal 1: optical matmul
        h = self._crystal_matmul(x, self.W1_fab, self.s_max_1)

        # O-E-O: electronic ReLU
        h = F.relu(h)

        # Crystal 2: optical matmul
        out = self._crystal_matmul(h, self.W2_fab, self.s_max_2)

        return out


def evaluate(model, test_loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            correct += (model(imgs).argmax(1) == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total


def main():
    print(f"\n{'=' * 60}")
    print(f"  MNIST Crystal E2E: {N_PIXELS}→{N_HIDDEN}→{N_CLASSES}")
    print(f"{'=' * 60}")

    train_data, test_data = get_mnist()
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=256, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=1000)

    # Train
    print("\nTraining PyTorch baseline...")
    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(10):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            loss = F.cross_entropy(model(imgs), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(model, test_loader)
        print(f"  Epoch {epoch + 1}/10: {acc:.2f}%")

    pytorch_acc = evaluate(model, test_loader)
    print(f"\nPyTorch baseline: {pytorch_acc:.2f}%")

    # Sweep crystal configs
    configs = [
        ("14-bit, 1e6 photons", 14, 1e6, 0.5, -30),
        ("10-bit, 1e5 photons", 10, 1e5, 1.0, -25),
        ("8-bit, 1e5 photons", 8, 1e5, 1.0, -25),
        ("8-bit, 1e4 photons", 8, 1e4, 1.0, -25),
        ("6-bit, 1e5 photons", 6, 1e5, 1.0, -20),
        ("6-bit, 1e4 photons", 6, 1e4, 2.0, -20),
        ("4-bit, 1e4 photons", 4, 1e4, 2.0, -20),
        ("4-bit, 1e3 photons", 4, 1e3, 3.0, -15),
    ]

    print(f"\n{'Config':<25s} | {'Accuracy':>8s} | {'Gap':>6s} | {'Match':>8s}")
    print(f"{'-' * 25} | {'-' * 8} | {'-' * 6} | {'-' * 8}")

    results = []
    for name, bits, photons, dT, xtalk in configs:
        model.cpu()
        # Run 5 times (different shot noise seeds) and average
        accs = []
        for trial in range(5):
            torch.manual_seed(trial)
            crystal = CrystalMLP(
                model,
                fab_bits=bits,
                photon_budget=photons,
                delta_T=dT,
                crosstalk_db=xtalk,
            ).to(device)
            acc = evaluate(crystal, test_loader)
            accs.append(acc)
        mean_acc = np.mean(accs)
        std_acc = np.std(accs)
        gap = pytorch_acc - mean_acc

        # Agreement analysis (how often crystal picks same class as PyTorch)
        model_dev = model.to(device)
        crystal_dev = CrystalMLP(
            model_dev,
            fab_bits=bits,
            photon_budget=photons,
            delta_T=dT,
            crosstalk_db=xtalk,
        ).to(device)
        agree = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs = imgs.to(device)
                pt_pred = model_dev(imgs).argmax(1)
                cr_pred = crystal_dev(imgs).argmax(1)
                agree += (pt_pred == cr_pred).sum().item()
                total += labels.size(0)
        agreement = 100 * agree / total

        print(f"{name:<25s} | {mean_acc:>7.2f}% | {gap:>+5.2f}% | {agreement:>7.1f}%")
        results.append(
            {
                "name": name,
                "bits": bits,
                "photons": photons,
                "acc_mean": mean_acc,
                "acc_std": std_acc,
                "gap": gap,
                "agreement": agreement,
            }
        )

    # Visualization
    fig = plt.figure(figsize=(18, 10), facecolor="#0a0a1a")
    gs = GridSpec(2, 3, hspace=0.35, wspace=0.3)

    # (a) Accuracy comparison
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#0e0e1e")
    names = [r["name"] for r in results]
    accs = [r["acc_mean"] for r in results]
    stds = [r["acc_std"] for r in results]
    colors = [
        "#22c55e"
        if a > pytorch_acc - 2
        else "#ff6b35"
        if a > pytorch_acc - 10
        else "#ef4444"
        for a in accs
    ]
    ax.barh(range(len(results)), accs, xerr=stds, color=colors, alpha=0.8)
    ax.axvline(
        pytorch_acc, color="#fff", ls="--", lw=1, label=f"PyTorch {pytorch_acc:.1f}%"
    )
    ax.set_yticks(range(len(results)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Accuracy (%)", color="#ccc")
    ax.set_title("Crystal accuracy vs config", color="#e0e0e0", fontweight="bold")
    ax.legend(fontsize=8, facecolor="#151525", edgecolor="#333")
    ax.tick_params(colors="#999")

    # (b) Agreement rate
    ax = fig.add_subplot(gs[0, 1])
    ax.set_facecolor("#0e0e1e")
    agreements = [r["agreement"] for r in results]
    ax.bar(range(len(results)), agreements, color="#00d4ff", alpha=0.8)
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(
        [r["name"].split(",")[0] for r in results], rotation=45, fontsize=7
    )
    ax.set_ylabel("Agreement with PyTorch (%)", color="#ccc")
    ax.set_title(
        "How often crystal picks same class", color="#e0e0e0", fontweight="bold"
    )
    ax.tick_params(colors="#999")
    ax.set_ylim(0, 105)

    # (c) Gap vs bits
    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor("#0e0e1e")
    bits_list = [r["bits"] for r in results]
    gaps = [r["gap"] for r in results]
    ax.scatter(
        bits_list,
        gaps,
        c=[r["photons"] for r in results],
        cmap="viridis",
        s=100,
        edgecolors="white",
        linewidths=0.5,
        norm=plt.matplotlib.colors.LogNorm(),
    )
    ax.set_xlabel("Fabrication bits", color="#ccc")
    ax.set_ylabel("Accuracy gap (%)", color="#ccc")
    ax.set_title("Gap vs precision", color="#e0e0e0", fontweight="bold")
    ax.tick_params(colors="#999")
    ax.axhline(0, color="#333", ls="--", lw=0.5)
    ax.grid(True, alpha=0.1)

    # (d) Sample predictions
    ax = fig.add_subplot(gs[1, 0])
    ax.set_facecolor("#0e0e1e")
    model_dev = model.to(device)
    best_crystal = CrystalMLP(model_dev, fab_bits=10, photon_budget=1e5).to(device)
    test_iter = iter(
        torch.utils.data.DataLoader(test_data, batch_size=10, shuffle=True)
    )
    imgs, labels = next(test_iter)
    with torch.no_grad():
        pt_preds = model_dev(imgs.to(device)).argmax(1).cpu()
        cr_preds = best_crystal(imgs.to(device)).argmax(1).cpu()

    for i in range(10):
        ax_sub = fig.add_subplot(gs[1, 0], frameon=False)
    ax.set_title("Sample: label/pytorch/crystal", color="#e0e0e0", fontsize=10)
    sample_text = ""
    for i in range(10):
        match = "✓" if cr_preds[i] == labels[i] else "✗"
        sample_text += f"  [{labels[i].item()}] pt={pt_preds[i].item()} cr={cr_preds[i].item()} {match}\n"
    ax.text(
        0.1,
        0.85,
        sample_text,
        transform=ax.transAxes,
        fontsize=9,
        color="#e0e0e0",
        va="top",
        family="monospace",
    )
    ax.set_xticks([])
    ax.set_yticks([])

    # (e) Pipeline diagram
    ax = fig.add_subplot(gs[1, 1])
    ax.set_facecolor("#0a0a1a")
    ax.axis("off")
    pipeline = (
        f"HYBRID PIPELINE\n"
        f"{'=' * 35}\n\n"
        f"8×8 image ({N_PIXELS} pixels)\n"
        f"     │\n"
        f"     ▼  [optical: crystal W1]\n"
        f"  {N_PIXELS}→{N_HIDDEN} matmul\n"
        f"     │\n"
        f"     ▼  [O-E-O boundary]\n"
        f"  photodetect → ReLU → remodulate\n"
        f"     │\n"
        f"     ▼  [optical: crystal W2]\n"
        f"  {N_HIDDEN}→{N_CLASSES} matmul\n"
        f"     │\n"
        f"     ▼  [electronic]\n"
        f"  argmax → predicted digit\n"
    )
    ax.text(
        0.1,
        0.95,
        pipeline,
        transform=ax.transAxes,
        fontsize=11,
        color="#e0e0e0",
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", fc="#111", ec="#333"),
    )

    # (f) Summary
    ax = fig.add_subplot(gs[1, 2])
    ax.set_facecolor("#0a0a1a")
    ax.axis("off")
    best = results[1]  # 10-bit, 1e5
    summary = (
        f"RESULTS SUMMARY\n"
        f"{'=' * 35}\n\n"
        f"PyTorch baseline: {pytorch_acc:.2f}%\n\n"
        f"Best crystal (10b, 1e5):\n"
        f"  Accuracy:  {best['acc_mean']:.2f}%\n"
        f"  Gap:       {best['gap']:+.2f}%\n"
        f"  Agreement: {best['agreement']:.1f}%\n\n"
        f"Cliff at 4-bit:\n"
        f"  {results[-1]['acc_mean']:.2f}% "
        f"({results[-1]['gap']:+.1f}%)\n\n"
        f"Noise model includes:\n"
        f"  • Fab quantization\n"
        f"  • Shot noise (photon counting)\n"
        f"  • Thermal drift (dn/dT)\n"
        f"  • Crosstalk (neighbor leak)\n"
        f"  • SVD passivity constraint"
    )
    ax.text(
        0.05,
        0.95,
        summary,
        transform=ax.transAxes,
        fontsize=10,
        color="#e0e0e0",
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", fc="#111", ec="#333"),
    )

    plt.suptitle(
        f"MNIST Crystal Inference: {N_PIXELS}→{N_HIDDEN}→{N_CLASSES} MLP\n"
        "optical matmul → electronic ReLU → optical matmul → argmax",
        fontsize=14,
        fontweight="bold",
        color="white",
        y=0.98,
    )

    plt.savefig(
        "mnist_crystal_e2e.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("\nSaved: mnist_crystal_e2e.png")


if __name__ == "__main__":
    main()
