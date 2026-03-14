"""
Tiny POMMM-style FFT optics simulator
=====================================

This is a more faithful POMMM-style toy simulator than the abstract operator
version. It explicitly builds spatial fields, applies row/column masks, uses
FFTs as the Fourier-optics propagation primitive, and reads out per-row summed
outputs.

It is still simplified compared with the full Nature Photonics hardware, but
it captures the right operator family:
  spatial encoding -> modulation -> Fourier-style summation -> output readout

The goal is to answer one question:
  does a tiny nonnegative frozen classifier survive this operator family?
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 4
N_PIXELS = IMG_SIZE * IMG_SIZE
N_HIDDEN = 8
CLASSES = [0, 1, 2, 3]
N_CLASSES = len(CLASSES)


def get_dataset():
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
        ]
    )
    train = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test = datasets.MNIST("./data", train=False, download=True, transform=transform)

    class_map = {c: i for i, c in enumerate(CLASSES)}

    def filter_split(ds):
        xs, ys = [], []
        for img, label in ds:
            if label in class_map:
                xs.append(img)
                ys.append(class_map[label])
        xs = torch.stack(xs)
        ys = torch.tensor(ys, dtype=torch.long)
        return torch.utils.data.TensorDataset(xs, ys)

    return filter_split(train), filter_split(test)


class NonNegativeLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.05)

    @property
    def weight(self):
        return F.softplus(self.raw_weight)

    def forward(self, x):
        return F.linear(x, self.weight)


class NonNegativeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = NonNegativeLinear(N_PIXELS, N_HIDDEN)
        self.fc2 = NonNegativeLinear(N_HIDDEN, N_CLASSES)

    def forward(self, x):
        x = x.view(-1, N_PIXELS)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total


def train_baseline(epochs=20):
    train_ds, test_ds = get_dataset()
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)

    model = NonNegativeMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    print("\nTraining nonnegative tiny baseline...")
    for epoch in range(epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            loss = F.cross_entropy(model(imgs), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 5 == 0 or epoch == epochs - 1:
            acc = evaluate(model, test_loader)
            print(f"  epoch {epoch + 1:>2d}/{epochs} | acc={acc:.2f}%")

    final_acc = evaluate(model, test_loader)
    model = model.cpu().eval()
    print(f"  final baseline acc: {final_acc:.2f}%")
    return model, test_ds, final_acc


def fft_integrating_matvec(W, x, pad_factor=4, noise_rmse=0.0, rng=None):
    """
    Simplified spatial POMMM-style matvec.

    Construction:
      - each row of W becomes one spatial stripe
      - x is encoded along the horizontal axis
      - row-wise Hadamard modulation computes W[i,j] * x[j]
      - 1D FFT-style integration along the column axis sums the row
      - DC / zero-frequency component gives the row sum

    This is a toy Fourier-optics operator, but it captures the same
    modulation + summation structure.
    """
    n_out, n_in = W.shape
    nx = n_in * pad_factor

    field = np.zeros((n_out, nx), dtype=np.complex64)
    field[:, :n_in] = W * x[None, :]

    # Fourier plane: row-wise FFT. The zero-frequency bin is the row sum.
    fft_plane = np.fft.fft(field, axis=1)
    dc = np.real(fft_plane[:, 0])

    y = np.maximum(dc, 0.0).astype(np.float32)

    if noise_rmse > 0:
        if rng is None:
            rng = np.random.RandomState(0)
        scale = np.linalg.norm(y) / np.sqrt(y.size + 1e-10)
        noise = rng.randn(*y.shape).astype(np.float32) * (noise_rmse * scale)
        y = np.maximum(y + noise, 0.0)

    return y, field, fft_plane


class TinyPOMMMSim:
    def __init__(self, model, rmse1=0.0, rmse2=0.0, seed=0):
        self.W1 = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
        self.W2 = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
        self.rmse1 = rmse1
        self.rmse2 = rmse2
        self.rng = np.random.RandomState(seed)

    def predict_logits(self, x_batch):
        h_list = []
        for x in x_batch:
            h, _, _ = fft_integrating_matvec(
                self.W1, x, noise_rmse=self.rmse1, rng=self.rng
            )
            h = np.maximum(h, 0.0)
            h_list.append(h)
        h = np.stack(h_list, axis=0)

        y_list = []
        for v in h:
            y, _, _ = fft_integrating_matvec(
                self.W2, v, noise_rmse=self.rmse2, rng=self.rng
            )
            y_list.append(y)
        return np.stack(y_list, axis=0)


def evaluate_pommm(model, sim, test_ds):
    loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)
    model_dev = model.to(device)
    pt_correct = pom_correct = agree = total = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels_np = labels.numpy()
            x = imgs.view(-1, N_PIXELS).cpu().numpy()

            pt_pred = model_dev(imgs).argmax(1).cpu().numpy()
            pom_pred = sim.predict_logits(x).argmax(axis=1)

            pt_correct += int((pt_pred == labels_np).sum())
            pom_correct += int((pom_pred == labels_np).sum())
            agree += int((pt_pred == pom_pred).sum())
            total += len(labels_np)

    return {
        "pt_acc": 100 * pt_correct / total,
        "pom_acc": 100 * pom_correct / total,
        "agreement": 100 * agree / total,
    }


def main():
    model, test_ds, baseline = train_baseline()

    configs = [
        ("ideal", 0.0, 0.0),
        ("rmse=0.02", 0.02, 0.02),
        ("rmse=0.05", 0.05, 0.05),
        ("rmse=0.10", 0.10, 0.10),
    ]

    print("\nEvaluating FFT/POMMM-style operator family...")
    results = []
    for name, r1, r2 in configs:
        runs = []
        n_runs = 1 if r1 == 0 else 5
        for seed in range(n_runs):
            sim = TinyPOMMMSim(model, rmse1=r1, rmse2=r2, seed=seed)
            runs.append(evaluate_pommm(model, sim, test_ds))
        pt_acc = np.mean([r["pt_acc"] for r in runs])
        pom_acc = np.mean([r["pom_acc"] for r in runs])
        agree = np.mean([r["agreement"] for r in runs])
        results.append(
            {
                "name": name,
                "pt_acc": pt_acc,
                "pom_acc": pom_acc,
                "gap": pt_acc - pom_acc,
                "agree": agree,
            }
        )
        print(
            f"  {name:10s} | PyTorch {pt_acc:.2f}% | POMMM {pom_acc:.2f}% | gap {pt_acc - pom_acc:.2f}% | agree {agree:.2f}%"
        )

    # Create one visual example for the first layer.
    sample_x = test_ds[0][0].view(-1).numpy().astype(np.float32)
    sample_x = sample_x / (sample_x.max() + 1e-10)
    h, field1, fft1 = fft_integrating_matvec(
        model.fc1.weight.detach().cpu().numpy().astype(np.float32), sample_x
    )

    fig, axs = plt.subplots(2, 3, figsize=(15, 9), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    labels = [r["name"] for r in results]
    axs[0, 0].bar(labels, [r["pom_acc"] for r in results], color="#00d4ff", alpha=0.8)
    axs[0, 0].axhline(
        baseline, color="#ff6b35", ls="--", lw=1, label=f"PyTorch {baseline:.1f}%"
    )
    axs[0, 0].set_ylim(0, 100)
    axs[0, 0].set_title("Accuracy", color="#e0e0e0")
    axs[0, 0].legend(fontsize=8, facecolor="#151525", edgecolor="#333")

    axs[0, 1].bar(labels, [r["gap"] for r in results], color="#facc15", alpha=0.8)
    axs[0, 1].set_title("Accuracy gap", color="#e0e0e0")

    axs[0, 2].bar(labels, [r["agree"] for r in results], color="#22c55e", alpha=0.8)
    axs[0, 2].set_ylim(0, 100)
    axs[0, 2].set_title("Agreement", color="#e0e0e0")

    axs[1, 0].imshow(np.abs(field1), aspect="auto", cmap="inferno")
    axs[1, 0].set_title("Layer1 spatial modulation field", color="#e0e0e0")

    axs[1, 1].imshow(np.abs(fft1), aspect="auto", cmap="viridis")
    axs[1, 1].set_title("Fourier plane magnitude", color="#e0e0e0")

    axs[1, 2].bar(range(len(h)), h, color="#a855f7", alpha=0.8)
    axs[1, 2].set_title("Layer1 output (DC row sums)", color="#e0e0e0")

    plt.tight_layout()
    plt.savefig(
        "pommm_fft_sim.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
    )
    print("Saved: pommm_fft_sim.png")


if __name__ == "__main__":
    main()
