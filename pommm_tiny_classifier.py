"""
Tiny nonnegative classifier under a POMMM-style operator family.

This is not the passive-waveguide crystal. This is the free-space /
Hadamard+Fourier-style operator family suggested by the POMMM paper.

For a matrix-vector multiply y = W x with nonnegative W and x:
  1. Hadamard stage: elementwise multiply each row of W with x
  2. Optical summation stage: lens / FT integrates each row
  3. Outputs are the row sums => Wx

We simulate two modes:
  - exact POMMM operator (ideal)
  - noisy POMMM operator with layerwise normalized RMSE matching the paper regime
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


def pommm_matvec_exact(W, x):
    """
    Exact POMMM-style matrix-vector multiply.
    For each output row i, optics performs:
      y_i = sum_j W[i,j] * x[j]
    via Hadamard product + optical integration.
    """
    hadamard = W * x[None, :]
    return hadamard.sum(axis=1)


def add_normalized_rmse(y, rmse, rng):
    """
    Add Gaussian noise so that normalized RMSE is approximately the given value.
    """
    scale = np.linalg.norm(y) / np.sqrt(y.size + 1e-10)
    noise = rng.randn(*y.shape).astype(np.float32) * (rmse * scale)
    y_noisy = np.maximum(y + noise, 0.0)
    return y_noisy


class POMMMMLP:
    def __init__(self, model, rmse1=0.0, rmse2=0.0, seed=0):
        self.W1 = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
        self.W2 = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
        self.rmse1 = rmse1
        self.rmse2 = rmse2
        self.rng = np.random.RandomState(seed)

    def predict_logits(self, x_batch):
        # x_batch: (B, 16), nonnegative
        h = np.stack([pommm_matvec_exact(self.W1, x) for x in x_batch], axis=0)
        if self.rmse1 > 0:
            h = np.stack(
                [add_normalized_rmse(v, self.rmse1, self.rng) for v in h], axis=0
            )
        h = np.maximum(h, 0.0)

        y = np.stack([pommm_matvec_exact(self.W2, v) for v in h], axis=0)
        if self.rmse2 > 0:
            y = np.stack(
                [add_normalized_rmse(v, self.rmse2, self.rng) for v in y], axis=0
            )
        return y


def evaluate_pommm(model, pommm_model, test_ds):
    loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)
    model_dev = model.to(device)
    pt_correct = pom_correct = agree = total = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels_np = labels.numpy()
            x = imgs.view(-1, N_PIXELS).cpu().numpy()

            pt_pred = model_dev(imgs).argmax(1).cpu().numpy()
            pom_pred = pommm_model.predict_logits(x).argmax(axis=1)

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
        ("rmse=0.15", 0.15, 0.15),
    ]

    print("\nEvaluating POMMM-style operator family...")
    results = []
    for name, r1, r2 in configs:
        # Average over a few seeds for noisy settings.
        runs = []
        n_runs = 1 if r1 == 0 else 5
        for seed in range(n_runs):
            pommm = POMMMMLP(model, rmse1=r1, rmse2=r2, seed=seed)
            runs.append(evaluate_pommm(model, pommm, test_ds))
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

    # Compare operator families against the falsified passive-waveguide result.
    passive_waveguide_phys = 18.26  # from tiny useful 4x4 -> 8 -> 4 run
    passive_waveguide_gap = baseline - passive_waveguide_phys

    fig, axs = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    labels = [r["name"] for r in results]
    accs = [r["pom_acc"] for r in results]
    gaps = [r["gap"] for r in results]
    agrees = [r["agree"] for r in results]

    axs[0].bar(labels, accs, color="#00d4ff", alpha=0.8)
    axs[0].axhline(
        baseline, color="#ff6b35", ls="--", lw=1, label=f"PyTorch {baseline:.1f}%"
    )
    axs[0].axhline(
        passive_waveguide_phys,
        color="#ef4444",
        ls="--",
        lw=1,
        label=f"Passive waveguide {passive_waveguide_phys:.1f}%",
    )
    axs[0].set_ylim(0, 100)
    axs[0].set_title("Accuracy", color="#e0e0e0")
    axs[0].legend(fontsize=8, facecolor="#151525", edgecolor="#333")

    axs[1].bar(labels, gaps, color="#facc15", alpha=0.8)
    axs[1].axhline(passive_waveguide_gap, color="#ef4444", ls="--", lw=1)
    axs[1].set_title("Accuracy gap vs PyTorch", color="#e0e0e0")

    axs[2].bar(labels, agrees, color="#22c55e", alpha=0.8)
    axs[2].set_ylim(0, 100)
    axs[2].set_title("Agreement with PyTorch", color="#e0e0e0")

    plt.tight_layout()
    plt.savefig(
        "pommm_tiny_classifier.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("Saved: pommm_tiny_classifier.png")


if __name__ == "__main__":
    main()
