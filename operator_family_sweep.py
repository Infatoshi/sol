"""
Operator Family Sweep on Tiny Frozen Classifier
==============================================

Compares the same tiny task across operator families:

1. Dense signed MLP (reference)
2. Nonnegative MLP (intensity-friendly)
3. Coherent SVD-parameterized MLP (interferometer / unitary-friendly)
4. Low-rank coherent SVD MLP

This does NOT do wave physics. It answers:
  which operator families can still learn the task before fabrication?
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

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


class DenseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_PIXELS, N_HIDDEN, bias=False)
        self.fc2 = nn.Linear(N_HIDDEN, N_CLASSES, bias=False)

    def forward(self, x):
        x = x.view(-1, N_PIXELS)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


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


class SVDLinear(nn.Module):
    """
    W = U diag(s) V^T
    U and V built from QR-orthonormalized parameters.
    """

    def __init__(self, in_features, out_features, rank=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = min(in_features, out_features) if rank is None else rank

        self.U_raw = nn.Parameter(torch.randn(out_features, out_features) * 0.05)
        self.V_raw = nn.Parameter(torch.randn(in_features, self.rank) * 0.05)
        self.s_raw = nn.Parameter(torch.randn(self.rank) * 0.05)

    def weight(self):
        U, _ = torch.linalg.qr(self.U_raw)  # (out, out)
        V, _ = torch.linalg.qr(self.V_raw)  # (in, rank)
        s = F.softplus(self.s_raw)
        return U[:, : self.rank] @ torch.diag(s) @ V.T

    def forward(self, x):
        return F.linear(x, self.weight())


class SVDMLP(nn.Module):
    def __init__(self, rank1=None, rank2=None):
        super().__init__()
        self.fc1 = SVDLinear(N_PIXELS, N_HIDDEN, rank=rank1)
        self.fc2 = SVDLinear(N_HIDDEN, N_CLASSES, rank=rank2)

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


def train_model(model, train_loader, test_loader, epochs=20):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for epoch in range(epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            loss = F.cross_entropy(model(imgs), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return evaluate(model, test_loader)


def main():
    train_ds, test_ds = get_dataset()
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)

    families = [
        ("Dense signed", DenseMLP()),
        ("Nonnegative", NonNegativeMLP()),
        ("SVD full-rank", SVDMLP(rank1=8, rank2=4)),
        ("SVD low-rank", SVDMLP(rank1=4, rank2=2)),
    ]

    results = []
    print("\n" + "=" * 70)
    print("OPERATOR FAMILY SWEEP")
    print("=" * 70)

    for name, model in families:
        print(f"\nTraining {name}...")
        acc = train_model(model, train_loader, test_loader)
        print(f"  accuracy = {acc:.2f}%")
        results.append((name, acc))

    print("\nSummary:")
    for name, acc in results:
        print(f"  {name:16s} {acc:6.2f}%")

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0a0a1a")
    ax.set_facecolor("#0e0e1e")
    names = [r[0] for r in results]
    accs = [r[1] for r in results]
    colors = ["#ff6b35", "#22c55e", "#00d4ff", "#a855f7"]
    ax.bar(names, accs, color=colors, alpha=0.8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)", color="#ccc")
    ax.set_title(
        "Tiny classifier accuracy by operator family",
        color="#e0e0e0",
        fontweight="bold",
    )
    ax.tick_params(colors="#999")
    ax.tick_params(axis="x", rotation=20)
    for i, a in enumerate(accs):
        ax.text(i, a + 1, f"{a:.1f}%", ha="center", color="white", fontweight="bold")
    plt.tight_layout()
    plt.savefig(
        "operator_family_sweep.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("Saved: operator_family_sweep.png")


if __name__ == "__main__":
    main()
