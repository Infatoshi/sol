"""
Signed Crystal Compiler Demo
============================

Goal:
  Train a tiny signed MLP normally in PyTorch, then compile each linear layer
  into a crystal-friendly representation that handles:

  1. negative weights via dual-rail (positive crystal + negative crystal)
  2. passive splitting constraints via per-input gain normalization

For ReLU-hidden MLPs with nonnegative inputs/activations, this compile is
mathematically exact in floating point:

  W = W+ - W-
  y = W x = (W+ x) - (W- x)

If any input column would require more than unit outgoing optical power,
we factor that out as an electronic/laser gain on the input channel.

This script verifies:
  - layer-level exactness on random vectors
  - full-model agreement on a tiny classifier

It does NOT yet solve the physical inverse-design problem of realizing each
positive crystal transfer in wave optics. It solves the arithmetic compile.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import json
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


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_PIXELS, N_HIDDEN, bias=False)
        self.fc2 = nn.Linear(N_HIDDEN, N_CLASSES, bias=False)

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

    model = TinyMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    print("\nTraining signed baseline MLP...")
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

    baseline = evaluate(model, test_loader)
    model = model.cpu().eval()
    print(f"  final baseline acc: {baseline:.2f}%")
    return model, test_ds, baseline


def compile_signed_matrix(W: np.ndarray):
    """
    Compile a signed matrix into two passive positive matrices plus per-input gains.

    For nonnegative input x:
      y = W x = (W+ - W-) x

    Passive optical constraint per input column j:
      sum_i P_ij <= 1 and sum_i N_ij <= 1

    We satisfy that by factoring out a per-column gain g_j:
      g_j = max(sum_i W+_ij, sum_i W-_ij, 1)
      P_ij = W+_ij / g_j
      N_ij = W-_ij / g_j

    Then:
      y = (P (g ⊙ x)) - (N (g ⊙ x))

    where P and N are physically passive.
    """
    W_pos = np.maximum(W, 0.0)
    W_neg = np.maximum(-W, 0.0)

    pos_colsum = W_pos.sum(axis=0)
    neg_colsum = W_neg.sum(axis=0)
    gains = np.maximum.reduce([pos_colsum, neg_colsum, np.ones_like(pos_colsum)])

    P = W_pos / gains[None, :]
    N = W_neg / gains[None, :]

    # Sanity: passive constraints
    assert np.all(P >= -1e-8)
    assert np.all(N >= -1e-8)
    assert np.all(P.sum(axis=0) <= 1.000001)
    assert np.all(N.sum(axis=0) <= 1.000001)

    return {
        "P": P.astype(np.float32),
        "N": N.astype(np.float32),
        "gains": gains.astype(np.float32),
        "W": W.astype(np.float32),
        "max_gain": float(gains.max()),
    }


def run_compiled_layer(compiled, x):
    """
    Execute one compiled signed layer on nonnegative input x.
    """
    x_scaled = x * compiled["gains"]
    y_pos = compiled["P"] @ x_scaled
    y_neg = compiled["N"] @ x_scaled
    return y_pos - y_neg


def verify_layer_exactness(W, compiled, trials=128, seed=0):
    rng = np.random.RandomState(seed)
    max_abs = 0.0
    rel_errs = []
    for _ in range(trials):
        x = rng.rand(W.shape[1]).astype(np.float32)  # nonnegative inputs
        y_ref = W @ x
        y_cmp = run_compiled_layer(compiled, x)
        max_abs = max(max_abs, float(np.max(np.abs(y_ref - y_cmp))))
        rel = np.linalg.norm(y_ref - y_cmp) / (np.linalg.norm(y_ref) + 1e-10)
        rel_errs.append(rel)
    return max_abs, float(np.mean(rel_errs))


class CompiledCrystalMLP:
    def __init__(self, model: TinyMLP):
        W1 = model.fc1.weight.detach().numpy()
        W2 = model.fc2.weight.detach().numpy()
        self.l1 = compile_signed_matrix(W1)
        self.l2 = compile_signed_matrix(W2)

    def predict_logits(self, x_batch):
        # x_batch: (B, 16), nonnegative
        x_scaled = x_batch * self.l1["gains"][None, :]
        h = x_scaled @ self.l1["P"].T - x_scaled @ self.l1["N"].T
        h = np.maximum(h, 0.0)

        h_scaled = h * self.l2["gains"][None, :]
        y = h_scaled @ self.l2["P"].T - h_scaled @ self.l2["N"].T
        return y


def evaluate_compiled(model, compiled, test_ds):
    loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)
    model_dev = model.to(device)
    pt_correct = comp_correct = agree = total = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels_np = labels.numpy()
            x = imgs.view(-1, N_PIXELS).cpu().numpy()

            pt_pred = model_dev(imgs).argmax(1).cpu().numpy()
            comp_pred = compiled.predict_logits(x).argmax(axis=1)

            pt_correct += int((pt_pred == labels_np).sum())
            comp_correct += int((comp_pred == labels_np).sum())
            agree += int((pt_pred == comp_pred).sum())
            total += len(labels_np)

    return {
        "pt_acc": 100 * pt_correct / total,
        "compiled_acc": 100 * comp_correct / total,
        "agreement": 100 * agree / total,
    }


def crystal_size_from_compiled(compiled):
    """
    Very rough geometry estimate for one signed layer.

    We need:
      - one positive crystal
      - one negative crystal
      - same number of inputs, same outputs

    Width ~ max(in, out) * pitch
    Two rails roughly double routing area.
    """
    W = compiled["W"]
    n_out, n_in = W.shape
    width_um = max(n_in, n_out) * 8.0
    depth_um = 40.0 + max(n_in, n_out) * 2.0
    rails = 2
    return {
        "width_um": width_um,
        "depth_um": depth_um,
        "effective_area_um2": width_um * depth_um * rails,
        "max_gain": compiled["max_gain"],
    }


def main():
    model, test_ds, baseline = train_baseline()
    compiled = CompiledCrystalMLP(model)

    print("\nVerifying exact arithmetic compile...")
    W1 = model.fc1.weight.detach().numpy()
    W2 = model.fc2.weight.detach().numpy()
    l1_max_abs, l1_rel = verify_layer_exactness(W1, compiled.l1)
    l2_max_abs, l2_rel = verify_layer_exactness(W2, compiled.l2)
    print(f"  Layer1 exactness: max_abs={l1_max_abs:.6e}, mean_rel={l1_rel:.6e}")
    print(f"  Layer2 exactness: max_abs={l2_max_abs:.6e}, mean_rel={l2_rel:.6e}")

    print("\nEvaluating full compiled crystal arithmetic...")
    res = evaluate_compiled(model, compiled, test_ds)
    print(f"  PyTorch accuracy:  {res['pt_acc']:.2f}%")
    print(f"  Compiled accuracy: {res['compiled_acc']:.2f}%")
    print(f"  Agreement:         {res['agreement']:.2f}%")
    print(f"  Accuracy gap:      {res['pt_acc'] - res['compiled_acc']:.4f}%")

    g1 = crystal_size_from_compiled(compiled.l1)
    g2 = crystal_size_from_compiled(compiled.l2)

    print("\nCompiled crystal layer geometry (rough):")
    print(
        f"  Layer1 (16->8, signed dual-rail): width={g1['width_um']:.0f} μm, depth={g1['depth_um']:.0f} μm, max_gain={g1['max_gain']:.2f}"
    )
    print(
        f"  Layer2 (8->4, signed dual-rail):  width={g2['width_um']:.0f} μm, depth={g2['depth_um']:.0f} μm, max_gain={g2['max_gain']:.2f}"
    )

    export = {
        "layer1": {
            "P": compiled.l1["P"].tolist(),
            "N": compiled.l1["N"].tolist(),
            "gains": compiled.l1["gains"].tolist(),
            "geometry": g1,
        },
        "layer2": {
            "P": compiled.l2["P"].tolist(),
            "N": compiled.l2["N"].tolist(),
            "gains": compiled.l2["gains"].tolist(),
            "geometry": g2,
        },
    }
    with open("compiled_signed_crystal.json", "w") as f:
        json.dump(export, f, indent=2)
    print("\nSaved: compiled_signed_crystal.json")

    fig, axs = plt.subplots(2, 2, figsize=(12, 10), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    axs[0, 0].bar(
        ["PyTorch", "Compiled"],
        [res["pt_acc"], res["compiled_acc"]],
        color=["#ff6b35", "#00d4ff"],
        alpha=0.8,
    )
    axs[0, 0].set_ylim(0, 100)
    axs[0, 0].set_title("Accuracy", color="#e0e0e0")

    axs[0, 1].bar(["Agreement"], [res["agreement"]], color="#22c55e", alpha=0.8)
    axs[0, 1].set_ylim(0, 100)
    axs[0, 1].set_title("Prediction agreement", color="#e0e0e0")

    axs[1, 0].bar(
        ["L1", "L2"],
        [compiled.l1["max_gain"], compiled.l2["max_gain"]],
        color=["#a855f7", "#22c55e"],
        alpha=0.8,
    )
    axs[1, 0].set_title("Max per-input gain", color="#e0e0e0")

    axs[1, 1].axis("off")
    summary = (
        f"Signed crystal compiler\n"
        f"{'=' * 28}\n\n"
        f"Handles:\n"
        f"  • negative weights via dual-rail\n"
        f"  • column/energy overflow via gains\n\n"
        f"Layer1 exact mean rel err: {l1_rel:.2e}\n"
        f"Layer2 exact mean rel err: {l2_rel:.2e}\n\n"
        f"PyTorch acc:  {res['pt_acc']:.2f}%\n"
        f"Compiled acc: {res['compiled_acc']:.2f}%\n"
        f"Agreement:    {res['agreement']:.2f}%\n\n"
        f"This shows the arithmetic compile can match exactly.\n"
        f"It does not yet prove the two positive rails are physically\n"
        f"realizable with low divergence in wave optics."
    )
    axs[1, 1].text(
        0.05,
        0.95,
        summary,
        transform=axs[1, 1].transAxes,
        va="top",
        color="#e0e0e0",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", fc="#111", ec="#333"),
    )

    plt.tight_layout()
    plt.savefig(
        "signed_crystal_compile.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("Saved: signed_crystal_compile.png")


if __name__ == "__main__":
    main()
