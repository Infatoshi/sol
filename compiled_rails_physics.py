"""
Compiled Rails -> Physics -> Tiny Frozen Classifier
===================================================

Pipeline:
  1. Train a signed tiny classifier normally in PyTorch
  2. Compile each layer into dual rails + gains:
       W = P - N, with passive constraints on P and N
  3. Inverse-design each positive rail physically with BPM
  4. Extract the physics-derived transfer matrices
  5. Evaluate full classifier accuracy using the physically realized rails
  6. Export a lab-ready fabrication package
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import jax
import jax.numpy as jnp
from jax import jit, value_and_grad, vmap
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 4
N_PIXELS = IMG_SIZE * IMG_SIZE
N_HIDDEN = 8
CLASSES = [0, 1, 2, 3]
N_CLASSES = len(CLASSES)

WAVELENGTH = 1.55
N_SILICA = 1.444
DN_MAX = 0.008
PITCH = 8.0
WG_WIDTH = 2.0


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

    print("\nTraining signed tiny baseline...")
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


def compile_signed_matrix(W):
    W_pos = np.maximum(W, 0.0)
    W_neg = np.maximum(-W, 0.0)
    pos_colsum = W_pos.sum(axis=0)
    neg_colsum = W_neg.sum(axis=0)
    gains = np.maximum.reduce([pos_colsum, neg_colsum, np.ones_like(pos_colsum)])
    P = W_pos / gains[None, :]
    N = W_neg / gains[None, :]
    return {
        "P": P.astype(np.float32),
        "N": N.astype(np.float32),
        "gains": gains.astype(np.float32),
        "W": W.astype(np.float32),
    }


def gaussian(x, x0, sigma, amp=1.0):
    return amp * jnp.exp(-((x - x0) ** 2) / (2 * sigma**2))


def inverse_design_passive(W_target, label, max_steps=400, batch_size=4):
    """Inverse-design a passive nonnegative rail matrix."""
    n_out, n_in = W_target.shape
    n_ch = max(n_in, n_out)

    gain = max(1.0, float(W_target.sum(axis=0).max()))
    W_scaled = W_target / gain

    px_per_um = 6 if n_ch <= 8 else 5
    LX = n_ch * PITCH + 16
    LZ = 36.0 + n_ch * 0.7
    NX = max(96, int(LX * px_per_um))
    NZ = max(96, int(LZ * px_per_um))
    dx = LX / NX
    dz = LZ / NZ
    k0 = 2 * jnp.pi / WAVELENGTH
    x = jnp.linspace(-LX / 2, LX / 2, NX)

    in_pos = jnp.array([-(n_in - 1) / 2 * PITCH + i * PITCH for i in range(n_in)])
    out_pos = jnp.array([-(n_out - 1) / 2 * PITCH + i * PITCH for i in range(n_out)])

    z_in_end = int(4.0 / dz)
    z_out_start = int((LZ - 4.0) / dz)
    design_nz = z_out_start - z_in_end

    print(f"\nDesigning passive rail {label}: {n_out}x{n_in}")
    print(f"  grid {NX}x{NZ}, params {design_nz * NX:,}, gain {gain:.3f}")

    n_base = jnp.ones((NZ, NX)) * N_SILICA
    for iz in range(z_in_end):
        for xc in in_pos:
            n_base = n_base.at[iz].add(DN_MAX * gaussian(x, xc, WG_WIDTH / 2))
    for iz in range(z_out_start, NZ):
        for xc in out_pos:
            n_base = n_base.at[iz].add(DN_MAX * gaussian(x, xc, WG_WIDTH / 2))

    kx = jnp.fft.fftfreq(NX, dx) * 2 * jnp.pi
    diff_half = jnp.exp(-1j * kx**2 * dz / (4 * k0 * N_SILICA))
    absorb = jnp.ones(NX)
    for edge in [x[0], x[-1]]:
        absorb = absorb * (1 - jnp.exp(-((jnp.abs(x - edge) / 4.0) ** 6)))

    def make_beam(i):
        return gaussian(x, in_pos[i], WG_WIDTH / 2, 1.0).astype(jnp.complex64)

    @jit
    def bpm_forward(n_field, E_init):
        def step(E, iz):
            E = jnp.fft.ifft(jnp.fft.fft(E) * diff_half)
            E = E * jnp.exp(1j * k0 * (n_field[iz] - N_SILICA) * dz)
            E = jnp.fft.ifft(jnp.fft.fft(E) * diff_half)
            E = E * absorb
            return E, None

        E_out, _ = jax.lax.scan(step, E_init, jnp.arange(NZ))
        return E_out

    batched_forward = jit(vmap(bpm_forward, in_axes=(None, 0)))

    def measure(batch_E_out):
        def one(E_out):
            I = jnp.abs(E_out) ** 2
            powers = []
            for j in range(n_out):
                w = jnp.exp(-((x - out_pos[j]) ** 2) / (2 * (PITCH / 3) ** 2))
                powers.append(jnp.trapezoid(I * w, x))
            return jnp.array(powers)

        return vmap(one)(batch_E_out)

    basis_targets = jnp.array(W_scaled.T.astype(np.float32))

    def loss_fn(dp, batch_idx):
        design_dn = jnp.tanh(dp) * DN_MAX
        n_field = n_base.at[z_in_end:z_out_start].add(design_dn)
        E_batch = jnp.stack([make_beam(i) for i in batch_idx], axis=0)
        E_out_batch = batched_forward(n_field, E_batch)
        powers = measure(E_out_batch)
        target = jnp.take(basis_targets, batch_idx, axis=0)
        mse = jnp.mean((powers - target) ** 2)
        smooth = jnp.mean(jnp.diff(dp, axis=1) ** 2) * 0.001
        return mse + smooth

    lg = jit(value_and_grad(loss_fn))
    dp = jnp.zeros((design_nz, NX))
    m = jnp.zeros_like(dp)
    v = jnp.zeros_like(dp)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    lr = 0.01
    rng = np.random.RandomState(42)

    init_batch = np.arange(min(batch_size, n_in))
    t0 = time.time()
    init_loss, _ = lg(dp, init_batch)
    print(f"  compile {time.time() - t0:.1f}s, init loss {float(init_loss):.6f}")

    t0 = time.time()
    for step in range(max_steps):
        batch_idx = rng.choice(n_in, size=min(batch_size, n_in), replace=False)
        loss, grads = lg(dp, batch_idx)
        m = beta1 * m + (1 - beta1) * grads
        v = beta2 * v + (1 - beta2) * grads**2
        m_hat = m / (1 - beta1 ** (step + 1))
        v_hat = v / (1 - beta2 ** (step + 1))
        dp = dp - lr * m_hat / (jnp.sqrt(v_hat) + eps)
        if step % 100 == 0 or step == max_steps - 1:
            print(
                f"  step {step:>4d} | loss={float(loss):.6f} | {time.time() - t0:.1f}s"
            )

    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s")

    design_dn = jnp.tanh(dp) * DN_MAX
    n_field = n_base.at[z_in_end:z_out_start].add(design_dn)
    all_E = jnp.stack([make_beam(i) for i in range(n_in)], axis=0)
    all_out = batched_forward(n_field, all_E)
    T_phys = np.array(measure(all_out)).T
    T_restored = T_phys * gain

    fro_err = float(
        np.linalg.norm(T_restored - W_target) / (np.linalg.norm(W_target) + 1e-10)
    )
    cos = float(
        np.dot(T_restored.flatten(), W_target.flatten())
        / (
            np.linalg.norm(T_restored.flatten()) * np.linalg.norm(W_target.flatten())
            + 1e-10
        )
    )
    print(f"  rel_Frob={fro_err:.6f}, cos={cos:.6f}")
    return {
        "T": T_restored,
        "fro_err": fro_err,
        "cos": cos,
        "grid": (NX, NZ),
        "geometry": {
            "width_um": max(n_in, n_out) * PITCH,
            "depth_um": LZ,
            "pitch_um": PITCH,
            "waveguide_width_um": WG_WIDTH,
        },
    }


class PhysicalCompiledModel:
    def __init__(self, l1p, l1n, g1, l2p, l2n, g2):
        self.l1p = l1p
        self.l1n = l1n
        self.g1 = g1
        self.l2p = l2p
        self.l2n = l2n
        self.g2 = g2

    def predict_logits(self, x_batch):
        x_scaled = x_batch * self.g1[None, :]
        h = x_scaled @ self.l1p.T - x_scaled @ self.l1n.T
        h = np.maximum(h, 0.0)
        h_scaled = h * self.g2[None, :]
        y = h_scaled @ self.l2p.T - h_scaled @ self.l2n.T
        return y


def evaluate_compiled_physics(model, phys_model, test_ds):
    loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)
    model_dev = model.to(device)
    pt_correct = phys_correct = agree = total = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels_np = labels.numpy()
            x = imgs.view(-1, N_PIXELS).cpu().numpy()

            pt_pred = model_dev(imgs).argmax(1).cpu().numpy()
            phys_pred = phys_model.predict_logits(x).argmax(axis=1)

            pt_correct += int((pt_pred == labels_np).sum())
            phys_correct += int((phys_pred == labels_np).sum())
            agree += int((pt_pred == phys_pred).sum())
            total += len(labels_np)

    return {
        "pt_acc": 100 * pt_correct / total,
        "phys_acc": 100 * phys_correct / total,
        "agreement": 100 * agree / total,
    }


def main():
    model, test_ds, baseline = train_baseline()
    W1 = model.fc1.weight.detach().numpy().astype(np.float32)
    W2 = model.fc2.weight.detach().numpy().astype(np.float32)

    print("\nCompiling signed layers into dual rails + gains...")
    c1 = compile_signed_matrix(W1)
    c2 = compile_signed_matrix(W2)

    print("\nDesigning physical rails...")
    l1p = inverse_design_passive(c1["P"], "L1 positive")
    l1n = inverse_design_passive(c1["N"], "L1 negative")
    l2p = inverse_design_passive(c2["P"], "L2 positive")
    l2n = inverse_design_passive(c2["N"], "L2 negative")

    phys_model = PhysicalCompiledModel(
        l1p["T"],
        l1n["T"],
        c1["gains"],
        l2p["T"],
        l2n["T"],
        c2["gains"],
    )

    print("\nEvaluating full physically realized compiled model...")
    res = evaluate_compiled_physics(model, phys_model, test_ds)
    print(f"  PyTorch accuracy:          {res['pt_acc']:.2f}%")
    print(f"  Physics-compiled accuracy: {res['phys_acc']:.2f}%")
    print(f"  Agreement:                 {res['agreement']:.2f}%")
    print(f"  Accuracy gap:              {res['pt_acc'] - res['phys_acc']:.2f}%")

    export = {
        "compiler": {
            "layer1_gains": c1["gains"].tolist(),
            "layer2_gains": c2["gains"].tolist(),
        },
        "rails": {
            "layer1_positive": {**l1p["geometry"], "matrix": c1["P"].tolist()},
            "layer1_negative": {**l1n["geometry"], "matrix": c1["N"].tolist()},
            "layer2_positive": {**l2p["geometry"], "matrix": c2["P"].tolist()},
            "layer2_negative": {**l2n["geometry"], "matrix": c2["N"].tolist()},
        },
        "results": {
            "pytorch_accuracy": res["pt_acc"],
            "physics_accuracy": res["phys_acc"],
            "agreement": res["agreement"],
            "layer_cosines": {
                "l1_pos": l1p["cos"],
                "l1_neg": l1n["cos"],
                "l2_pos": l2p["cos"],
                "l2_neg": l2n["cos"],
            },
        },
    }
    with open("lab_package_signed_tiny_classifier.json", "w") as f:
        json.dump(export, f, indent=2)
    print("Saved: lab_package_signed_tiny_classifier.json")

    fig, axs = plt.subplots(2, 3, figsize=(15, 10), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    axs[0, 0].bar(
        ["PyTorch", "Phys+Compiled"],
        [res["pt_acc"], res["phys_acc"]],
        color=["#ff6b35", "#00d4ff"],
        alpha=0.8,
    )
    axs[0, 0].set_ylim(0, 100)
    axs[0, 0].set_title("Accuracy", color="#e0e0e0")

    rail_names = ["L1+", "L1-", "L2+", "L2-"]
    rail_cos = [l1p["cos"], l1n["cos"], l2p["cos"], l2n["cos"]]
    axs[0, 1].bar(
        rail_names,
        rail_cos,
        color=["#a855f7", "#a855f7", "#22c55e", "#22c55e"],
        alpha=0.8,
    )
    axs[0, 1].set_ylim(0, 1.01)
    axs[0, 1].set_title("Rail cosine similarity", color="#e0e0e0")

    rail_err = [l1p["fro_err"], l1n["fro_err"], l2p["fro_err"], l2n["fro_err"]]
    axs[0, 2].bar(
        rail_names,
        rail_err,
        color=["#a855f7", "#a855f7", "#22c55e", "#22c55e"],
        alpha=0.8,
    )
    axs[0, 2].set_title("Rail relative Frobenius error", color="#e0e0e0")

    axs[1, 0].bar(
        ["L1 gain", "L2 gain"],
        [float(c1["gains"].max()), float(c2["gains"].max())],
        color=["#facc15", "#f97316"],
        alpha=0.8,
    )
    axs[1, 0].set_title("Max per-input gain", color="#e0e0e0")

    axs[1, 1].bar(["Agreement"], [res["agreement"]], color="#22c55e", alpha=0.8)
    axs[1, 1].set_ylim(0, 100)
    axs[1, 1].set_title("Prediction agreement", color="#e0e0e0")

    axs[1, 2].axis("off")
    summary = (
        f"Signed dual-rail + passive compile\n"
        f"{'=' * 32}\n\n"
        f"Model: 16->8->4 frozen classifier\n"
        f"Digits: {CLASSES}\n\n"
        f"PyTorch:   {res['pt_acc']:.2f}%\n"
        f"Phys+Comp: {res['phys_acc']:.2f}%\n"
        f"Gap:       {res['pt_acc'] - res['phys_acc']:.2f}%\n"
        f"Agree:     {res['agreement']:.2f}%\n\n"
        f"Layer gains:\n"
        f"  L1 max {float(c1['gains'].max()):.2f}\n"
        f"  L2 max {float(c2['gains'].max()):.2f}\n\n"
        f"PoC package exported for lab handoff."
    )
    axs[1, 2].text(
        0.05,
        0.95,
        summary,
        transform=axs[1, 2].transAxes,
        va="top",
        color="#e0e0e0",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", fc="#111", ec="#333"),
    )

    plt.tight_layout()
    plt.savefig(
        "compiled_rails_physics.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("Saved: compiled_rails_physics.png")


if __name__ == "__main__":
    main()
