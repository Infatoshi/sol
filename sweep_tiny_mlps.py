"""
Sweep tiny frozen MLPs for crystal realizability.

For each config:
  1. Train a non-negative MLP in PyTorch
  2. Inverse-design both linear layers as crystal transfer structures
  3. Extract the physics-derived transfer matrices
  4. Evaluate full test-set divergence vs PyTorch

This answers: where does a tiny frozen classifier start to work in a crystal?
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import jax
import jax.numpy as jnp
from jax import jit, value_and_grad, vmap
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"

WAVELENGTH = 1.55
N_SILICA = 1.444
DN_MAX = 0.008
PITCH = 8.0
WG_WIDTH = 2.0


def get_dataset(img_size, classes):
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToTensor(),
        ]
    )
    train = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test = datasets.MNIST("./data", train=False, download=True, transform=transform)

    class_map = {c: i for i, c in enumerate(classes)}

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


class TinyMLP(nn.Module):
    def __init__(self, n_pixels, n_hidden, n_classes):
        super().__init__()
        self.n_pixels = n_pixels
        self.fc1 = NonNegativeLinear(n_pixels, n_hidden)
        self.fc2 = NonNegativeLinear(n_hidden, n_classes)

    def forward(self, x):
        x = x.view(-1, self.n_pixels)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def evaluate(model, loader, n_pixels):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total


def train_baseline(img_size, n_hidden, classes, epochs=12):
    n_pixels = img_size * img_size
    train_ds, test_ds = get_dataset(img_size, classes)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)

    model = TinyMLP(n_pixels, n_hidden, len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    for epoch in range(epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            loss = F.cross_entropy(model(imgs), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()

    acc = evaluate(model, test_loader, n_pixels)
    model = model.cpu().eval()
    W1 = model.fc1.weight.detach().numpy().astype(np.float32)
    W2 = model.fc2.weight.detach().numpy().astype(np.float32)
    return model, W1, W2, test_ds, acc


def gaussian(x, x0, sigma, amp=1.0):
    return amp * jnp.exp(-((x - x0) ** 2) / (2 * sigma**2))


def inverse_design_layer(W_target, max_steps=250, batch_size=4):
    n_out, n_in = W_target.shape
    n_ch = max(n_in, n_out)

    gain = max(1.0, float(W_target.sum(axis=0).max()))
    W_scaled = W_target / gain

    px_per_um = 6 if n_ch <= 8 else 5 if n_ch <= 16 else 4
    LX = n_ch * PITCH + 16
    LZ = 32.0 + n_ch * 0.7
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
    lg(dp, init_batch)  # compile

    for step in range(max_steps):
        batch_idx = rng.choice(n_in, size=min(batch_size, n_in), replace=False)
        loss, grads = lg(dp, batch_idx)
        m = beta1 * m + (1 - beta1) * grads
        v = beta2 * v + (1 - beta2) * grads**2
        m_hat = m / (1 - beta1 ** (step + 1))
        v_hat = v / (1 - beta2 ** (step + 1))
        dp = dp - lr * m_hat / (jnp.sqrt(v_hat) + eps)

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
    return T_restored, fro_err, cos


def evaluate_physics(model, T1, T2, test_ds, n_pixels):
    loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)
    model_dev = model.to(device)
    T1_t = torch.tensor(T1, dtype=torch.float32, device=device)
    T2_t = torch.tensor(T2, dtype=torch.float32, device=device)

    pt_correct = phys_correct = agree = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            x = imgs.view(-1, n_pixels)

            pt_logits = model_dev(imgs)
            pt_pred = pt_logits.argmax(1)

            h = x @ T1_t.T
            h = F.relu(h)
            phys_logits = h @ T2_t.T
            phys_pred = phys_logits.argmax(1)

            pt_correct += (pt_pred == labels).sum().item()
            phys_correct += (phys_pred == labels).sum().item()
            agree += (pt_pred == phys_pred).sum().item()
            total += labels.size(0)

    return 100 * pt_correct / total, 100 * phys_correct / total, 100 * agree / total


def main():
    sweep = [
        {"img": 2, "hidden": 4, "classes": [0, 1], "steps": 250},
        {"img": 2, "hidden": 4, "classes": [0, 1, 2, 3], "steps": 250},
        {"img": 4, "hidden": 4, "classes": [0, 1], "steps": 300},
        {"img": 4, "hidden": 8, "classes": [0, 1], "steps": 350},
        {"img": 4, "hidden": 8, "classes": [0, 1, 2, 3], "steps": 400},
        {"img": 4, "hidden": 16, "classes": [0, 1, 2, 3], "steps": 450},
    ]

    results = []
    print("\n" + "=" * 80)
    print("SWEEP: Tiny frozen MLPs in crystal")
    print("=" * 80)

    for cfg in sweep:
        img = cfg["img"]
        hidden = cfg["hidden"]
        classes = cfg["classes"]
        steps = cfg["steps"]
        n_pixels = img * img
        n_classes = len(classes)
        name = f"{img}x{img} -> {hidden} -> {n_classes} ({classes})"
        print(f"\n{name}")

        model, W1, W2, test_ds, pt_acc = train_baseline(img, hidden, classes, epochs=12)
        T1, e1, c1 = inverse_design_layer(W1, max_steps=steps, batch_size=4)
        T2, e2, c2 = inverse_design_layer(W2, max_steps=steps, batch_size=4)
        pt_eval, phys_acc, agree = evaluate_physics(model, T1, T2, test_ds, n_pixels)

        result = {
            "name": name,
            "img": img,
            "hidden": hidden,
            "n_classes": n_classes,
            "pt_acc": pt_eval,
            "phys_acc": phys_acc,
            "gap": pt_eval - phys_acc,
            "agree": agree,
            "layer1_cos": c1,
            "layer2_cos": c2,
            "layer1_err": e1,
            "layer2_err": e2,
        }
        results.append(result)
        print(
            f"  PyTorch: {pt_eval:.2f}% | Physics: {phys_acc:.2f}% | Gap: {pt_eval - phys_acc:.2f}% | Agree: {agree:.2f}%"
        )
        print(f"  Layer cos: {c1:.4f}, {c2:.4f}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(
        f"{'config':40s} | {'pt':>6s} | {'phys':>6s} | {'gap':>6s} | {'agree':>6s} | {'c1':>6s} | {'c2':>6s}"
    )
    print("-" * 90)
    for r in results:
        print(
            f"{r['name'][:40]:40s} | {r['pt_acc']:5.1f}% | {r['phys_acc']:5.1f}% | {r['gap']:5.1f}% | {r['agree']:5.1f}% | {r['layer1_cos']:.3f} | {r['layer2_cos']:.3f}"
        )

    fig, axs = plt.subplots(2, 2, figsize=(14, 10), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    labels = [
        f"{r['img']}x{r['img']}\n{r['hidden']}\n{r['n_classes']}" for r in results
    ]
    x = np.arange(len(results))

    axs[0, 0].bar(
        x - 0.2,
        [r["pt_acc"] for r in results],
        0.4,
        label="PyTorch",
        color="#ff6b35",
        alpha=0.8,
    )
    axs[0, 0].bar(
        x + 0.2,
        [r["phys_acc"] for r in results],
        0.4,
        label="Physics",
        color="#00d4ff",
        alpha=0.8,
    )
    axs[0, 0].set_xticks(x)
    axs[0, 0].set_xticklabels(labels, fontsize=8)
    axs[0, 0].set_title("Accuracy", color="#e0e0e0")
    axs[0, 0].legend(fontsize=8, facecolor="#151525", edgecolor="#333")

    axs[0, 1].bar(x, [r["gap"] for r in results], color="#ef4444", alpha=0.8)
    axs[0, 1].set_xticks(x)
    axs[0, 1].set_xticklabels(labels, fontsize=8)
    axs[0, 1].set_title("Accuracy gap (PyTorch - Physics)", color="#e0e0e0")

    axs[1, 0].bar(
        x - 0.2,
        [r["layer1_cos"] for r in results],
        0.4,
        label="Layer1",
        color="#a855f7",
        alpha=0.8,
    )
    axs[1, 0].bar(
        x + 0.2,
        [r["layer2_cos"] for r in results],
        0.4,
        label="Layer2",
        color="#22c55e",
        alpha=0.8,
    )
    axs[1, 0].set_xticks(x)
    axs[1, 0].set_xticklabels(labels, fontsize=8)
    axs[1, 0].set_ylim(0, 1.01)
    axs[1, 0].set_title("Layer cosine similarity", color="#e0e0e0")
    axs[1, 0].legend(fontsize=8, facecolor="#151525", edgecolor="#333")

    axs[1, 1].bar(x, [r["agree"] for r in results], color="#facc15", alpha=0.8)
    axs[1, 1].set_xticks(x)
    axs[1, 1].set_xticklabels(labels, fontsize=8)
    axs[1, 1].set_title("Agreement with PyTorch", color="#e0e0e0")

    plt.tight_layout()
    plt.savefig(
        "sweep_tiny_mlps.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("\nSaved: sweep_tiny_mlps.png")


if __name__ == "__main__":
    main()
