"""
Small Frozen Classifier -> Physics Realization
=============================================
Train a tiny classifier normally in PyTorch, freeze it, inverse-design the two
linear layers as optical transfer structures, extract the physical transfer
matrices once, and evaluate the frozen classifier accuracy under the physics-
derived operators.

This is the correct deployment question.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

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
N_PIXELS = IMG_SIZE * IMG_SIZE  # 16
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


class NonNegativeLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.05)

    @property
    def weight(self):
        return F.softplus(self.raw_weight)

    def forward(self, x):
        return F.linear(x, self.weight)


class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = NonNegativeLinear(N_PIXELS, N_HIDDEN)
        self.fc2 = NonNegativeLinear(N_HIDDEN, N_CLASSES)

    def forward(self, x):
        x = x.view(-1, N_PIXELS)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def evaluate(model, loader, dev=device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            preds = model(imgs).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total


def train_baseline():
    train_ds, test_ds = get_dataset()
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)

    model = SmallMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    print("\nTraining tiny frozen classifier...")
    for epoch in range(20):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            loss = F.cross_entropy(model(imgs), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 5 == 0 or epoch == 19:
            acc = evaluate(model, test_loader)
            print(f"  epoch {epoch + 1:>2d}/20 | acc={acc:.2f}%")

    final_acc = evaluate(model, test_loader)
    model = model.cpu().eval()
    W1 = model.fc1.weight.detach().numpy().astype(np.float32)
    W2 = model.fc2.weight.detach().numpy().astype(np.float32)
    print(f"  final baseline acc: {final_acc:.2f}%")
    return model, W1, W2, test_ds, final_acc


def gaussian(x, x0, sigma, amp=1.0):
    return amp * jnp.exp(-((x - x0) ** 2) / (2 * sigma**2))


def inverse_design_layer(W_target, label, max_steps=400, batch_size=4):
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

    print(f"\nDesigning {label}: {n_out}x{n_in}")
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
    return T_restored, fro_err, cos, elapsed


def evaluate_physics(model, T1, T2, test_ds):
    loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)
    model_dev = model.to(device)
    T1_t = torch.tensor(T1, dtype=torch.float32, device=device)
    T2_t = torch.tensor(T2, dtype=torch.float32, device=device)

    pt_correct = phys_correct = agree = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            x = imgs.view(-1, N_PIXELS)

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

    return {
        "pt_acc": 100 * pt_correct / total,
        "phys_acc": 100 * phys_correct / total,
        "agreement": 100 * agree / total,
    }


def main():
    model, W1, W2, test_ds, baseline_acc = train_baseline()

    print("\n" + "=" * 70)
    print("STEP 2: Inverse-design frozen layers")
    print("=" * 70)
    T1, e1, c1, t1 = inverse_design_layer(W1, "W1 16->8", max_steps=400, batch_size=4)
    T2, e2, c2, t2 = inverse_design_layer(W2, "W2 8->4", max_steps=400, batch_size=4)

    print("\n" + "=" * 70)
    print("STEP 3: Evaluate divergence to PyTorch")
    print("=" * 70)
    res = evaluate_physics(model, T1, T2, test_ds)

    print(f"PyTorch accuracy:          {res['pt_acc']:.2f}%")
    print(f"Physics pipeline accuracy: {res['phys_acc']:.2f}%")
    print(f"Agreement:                 {res['agreement']:.2f}%")
    print(f"Accuracy gap:              {res['pt_acc'] - res['phys_acc']:.2f}%")
    print(f"Layer1 rel_Frob/cos:       {e1:.4f} / {c1:.6f}")
    print(f"Layer2 rel_Frob/cos:       {e2:.4f} / {c2:.6f}")

    fig, axs = plt.subplots(2, 2, figsize=(12, 10), facecolor="#0a0a1a")
    for ax in axs.flat:
        ax.set_facecolor("#0e0e1e")
        ax.tick_params(colors="#999")

    axs[0, 0].bar(
        ["PyTorch", "Physics"],
        [res["pt_acc"], res["phys_acc"]],
        color=["#ff6b35", "#00d4ff"],
        alpha=0.8,
    )
    axs[0, 0].set_ylim(0, 100)
    axs[0, 0].set_title("Accuracy", color="#e0e0e0")

    axs[0, 1].bar(
        ["Layer1", "Layer2"], [c1, c2], color=["#a855f7", "#22c55e"], alpha=0.8
    )
    axs[0, 1].set_ylim(0, 1.01)
    axs[0, 1].set_title("Weight/physics cosine similarity", color="#e0e0e0")

    axs[1, 0].bar(
        ["Layer1", "Layer2"], [e1, e2], color=["#a855f7", "#22c55e"], alpha=0.8
    )
    axs[1, 0].set_title("Relative Frobenius error", color="#e0e0e0")

    axs[1, 1].axis("off")
    summary = (
        f"Frozen classifier: {N_PIXELS}->{N_HIDDEN}->{N_CLASSES}\n"
        f"Digits: {CLASSES}\n\n"
        f"Baseline: {res['pt_acc']:.2f}%\n"
        f"Physics:  {res['phys_acc']:.2f}%\n"
        f"Gap:      {res['pt_acc'] - res['phys_acc']:.2f}%\n"
        f"Agree:    {res['agreement']:.2f}%\n\n"
        f"W1 grid/time: {t1:.1f}s\n"
        f"W2 grid/time: {t2:.1f}s"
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
        "small_classifier_physics.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("\nSaved: small_classifier_physics.png")


if __name__ == "__main__":
    main()
