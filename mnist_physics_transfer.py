"""
MNIST Physics Transfer Evaluation
=================================
Fast physically grounded evaluation:
  1. Train a non-negative 8x8 MNIST MLP in PyTorch
  2. Inverse-design crystal sections against basis probes (mini-batched)
  3. Extract full physical transfer matrices from BPM
  4. Evaluate MNIST with pure matrix multiplies using those physics-derived matrices

Run on Theodolos:
  cd ~/sol && source .venv/bin/activate
  python mnist_physics_transfer.py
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
from matplotlib.gridspec import GridSpec


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"PyTorch device: {device}")
print(f"JAX devices: {jax.devices()}")

IMG_SIZE = 8
N_PIXELS = IMG_SIZE * IMG_SIZE
N_HIDDEN = 32
N_CLASSES = 10

WAVELENGTH = 1.55
N_SILICA = 1.444
DN_MAX = 0.008
PITCH = 8.0
WG_WIDTH = 2.0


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


class NonNegativeLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)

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


def evaluate_pytorch(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total


def train_model(epochs=10):
    print("\n" + "=" * 70)
    print("STEP 1: Train non-negative 8x8 MNIST MLP")
    print("=" * 70)
    train_data, test_data = get_mnist()
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=256, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=1000)

    model = NonNegativeMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate_pytorch(model, test_loader)
        print(f"  Epoch {epoch + 1:>2d}/{epochs}: accuracy = {acc:.2f}%")

    model = model.cpu().eval()
    final_acc = evaluate_pytorch(model.to(device), test_loader)
    model = model.cpu().eval()
    W1 = model.fc1.weight.detach().numpy().astype(np.float32)
    W2 = model.fc2.weight.detach().numpy().astype(np.float32)
    print(f"  Final baseline accuracy: {final_acc:.2f}%")
    print(f"  W1 shape: {W1.shape}, W2 shape: {W2.shape}")
    return model, W1, W2, test_data, final_acc


def gaussian(x, x0, sigma, amp=1.0):
    return amp * jnp.exp(-((x - x0) ** 2) / (2 * sigma**2))


def inverse_design_layer(W_target, label, max_steps=300, batch_size=8):
    """
    Inverse-design a crystal for a non-negative matrix using basis probe batches.
    W_target shape: (n_out, n_in)
    """
    n_out, n_in = W_target.shape
    n_ch = max(n_in, n_out)

    # Global layer gain restored electronically after photodetection.
    gain = max(1.0, float(W_target.sum(axis=0).max()))
    W_scaled = W_target / gain

    px_per_um = 3 if n_ch <= 32 else 2
    LX = n_ch * PITCH + 16
    LZ = 40.0 + n_ch * 0.5
    NX = max(80, int(LX * px_per_um))
    NZ = max(80, int(LZ * px_per_um))
    dx = LX / NX
    dz = LZ / NZ
    k0 = 2 * jnp.pi / WAVELENGTH
    x = jnp.linspace(-LX / 2, LX / 2, NX)

    in_pos = jnp.array([-(n_in - 1) / 2 * PITCH + i * PITCH for i in range(n_in)])
    out_pos = jnp.array([-(n_out - 1) / 2 * PITCH + i * PITCH for i in range(n_out)])

    z_in_end = int(5.0 / dz)
    z_out_start = int((LZ - 5.0) / dz)
    design_nz = z_out_start - z_in_end

    print(f"\nDesigning {label}: {n_out}x{n_in}")
    print(
        f"  Grid {NX}x{NZ}, design params {design_nz * NX:,}, gain restore {gain:.3f}"
    )

    n_base = jnp.ones((NZ, NX)) * N_SILICA
    for iz in range(z_in_end):
        for xc in in_pos:
            n_base = n_base.at[iz].add(DN_MAX * gaussian(x, xc, WG_WIDTH / 2))
    for iz in range(z_out_start, NZ):
        for xc in out_pos:
            n_base = n_base.at[iz].add(DN_MAX * gaussian(x, xc, WG_WIDTH / 2))

    kx = 2 * jnp.pi * jnp.fft.fftfreq(NX, dx)
    diff_half = jnp.exp(-1j * kx**2 * dz / (4 * k0 * N_SILICA))
    absorb = jnp.ones(NX)
    for edge in [x[0], x[-1]]:
        absorb = absorb * (1 - jnp.exp(-((jnp.abs(x - edge) / 4.0) ** 6)))

    def make_beam(idx):
        return gaussian(x, in_pos[idx], WG_WIDTH / 2, 1.0).astype(jnp.complex64)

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

    def measure(E_out_batch):
        def one(E_out):
            I = jnp.abs(E_out) ** 2
            powers = []
            for j in range(n_out):
                w = jnp.exp(-((x - out_pos[j]) ** 2) / (2 * (PITCH / 3) ** 2))
                powers.append(jnp.trapezoid(I * w, x))
            return jnp.array(powers)

        return vmap(one)(E_out_batch)

    basis_targets = jnp.array(W_scaled.T.astype(np.float32))  # (n_in, n_out)

    def loss_fn(design_params, batch_idx):
        design_dn = jnp.tanh(design_params) * DN_MAX
        n_field = n_base.at[z_in_end:z_out_start].add(design_dn)

        E_batch = jnp.stack([make_beam(i) for i in batch_idx], axis=0)
        E_out_batch = batched_forward(n_field, E_batch)
        powers = measure(E_out_batch)

        # Match absolute columns, not only ratios.
        target = jnp.take(basis_targets, batch_idx, axis=0)
        loss = jnp.mean((powers - target) ** 2)
        smooth = jnp.mean(jnp.diff(design_params, axis=1) ** 2) * 0.002
        return loss + smooth

    loss_and_grad = jit(value_and_grad(loss_fn))

    design_params = jnp.zeros((design_nz, NX))
    m = jnp.zeros_like(design_params)
    v = jnp.zeros_like(design_params)
    lr = 0.01
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    rng = np.random.RandomState(42)

    # Compile once.
    t0 = time.time()
    init_batch = np.arange(min(batch_size, n_in))
    init_loss, _ = loss_and_grad(design_params, init_batch)
    print(
        f"  Compile+warmup: {time.time() - t0:.1f}s, initial loss {float(init_loss):.6f}"
    )

    t0 = time.time()
    for step in range(max_steps):
        batch_idx = rng.choice(n_in, size=min(batch_size, n_in), replace=False)
        loss, grads = loss_and_grad(design_params, batch_idx)
        m = beta1 * m + (1 - beta1) * grads
        v = beta2 * v + (1 - beta2) * grads**2
        m_hat = m / (1 - beta1 ** (step + 1))
        v_hat = v / (1 - beta2 ** (step + 1))
        design_params = design_params - lr * m_hat / (jnp.sqrt(v_hat) + eps)

        if step % 100 == 0 or step == max_steps - 1:
            print(
                f"  step {step:>4d} | loss={float(loss):.6f} | {time.time() - t0:.1f}s"
            )

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # Extract full physical transfer matrix by probing all basis inputs once.
    design_dn = jnp.tanh(design_params) * DN_MAX
    n_field = n_base.at[z_in_end:z_out_start].add(design_dn)
    all_E = jnp.stack([make_beam(i) for i in range(n_in)], axis=0)
    all_out = batched_forward(n_field, all_E)
    T_phys = np.array(measure(all_out)).T  # (n_out, n_in)

    # Restore electronic gain.
    T_restored = T_phys * gain

    # Compare to PyTorch weight matrix.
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
    print(f"  Layer divergence: rel_Frob={fro_err:.6f}, cos={cos:.6f}")

    return {
        "T_phys": T_restored,
        "W_target": W_target,
        "fro_err": fro_err,
        "cos": cos,
        "grid": (NX, NZ),
        "elapsed_s": elapsed,
        "gain": gain,
    }


def evaluate_physics_pipeline(model, T1, T2, test_data):
    loader = torch.utils.data.DataLoader(test_data, batch_size=1000, shuffle=False)
    model_dev = model.to(device)

    correct_pt = 0
    correct_phys = 0
    agree = 0
    total = 0

    T1_t = torch.tensor(T1, dtype=torch.float32, device=device)
    T2_t = torch.tensor(T2, dtype=torch.float32, device=device)

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            x = imgs.view(-1, N_PIXELS)

            pt_logits = model_dev(imgs)
            pt_pred = pt_logits.argmax(1)

            # Physics-derived linear operators.
            h = x @ T1_t.T
            h = F.relu(h)
            phys_logits = h @ T2_t.T
            phys_pred = phys_logits.argmax(1)

            correct_pt += (pt_pred == labels).sum().item()
            correct_phys += (phys_pred == labels).sum().item()
            agree += (pt_pred == phys_pred).sum().item()
            total += labels.size(0)

    return {
        "pt_acc": 100 * correct_pt / total,
        "phys_acc": 100 * correct_phys / total,
        "agreement": 100 * agree / total,
        "n": total,
    }


def main():
    model, W1, W2, test_data, baseline_acc = train_model()

    print("\n" + "=" * 70)
    print("STEP 2: Inverse-design crystal sections with basis probes")
    print("=" * 70)
    layer1 = inverse_design_layer(W1, "W1", max_steps=300, batch_size=8)
    layer2 = inverse_design_layer(W2, "W2", max_steps=300, batch_size=8)

    print("\n" + "=" * 70)
    print("STEP 3: Evaluate full test set with physics-derived transfer matrices")
    print("=" * 70)
    results = evaluate_physics_pipeline(
        model, layer1["T_phys"], layer2["T_phys"], test_data
    )

    print(f"PyTorch accuracy:          {results['pt_acc']:.2f}%")
    print(f"Physics pipeline accuracy: {results['phys_acc']:.2f}%")
    print(f"Agreement:                 {results['agreement']:.2f}%")
    print(f"Accuracy gap:              {results['pt_acc'] - results['phys_acc']:.2f}%")
    print(
        f"Layer 1 divergence:        rel_Frob={layer1['fro_err']:.6f}, cos={layer1['cos']:.6f}"
    )
    print(
        f"Layer 2 divergence:        rel_Frob={layer2['fro_err']:.6f}, cos={layer2['cos']:.6f}"
    )

    fig = plt.figure(figsize=(16, 10), facecolor="#0a0a1a")
    gs = GridSpec(2, 3, hspace=0.35, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#0e0e1e")
    ax.bar(
        ["PyTorch", "Physics"],
        [results["pt_acc"], results["phys_acc"]],
        color=["#ff6b35", "#00d4ff"],
        alpha=0.8,
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)", color="#ccc")
    ax.set_title("MNIST accuracy", color="#e0e0e0", fontweight="bold")
    ax.tick_params(colors="#999")

    ax = fig.add_subplot(gs[0, 1])
    ax.set_facecolor("#0e0e1e")
    ax.bar(
        ["Layer1", "Layer2"],
        [layer1["fro_err"], layer2["fro_err"]],
        color=["#a855f7", "#22c55e"],
        alpha=0.8,
    )
    ax.set_ylabel("Relative Frobenius error", color="#ccc")
    ax.set_title("Layer divergence", color="#e0e0e0", fontweight="bold")
    ax.tick_params(colors="#999")

    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor("#0e0e1e")
    ax.bar(
        ["Layer1", "Layer2"],
        [layer1["cos"], layer2["cos"]],
        color=["#a855f7", "#22c55e"],
        alpha=0.8,
    )
    ax.set_ylim(0, 1.01)
    ax.set_ylabel("Cosine similarity", color="#ccc")
    ax.set_title("Weight vs physics transfer", color="#e0e0e0", fontweight="bold")
    ax.tick_params(colors="#999")

    ax = fig.add_subplot(gs[1, :])
    ax.set_facecolor("#0a0a1a")
    ax.axis("off")
    summary = (
        f"PHYSICS-DERIVED MNIST PIPELINE\n"
        f"{'=' * 45}\n\n"
        f"Architecture: {N_PIXELS}->{N_HIDDEN}->{N_CLASSES} non-negative MLP\n"
        f"Input encoding: incoherent pixel intensities\n"
        f"Nonlinearity: electronic ReLU at O-E-O boundary\n"
        f"Layer 1 crystal: basis-probe inverse design, minibatch=8\n"
        f"Layer 2 crystal: basis-probe inverse design, minibatch=8\n\n"
        f"PyTorch baseline accuracy:  {results['pt_acc']:.2f}%\n"
        f"Physics pipeline accuracy:  {results['phys_acc']:.2f}%\n"
        f"Agreement with PyTorch:     {results['agreement']:.2f}%\n"
        f"Accuracy gap:               {results['pt_acc'] - results['phys_acc']:.2f}%\n\n"
        f"Layer 1 divergence: rel_Frob={layer1['fro_err']:.4f}, cos={layer1['cos']:.6f}, grid={layer1['grid']}, time={layer1['elapsed_s']:.1f}s\n"
        f"Layer 2 divergence: rel_Frob={layer2['fro_err']:.4f}, cos={layer2['cos']:.6f}, grid={layer2['grid']}, time={layer2['elapsed_s']:.1f}s\n\n"
        f"Interpretation:\n"
        f"- This is not a noise model. The layer operators come from actual BPM-based physics optimization.\n"
        f"- We extract the full transfer matrix once, then evaluate the full test set cheaply.\n"
        f"- This is the right fast path for verifying dataset-level divergence."
    )
    ax.text(
        0.03,
        0.97,
        summary,
        transform=ax.transAxes,
        fontsize=10,
        color="#e0e0e0",
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", fc="#111", ec="#333"),
    )

    plt.suptitle(
        "MNIST Physics Transfer Evaluation\nPyTorch vs basis-probe inverse-designed crystal pipeline",
        fontsize=14,
        fontweight="bold",
        color="white",
        y=0.98,
    )
    plt.savefig(
        "mnist_physics_transfer.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    print("\nSaved: mnist_physics_transfer.png")


if __name__ == "__main__":
    main()
