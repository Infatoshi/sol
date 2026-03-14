"""
Inverse Design: Find the Δn profile that implements a target matrix
===================================================================
Uses JAX + Ceviche-style FDFD to optimize a refractive index profile
so that light propagating through it performs y = Wx.

This is the real deal: instead of guessing waveguide positions,
we let gradient descent find the exact Δn(x,z) pattern that
produces the target transfer matrix.

Run on Theodolos (GPU):
  cd ~/sol && source .venv/bin/activate
  python inverse_design.py
"""

import jax
import jax.numpy as jnp
from jax import jit, value_and_grad
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import os

os.environ.setdefault("MPLBACKEND", "TkAgg")

print(f"JAX devices: {jax.devices()}")

WAVELENGTH = 1.55  # μm
N_SILICA = 1.444
DN_MAX = 0.008
PITCH = 8.0
WG_WIDTH = 2.0

N_IN = 2
N_OUT = 3

W_TARGET = np.array(
    [
        [0.7, 0.3],
        [0.4, 0.6],
        [0.1, 0.9],
    ]
)

LX = max(N_IN, N_OUT) * PITCH + 16
LZ = 60.0
NX = 200
NZ = 300

dx = LX / NX
dz = LZ / NZ
k0 = 2 * jnp.pi / WAVELENGTH

x = jnp.linspace(-LX / 2, LX / 2, NX)

in_pos = jnp.array([-(N_IN - 1) / 2 * PITCH + i * PITCH for i in range(N_IN)])
out_pos = jnp.array([-(N_OUT - 1) / 2 * PITCH + i * PITCH for i in range(N_OUT)])

print(f"Grid: {NX}×{NZ}, dx={dx:.3f} μm, dz={dz:.3f} μm")
print(f"Design region: {LX:.0f}×{LZ:.0f} μm")


def gaussian(x, x0, sigma, amp=1.0):
    return amp * jnp.exp(-((x - x0) ** 2) / (2 * sigma**2))


def make_input_beam(amplitudes):
    """Create input field from amplitude vector."""
    E = jnp.zeros(NX)
    for i, (xc, amp) in enumerate(zip(in_pos, amplitudes)):
        E = E + gaussian(x, xc, WG_WIDTH / 2, amp)
    return E


def make_base_profile():
    """Fixed waveguide structure (input/output guides). Not optimized."""
    n_base = jnp.ones((NZ, NX)) * N_SILICA

    for iz in range(NZ):
        zval = iz * dz
        if zval < 8.0:
            for xc in in_pos:
                mask = jnp.exp(-((x - xc) ** 2) / (2 * (WG_WIDTH / 2) ** 2))
                n_base = n_base.at[iz].add(DN_MAX * mask)
        elif zval > LZ - 8.0:
            for xc in out_pos:
                mask = jnp.exp(-((x - xc) ** 2) / (2 * (WG_WIDTH / 2) ** 2))
                n_base = n_base.at[iz].add(DN_MAX * mask)
    return n_base


DESIGN_Z_START = int(8.0 / dz)
DESIGN_Z_END = int((LZ - 8.0) / dz)
DESIGN_NZ = DESIGN_Z_END - DESIGN_Z_START

print(f"Design region: z=[{8.0:.0f}, {LZ - 8.0:.0f}] μm, {DESIGN_NZ} z-slices")
print(f"Optimizable parameters: {DESIGN_NZ * NX:,}")


@jit
def bpm_forward(n_field, E_init):
    """BPM forward pass, fully differentiable via JAX."""
    kx = 2 * jnp.pi * jnp.fft.fftfreq(NX, dx)
    diff_half = jnp.exp(-1j * kx**2 * dz / (4 * k0 * N_SILICA))

    absorb = jnp.ones(NX)
    for edge in [x[0], x[-1]]:
        dist = jnp.abs(x - edge)
        absorb = absorb * (1 - jnp.exp(-((dist / 4.0) ** 6)))

    E = E_init.astype(jnp.complex64)

    def step(E, iz):
        E = jnp.fft.ifft(jnp.fft.fft(E) * diff_half)
        dn = n_field[iz] - N_SILICA
        E = E * jnp.exp(1j * k0 * dn * dz)
        E = jnp.fft.ifft(jnp.fft.fft(E) * diff_half)
        E = E * absorb
        return E, E

    E, field_history = jax.lax.scan(step, E, jnp.arange(NZ))
    return field_history


@jit
def measure_outputs(field):
    """Measure power at each output waveguide."""
    E_out = field[-1]
    I_out = jnp.abs(E_out) ** 2

    powers = []
    for xc in out_pos:
        window = jnp.exp(-((x - xc) ** 2) / (2 * (PITCH / 3) ** 2))
        power = jnp.trapezoid(I_out * window, x)
        powers.append(power)
    return jnp.array(powers)


def build_n_field(design_params, n_base):
    """Combine base profile with optimizable design region."""
    design_dn = jnp.tanh(design_params) * DN_MAX
    n_field = n_base.at[DESIGN_Z_START:DESIGN_Z_END].add(design_dn)
    return n_field


def loss_fn(design_params, n_base, x_input, y_target):
    """Loss: MSE between normalized crystal output and target ratios."""
    n_field = build_n_field(design_params, n_base)
    E_init = make_input_beam(x_input)
    field = bpm_forward(n_field, E_init)
    powers = measure_outputs(field)

    crystal_ratios = powers / (powers.sum() + 1e-10)
    target_ratios = jnp.array(y_target) / (jnp.array(y_target).sum() + 1e-10)

    mse = jnp.mean((crystal_ratios - target_ratios) ** 2)
    smoothness = jnp.mean(jnp.diff(design_params, axis=1) ** 2) * 0.1
    return mse + smoothness


print("\nInitializing...")
n_base = make_base_profile()
design_params = jnp.zeros((DESIGN_NZ, NX)) * 0.01

y_target = W_TARGET @ np.array([1.0, 0.5])

loss_and_grad = jit(value_and_grad(loss_fn))

print("Compiling (first run)...")
t0 = time.time()
loss, grads = loss_and_grad(design_params, n_base, jnp.array([1.0, 0.5]), y_target)
print(f"Compiled in {time.time() - t0:.1f}s, initial loss: {loss:.6f}")

lr = 0.01
n_steps = 3000

m = jnp.zeros_like(design_params)
v = jnp.zeros_like(design_params)
beta1, beta2, eps = 0.9, 0.999, 1e-8

print(f"\nOptimizing Δn profile ({n_steps} steps, Adam lr={lr})...")
losses = []
t0 = time.time()

for step in range(n_steps):
    loss, grads = loss_and_grad(design_params, n_base, jnp.array([1.0, 0.5]), y_target)
    m = beta1 * m + (1 - beta1) * grads
    v = beta2 * v + (1 - beta2) * grads**2
    m_hat = m / (1 - beta1 ** (step + 1))
    v_hat = v / (1 - beta2 ** (step + 1))
    design_params = design_params - lr * m_hat / (jnp.sqrt(v_hat) + eps)
    losses.append(float(loss))

    if step % 200 == 0 or step == n_steps - 1:
        n_field = build_n_field(design_params, n_base)
        E_init = make_input_beam(jnp.array([1.0, 0.5]))
        field = bpm_forward(n_field, E_init)
        powers = measure_outputs(field)
        ratios = np.array(powers / (powers.sum() + 1e-10))
        target_ratios = y_target / y_target.sum()
        cos = np.dot(ratios, target_ratios) / (
            np.linalg.norm(ratios) * np.linalg.norm(target_ratios) + 1e-10
        )
        elapsed = time.time() - t0
        print(
            f"  step {step:>4d} | loss={loss:.6f} | cos_sim={cos:.4f} | {elapsed:.1f}s"
        )

total_time = time.time() - t0
print(f"\nOptimization complete in {total_time:.1f}s")

# Final evaluation
n_final = np.array(build_n_field(design_params, n_base))
E_init = make_input_beam(jnp.array([1.0, 0.5]))
field = np.array(bpm_forward(jnp.array(n_final), E_init))
powers = np.array(measure_outputs(jnp.array(field)))
intensity = np.abs(field) ** 2

y_crystal = powers / powers.sum() * y_target.sum()
cos_sim = np.dot(y_crystal, y_target) / (
    np.linalg.norm(y_crystal) * np.linalg.norm(y_target) + 1e-10
)

print("\nFINAL RESULTS:")
print(f"  Target y:    {np.round(y_target, 4)}")
print(f"  Crystal y:   {np.round(y_crystal, 4)}")
print(f"  Cos sim:     {cos_sim:.6f}")

# ═══════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(20, 12), facecolor="#0a0a1a")
gs = GridSpec(2, 4, hspace=0.35, wspace=0.3)

x_np = np.array(x)
extent = [-LX / 2, LX / 2, LZ, 0]

# (a) Optimized Δn profile
ax = fig.add_subplot(gs[0, 0])
ax.set_facecolor("#0e0e1e")
ax.imshow(
    (n_final - N_SILICA).T,
    aspect="auto",
    cmap="RdBu_r",
    extent=extent,
    origin="upper",
    vmin=-DN_MAX,
    vmax=DN_MAX,
)
ax.set_title(
    "Optimized Δn(x,z)\n(inverse-designed)", color="#e0e0e0", fontweight="bold"
)
ax.set_xlabel("x (μm)", color="#ccc")
ax.set_ylabel("z (μm)", color="#ccc")
ax.tick_params(colors="#999")

# (b) Wave propagation
ax = fig.add_subplot(gs[0, 1])
ax.set_facecolor("#0e0e1e")
vmax = np.percentile(intensity, 99.5)
ax.imshow(
    intensity.T,
    aspect="auto",
    cmap="inferno",
    extent=extent,
    origin="upper",
    vmin=0,
    vmax=vmax,
)
ax.set_title(
    "Light propagation |E|²\nthrough optimized crystal",
    color="#e0e0e0",
    fontweight="bold",
)
ax.set_xlabel("x (μm)", color="#ccc")
ax.set_ylabel("z (μm)", color="#ccc")
ax.tick_params(colors="#999")

for i, xc in enumerate(np.array(in_pos)):
    ax.annotate(
        f"in[{i}]",
        xy=(xc, 2),
        color="#ff6b35",
        fontsize=9,
        ha="center",
        fontweight="bold",
    )
for j, xc in enumerate(np.array(out_pos)):
    ax.annotate(
        f"out[{j}]",
        xy=(xc, LZ - 2),
        color="#00d4ff",
        fontsize=9,
        ha="center",
        fontweight="bold",
    )

# (c) Output comparison
ax = fig.add_subplot(gs[0, 2])
ax.set_facecolor("#0e0e1e")
x_bar = np.arange(N_OUT)
w = 0.35
ax.bar(x_bar - w / 2, y_target, w, color="#ff6b35", alpha=0.8, label="Target (Wx)")
ax.bar(x_bar + w / 2, y_crystal, w, color="#00d4ff", alpha=0.8, label="Crystal")
ax.set_title(
    f"Target vs Crystal\ncos_sim = {cos_sim:.4f}", color="#e0e0e0", fontweight="bold"
)
ax.set_xticks(x_bar)
ax.set_xticklabels([f"y[{j}]" for j in range(N_OUT)])
ax.legend(fontsize=9, facecolor="#151525", edgecolor="#333")
ax.tick_params(colors="#999")
ax.set_xlabel("output channel", color="#ccc")

# (d) Loss curve
ax = fig.add_subplot(gs[0, 3])
ax.set_facecolor("#0e0e1e")
ax.semilogy(losses, color="#a855f7", lw=1.5)
ax.set_title("Optimization loss", color="#e0e0e0")
ax.set_xlabel("step", color="#ccc")
ax.set_ylabel("loss (log)", color="#ccc")
ax.tick_params(colors="#999")
ax.grid(True, alpha=0.1)

# (e) Weight matrix
ax = fig.add_subplot(gs[1, 0])
ax.set_facecolor("#0e0e1e")
im = ax.imshow(W_TARGET, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
ax.set_title("Target W (3×2)", color="#e0e0e0")
ax.set_xlabel("input", color="#ccc")
ax.set_ylabel("output", color="#ccc")
ax.set_xticks(range(N_IN))
ax.set_yticks(range(N_OUT))
ax.tick_params(colors="#999")
for j in range(N_OUT):
    for i in range(N_IN):
        ax.text(
            i,
            j,
            f"{W_TARGET[j, i]:.1f}",
            ha="center",
            va="center",
            color="white",
            fontsize=14,
            fontweight="bold",
        )

# (f) Output intensity cross-section
ax = fig.add_subplot(gs[1, 1])
ax.set_facecolor("#0e0e1e")
I_out = np.abs(field[-1]) ** 2
ax.plot(x_np, I_out, color="#00d4ff", lw=1.5)
ax.fill_between(x_np, 0, I_out, color="#00d4ff", alpha=0.3)
for j, xc in enumerate(np.array(out_pos)):
    ax.axvline(xc, color="#444", ls=":", lw=0.5)
    ax.text(
        xc, I_out.max() * 1.08, f"out[{j}]", color="#00d4ff", fontsize=9, ha="center"
    )
ax.set_title("Output intensity profile", color="#e0e0e0")
ax.set_xlabel("x (μm)", color="#ccc")
ax.tick_params(colors="#999")
ax.set_xlim(-LX / 2, LX / 2)

# (g) Design region Δn heatmap (zoomed)
ax = fig.add_subplot(gs[1, 2])
ax.set_facecolor("#0e0e1e")
design_dn = np.array(jnp.tanh(design_params) * DN_MAX)
ax.imshow(
    design_dn.T,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-DN_MAX,
    vmax=DN_MAX,
    extent=[-LX / 2, LX / 2, LZ - 8, 8],
    origin="upper",
)
ax.set_title(
    "Design region Δn\n(what the laser writes)", color="#e0e0e0", fontweight="bold"
)
ax.set_xlabel("x (μm)", color="#ccc")
ax.set_ylabel("z (μm)", color="#ccc")
ax.tick_params(colors="#999")

# (h) Summary
ax = fig.add_subplot(gs[1, 3])
ax.set_facecolor("#0a0a1a")
ax.axis("off")
summary = (
    f"INVERSE DESIGN RESULT\n"
    f"{'=' * 28}\n\n"
    f"Matrix: {N_OUT}×{N_IN}\n"
    f"Target: {np.round(y_target, 3)}\n"
    f"Crystal: {np.round(y_crystal, 3)}\n\n"
    f"Cosine sim: {cos_sim:.4f}\n"
    f"Final loss: {losses[-1]:.6f}\n\n"
    f"Steps: {n_steps}\n"
    f"Time:  {total_time:.1f}s\n"
    f"Device: {jax.devices()[0]}\n\n"
    f"Params: {DESIGN_NZ * NX:,}\n"
    f"Grid: {NX}×{NZ}\n"
    f"Crystal: {LX:.0f}×{LZ:.0f} μm"
)
ax.text(
    0.1,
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
    "Inverse-Designed Crystal: Gradient Descent Finds the Δn Profile\n"
    "that makes light perform y = Wx through glass",
    fontsize=14,
    fontweight="bold",
    color="white",
    y=0.98,
)

plt.savefig(
    "inverse_design_result.png",
    dpi=150,
    bbox_inches="tight",
    facecolor=fig.get_facecolor(),
)
print("\nSaved: inverse_design_result.png")

plt.show()
print("Done.")
