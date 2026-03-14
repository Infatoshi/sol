"""
Scaling Law: Inverse Design Compute vs Matrix Dimensions
=========================================================
Sweeps matrix sizes from 2×2 to 32×32 and measures:
  - Time to converge (steps to cos_sim > 0.999)
  - Wall clock time
  - Final accuracy
  - Grid size / memory

Run on Theodolos:
  cd ~/sol && source .venv/bin/activate
  python scaling_law.py
"""

import jax
import jax.numpy as jnp
from jax import jit, value_and_grad
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import os

os.environ.setdefault("MPLBACKEND", "Agg")

print(f"JAX devices: {jax.devices()}")

WAVELENGTH = 1.55
N_SILICA = 1.444
DN_MAX = 0.008
PITCH = 8.0
WG_WIDTH = 2.0


def gaussian(x, x0, sigma, amp=1.0):
    return amp * jnp.exp(-((x - x0) ** 2) / (2 * sigma**2))


def run_inverse_design(n_in, n_out, max_steps=None, target_cos=0.999, verbose=True):
    """Run inverse design for an n_out × n_in matmul. Returns stats dict."""

    n_ch = max(n_in, n_out)
    if max_steps is None:
        max_steps = 1000 if n_ch <= 32 else 500 if n_ch <= 128 else 300
    LX = n_ch * PITCH + 16
    LZ = 40.0 + n_ch * 2  # longer crystal for more channels

    px_per_um = 5 if n_ch <= 32 else 3 if n_ch <= 64 else 2
    NX = max(100, int(LX * px_per_um))
    NZ = max(100, int(LZ * px_per_um))

    dx = LX / NX
    dz = LZ / NZ
    k0 = 2 * jnp.pi / WAVELENGTH

    x = jnp.linspace(-LX / 2, LX / 2, NX)

    in_pos = jnp.array([-(n_in - 1) / 2 * PITCH + i * PITCH for i in range(n_in)])
    out_pos = jnp.array([-(n_out - 1) / 2 * PITCH + i * PITCH for i in range(n_out)])

    rng = np.random.RandomState(42)
    W = rng.rand(n_out, n_in).astype(np.float32)
    W = W / W.sum(axis=0, keepdims=True)  # normalize columns for energy conservation

    x_input = np.ones(n_in, dtype=np.float32) / np.sqrt(n_in)
    y_target = W @ x_input

    # Build base profile
    n_base = jnp.ones((NZ, NX)) * N_SILICA
    z_in_end = int(6.0 / dz)
    z_out_start = int((LZ - 6.0) / dz)

    for iz in range(z_in_end):
        for xc in in_pos:
            mask = jnp.exp(-((x - xc) ** 2) / (2 * (WG_WIDTH / 2) ** 2))
            n_base = n_base.at[iz].add(DN_MAX * mask)
    for iz in range(z_out_start, NZ):
        for xc in out_pos:
            mask = jnp.exp(-((x - xc) ** 2) / (2 * (WG_WIDTH / 2) ** 2))
            n_base = n_base.at[iz].add(DN_MAX * mask)

    design_z_start = z_in_end
    design_z_end = z_out_start
    design_nz = design_z_end - design_z_start

    def make_input_beam(amplitudes):
        E = jnp.zeros(NX)
        for i in range(len(amplitudes)):
            E = E + gaussian(x, in_pos[i], WG_WIDTH / 2, amplitudes[i])
        return E

    @jit
    def bpm_forward(n_field, E_init):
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

        E, _ = jax.lax.scan(step, E, jnp.arange(NZ))
        return E  # just final field

    @jit
    def measure_outputs(E_out):
        I_out = jnp.abs(E_out) ** 2
        powers = []
        for j in range(n_out):
            window = jnp.exp(-((x - out_pos[j]) ** 2) / (2 * (PITCH / 3) ** 2))
            power = jnp.trapezoid(I_out * window, x)
            powers.append(power)
        return jnp.array(powers)

    def loss_fn(design_params):
        design_dn = jnp.tanh(design_params) * DN_MAX
        n_field = n_base.at[design_z_start:design_z_end].add(design_dn)
        E_init = make_input_beam(jnp.array(x_input))
        E_out = bpm_forward(n_field, E_init)
        powers = measure_outputs(E_out)
        crystal_ratios = powers / (powers.sum() + 1e-10)
        target_ratios = jnp.array(y_target) / (jnp.array(y_target).sum() + 1e-10)
        mse = jnp.mean((crystal_ratios - target_ratios) ** 2)
        smooth = jnp.mean(jnp.diff(design_params, axis=1) ** 2) * 0.01
        return mse + smooth

    loss_and_grad_fn = jit(value_and_grad(loss_fn))

    design_params = jnp.zeros((design_nz, NX))

    # Compile
    t_compile = time.time()
    loss, grads = loss_and_grad_fn(design_params)
    t_compile = time.time() - t_compile

    # Adam state
    m = jnp.zeros_like(design_params)
    v = jnp.zeros_like(design_params)
    lr = 0.01
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    t_start = time.time()
    converged_step = max_steps
    final_cos = 0.0

    for step in range(max_steps):
        loss, grads = loss_and_grad_fn(design_params)
        m = beta1 * m + (1 - beta1) * grads
        v = beta2 * v + (1 - beta2) * grads**2
        m_hat = m / (1 - beta1 ** (step + 1))
        v_hat = v / (1 - beta2 ** (step + 1))
        design_params = design_params - lr * m_hat / (jnp.sqrt(v_hat) + eps)

        if step % 100 == 0 or step == max_steps - 1:
            design_dn = jnp.tanh(design_params) * DN_MAX
            n_field = n_base.at[design_z_start:design_z_end].add(design_dn)
            E_init = make_input_beam(jnp.array(x_input))
            E_out = bpm_forward(n_field, E_init)
            powers = np.array(measure_outputs(E_out))
            ratios = powers / (powers.sum() + 1e-10)
            t_ratios = y_target / y_target.sum()
            cos = float(
                np.dot(ratios, t_ratios)
                / (np.linalg.norm(ratios) * np.linalg.norm(t_ratios) + 1e-10)
            )
            final_cos = cos

            if cos >= target_cos and converged_step == max_steps:
                converged_step = step

    t_total = time.time() - t_start

    n_params = design_nz * NX
    result = {
        "n_in": n_in,
        "n_out": n_out,
        "grid": (NX, NZ),
        "n_params": n_params,
        "compile_s": t_compile,
        "total_s": t_total,
        "steps_to_converge": converged_step,
        "final_cos_sim": final_cos,
        "final_loss": float(loss),
        "crystal_um": (LX, LZ),
    }

    if verbose:
        print(
            f"  {n_out}×{n_in:>2d} | "
            f"grid {NX:>4d}×{NZ:>4d} | "
            f"params {n_params:>7,d} | "
            f"conv@{converged_step:>4d} | "
            f"cos={final_cos:.6f} | "
            f"{t_total:>6.1f}s"
        )

    return result


# ═══════════════════════════════════════════════════════════════
#  Run the sweep
# ═══════════════════════════════════════════════════════════════

configs = [
    (2, 2),
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
    (64, 64),
    (128, 128),
    (256, 256),
]

print(f"\n{'=' * 80}")
print("  SCALING LAW: Inverse Design Compute vs Matrix Size")
print(f"{'=' * 80}")
print(
    f"  {'Shape':>6s} | {'Grid':>10s} | {'Params':>9s} | {'Conv@':>6s} | {'Cos Sim':>10s} | {'Time':>7s}"
)
print(f"  {'-' * 6} | {'-' * 10} | {'-' * 9} | {'-' * 6} | {'-' * 10} | {'-' * 7}")

results = []
for n_in, n_out in configs:
    try:
        r = run_inverse_design(n_in, n_out, max_steps=2000)
        results.append(r)
    except Exception as e:
        print(f"  {n_out}×{n_in} FAILED: {e}")

# ═══════════════════════════════════════════════════════════════
#  Plot scaling laws
# ═══════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(18, 10), facecolor="#0a0a1a")
gs = GridSpec(2, 3, hspace=0.35, wspace=0.3)

dims = [r["n_in"] * r["n_out"] for r in results]
labels = [f"{r['n_out']}×{r['n_in']}" for r in results]

# (a) Time vs matrix elements
ax = fig.add_subplot(gs[0, 0])
ax.set_facecolor("#0e0e1e")
ax.loglog(
    dims, [r["total_s"] for r in results], "o-", color="#ff6b35", lw=2, markersize=8
)
ax.set_xlabel("Matrix elements (N_out × N_in)", color="#ccc")
ax.set_ylabel("Optimization time (s)", color="#ccc")
ax.set_title("Compute time vs matrix size", color="#e0e0e0", fontweight="bold")
ax.tick_params(colors="#999")
ax.grid(True, alpha=0.1)
for i, label in enumerate(labels):
    ax.annotate(
        label,
        (dims[i], results[i]["total_s"]),
        textcoords="offset points",
        xytext=(5, 5),
        color="#888",
        fontsize=7,
    )

# (b) Steps to converge vs matrix elements
ax = fig.add_subplot(gs[0, 1])
ax.set_facecolor("#0e0e1e")
conv_steps = [r["steps_to_converge"] for r in results]
colors = ["#22c55e" if s < 2000 else "#ef4444" for s in conv_steps]
ax.bar(range(len(results)), conv_steps, color=colors, alpha=0.8)
ax.set_xticks(range(len(results)))
ax.set_xticklabels(labels, rotation=45, fontsize=8)
ax.set_ylabel("Steps to cos_sim > 0.999", color="#ccc")
ax.set_title("Convergence speed", color="#e0e0e0", fontweight="bold")
ax.tick_params(colors="#999")
ax.axhline(2000, color="#ef4444", ls="--", lw=0.5, alpha=0.5)
ax.text(
    len(results) - 1, 2050, "did not converge", color="#ef4444", fontsize=7, ha="right"
)

# (c) Final cosine similarity
ax = fig.add_subplot(gs[0, 2])
ax.set_facecolor("#0e0e1e")
cos_vals = [r["final_cos_sim"] for r in results]
bar_colors = [
    "#22c55e" if c > 0.999 else "#ff6b35" if c > 0.99 else "#ef4444" for c in cos_vals
]
ax.bar(range(len(results)), cos_vals, color=bar_colors, alpha=0.8)
ax.set_xticks(range(len(results)))
ax.set_xticklabels(labels, rotation=45, fontsize=8)
ax.set_ylabel("Cosine similarity", color="#ccc")
ax.set_title("Final accuracy vs matrix size", color="#e0e0e0", fontweight="bold")
ax.tick_params(colors="#999")
ax.set_ylim(min(cos_vals) - 0.01, 1.005)
ax.axhline(0.999, color="#22c55e", ls="--", lw=0.5, alpha=0.5)
ax.axhline(0.99, color="#ff6b35", ls="--", lw=0.5, alpha=0.5)

# (d) Params vs matrix elements
ax = fig.add_subplot(gs[1, 0])
ax.set_facecolor("#0e0e1e")
ax.loglog(
    dims, [r["n_params"] for r in results], "s-", color="#a855f7", lw=2, markersize=8
)
ax.set_xlabel("Matrix elements", color="#ccc")
ax.set_ylabel("Optimizable Δn parameters", color="#ccc")
ax.set_title("Design space size", color="#e0e0e0", fontweight="bold")
ax.tick_params(colors="#999")
ax.grid(True, alpha=0.1)

# (e) Time per step vs matrix elements
ax = fig.add_subplot(gs[1, 1])
ax.set_facecolor("#0e0e1e")
time_per_step = [r["total_s"] / 2000 for r in results]
ax.loglog(dims, time_per_step, "D-", color="#00d4ff", lw=2, markersize=8)
ax.set_xlabel("Matrix elements", color="#ccc")
ax.set_ylabel("Time per Adam step (s)", color="#ccc")
ax.set_title("Per-step cost scaling", color="#e0e0e0", fontweight="bold")
ax.tick_params(colors="#999")
ax.grid(True, alpha=0.1)

# Fit power law
log_dims = np.log(dims)
log_times = np.log(time_per_step)
slope, intercept = np.polyfit(log_dims, log_times, 1)
ax.text(
    0.05,
    0.95,
    f"Scaling: O(n^{slope:.2f})",
    transform=ax.transAxes,
    color="#00d4ff",
    fontsize=11,
    fontweight="bold",
    va="top",
)

# (f) Summary table
ax = fig.add_subplot(gs[1, 2])
ax.set_facecolor("#0a0a1a")
ax.axis("off")

table_text = f"SCALING LAW SUMMARY\n{'=' * 35}\n\n"
table_text += f"Per-step scaling: O(n^{slope:.2f})\n"
table_text += "  (n = matrix elements)\n\n"
table_text += f"{'Shape':>7s} {'Time':>7s} {'Cos':>8s} {'Conv':>6s}\n"
table_text += f"{'-' * 7} {'-' * 7} {'-' * 8} {'-' * 6}\n"
for r in results:
    shape = f"{r['n_out']}×{r['n_in']}"
    conv = f"{r['steps_to_converge']}" if r["steps_to_converge"] < 2000 else "DNF"
    table_text += (
        f"{shape:>7s} {r['total_s']:>6.1f}s {r['final_cos_sim']:>8.4f} {conv:>6s}\n"
    )

ax.text(
    0.05,
    0.95,
    table_text,
    transform=ax.transAxes,
    fontsize=9,
    color="#e0e0e0",
    va="top",
    family="monospace",
    bbox=dict(boxstyle="round,pad=0.5", fc="#111", ec="#333"),
)

plt.suptitle(
    "Scaling Law: How Inverse Design Compute Grows with Matrix Size\n"
    "GPU-accelerated JAX + Adam optimizer on RTX 3090",
    fontsize=14,
    fontweight="bold",
    color="white",
    y=0.98,
)

plt.savefig(
    "scaling_law.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
)
print("\nSaved: scaling_law.png")
print("Done.")
