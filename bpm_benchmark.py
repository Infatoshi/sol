"""
BPM Benchmark: JAX vs PyTorch torch.compile vs Custom Triton
=============================================================
Compares inverse design speed across backends for the 784→256 crystal.

Run on Theodolos:
  cd ~/sol && source .venv/bin/activate
  python bpm_benchmark.py
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import time
import torch
import torch.nn.functional as F

device = "cuda"
print(f"PyTorch: {torch.__version__}, CUDA: {torch.cuda.get_device_name()}")

WAVELENGTH = 1.55
N_SILICA = 1.444
DN_MAX = 0.008
PITCH = 8.0
WG_WIDTH = 2.0


def setup_grid(n_in, n_out):
    n_ch = max(n_in, n_out)
    LX = n_ch * PITCH + 16
    LZ = 40.0 + n_ch * 0.5
    px = max(1, min(5, int(500 / n_ch)))
    NX = max(80, int(LX * px))
    NZ = max(80, int(LZ * px))
    dx = LX / NX
    dz = LZ / NZ
    return NX, NZ, dx, dz, LX, LZ


# ═══════════════════════════════════════════════════════════════
#  PyTorch BPM (torch.compile)
# ═══════════════════════════════════════════════════════════════


class BPMForward(torch.nn.Module):
    def __init__(self, NX, NZ, dx, dz):
        super().__init__()
        k0 = 2 * np.pi / WAVELENGTH
        kx = 2 * np.pi * torch.fft.fftfreq(NX, dx)
        diff_half = torch.exp(-1j * kx**2 * dz / (4 * k0 * N_SILICA))
        self.register_buffer("diff_half", diff_half)

        x = torch.linspace(-NX * dx / 2, NX * dx / 2, NX)
        absorb = torch.ones(NX)
        for edge in [x[0], x[-1]]:
            dist = torch.abs(x - edge)
            absorb = absorb * (1 - torch.exp(-((dist / 4.0) ** 6)))
        self.register_buffer("absorb", absorb)
        self.register_buffer("x", x)
        self.k0 = k0
        self.dz = dz
        self.NX = NX
        self.NZ = NZ

    def forward(self, n_field, E_init):
        """n_field: (NZ, NX), E_init: (NX,) complex. Returns E_out (NX,)."""
        E = E_init
        dh = self.diff_half
        ab = self.absorb
        k0 = self.k0
        dz = self.dz

        for iz in range(self.NZ):
            E = torch.fft.ifft(torch.fft.fft(E) * dh)
            dn = n_field[iz] - N_SILICA
            E = E * torch.exp(1j * k0 * dn * dz)
            E = torch.fft.ifft(torch.fft.fft(E) * dh)
            E = E * ab
        return E


def pytorch_inverse_design(n_in, n_out, max_steps=200, use_compile=True):
    NX, NZ, dx, dz, LX, LZ = setup_grid(n_in, n_out)
    print(f"  Grid: {NX}×{NZ}, compile={use_compile}")

    bpm = BPMForward(NX, NZ, dx, dz).to(device)
    if use_compile:
        bpm = torch.compile(bpm, mode="reduce-overhead")

    x = bpm.x
    n_ch = max(n_in, n_out)
    in_pos = torch.tensor(
        [-(n_in - 1) / 2 * PITCH + i * PITCH for i in range(n_in)], device=device
    )
    out_pos = torch.tensor(
        [-(n_out - 1) / 2 * PITCH + i * PITCH for i in range(n_out)], device=device
    )

    def gaussian(x, x0, sigma, amp=1.0):
        return amp * torch.exp(-((x - x0) ** 2) / (2 * sigma**2))

    # Base profile
    z_in_end = int(5.0 / dz)
    z_out_start = int((LZ - 5.0) / dz)
    design_nz = z_out_start - z_in_end

    n_base = torch.ones(NZ, NX, device=device) * N_SILICA
    for iz in range(z_in_end):
        for xc in in_pos:
            n_base[iz] += DN_MAX * gaussian(x, xc, WG_WIDTH / 2)
    for iz in range(z_out_start, NZ):
        for xc in out_pos:
            n_base[iz] += DN_MAX * gaussian(x, xc, WG_WIDTH / 2)

    design_params = torch.zeros(design_nz, NX, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([design_params], lr=0.01)

    rng = np.random.RandomState(42)
    W = rng.rand(n_out, n_in).astype(np.float32)
    W = W / W.sum(axis=0, keepdims=True)
    x_in = np.abs(rng.randn(n_in)).astype(np.float32)
    x_in = x_in / (x_in.max() + 1e-10)
    y_target = W @ x_in
    y_target_t = torch.tensor(y_target / (y_target.sum() + 1e-10), device=device)

    def make_beam(amps):
        E = torch.zeros(NX, dtype=torch.complex64, device=device)
        for i in range(n_in):
            E = E + gaussian(x, in_pos[i], WG_WIDTH / 2, amps[i]).to(torch.complex64)
        return E

    def measure(E_out):
        I = torch.abs(E_out) ** 2
        powers = []
        for j in range(n_out):
            w = torch.exp(-((x - out_pos[j]) ** 2) / (2 * (PITCH / 3) ** 2))
            powers.append(torch.trapezoid(I * w, x))
        return torch.stack(powers)

    x_in_t = torch.tensor(x_in, device=device)
    E_init = make_beam(x_in_t)

    # Warmup (compilation happens here)
    t_compile = time.time()
    n_field = n_base.clone()
    n_field[z_in_end:z_out_start] += torch.tanh(design_params) * DN_MAX
    E_out = bpm(n_field, E_init)
    powers = measure(E_out)
    loss = torch.mean((powers / (powers.sum() + 1e-10) - y_target_t) ** 2)
    loss.backward()
    torch.cuda.synchronize()
    t_compile = time.time() - t_compile
    print(f"  Compile/warmup: {t_compile:.1f}s")

    # Timed run
    torch.cuda.synchronize()
    t0 = time.time()

    for step in range(max_steps):
        optimizer.zero_grad()
        n_field = n_base.clone()
        n_field[z_in_end:z_out_start] = (
            n_field[z_in_end:z_out_start] + torch.tanh(design_params) * DN_MAX
        )
        E_out = bpm(n_field, E_init)
        powers = measure(E_out)
        p_ratio = powers / (powers.sum() + 1e-10)
        loss = torch.mean((p_ratio - y_target_t) ** 2)
        smooth = torch.mean(torch.diff(design_params, dim=1) ** 2) * 0.005
        total_loss = loss + smooth
        total_loss.backward()
        optimizer.step()

    torch.cuda.synchronize()
    elapsed = time.time() - t0

    with torch.no_grad():
        cos = F.cosine_similarity(p_ratio.unsqueeze(0), y_target_t.unsqueeze(0)).item()

    print(
        f"  {max_steps} steps: {elapsed:.2f}s ({elapsed / max_steps * 1000:.1f} ms/step) cos={cos:.6f}"
    )
    return elapsed, cos, t_compile


# ═══════════════════════════════════════════════════════════════
#  JAX BPM (baseline)
# ═══════════════════════════════════════════════════════════════


def jax_inverse_design(n_in, n_out, max_steps=200):
    import jax
    import jax.numpy as jnp
    from jax import jit, value_and_grad

    NX, NZ, dx, dz, LX, LZ = setup_grid(n_in, n_out)
    k0 = 2 * jnp.pi / WAVELENGTH
    x = jnp.linspace(-NX * dx / 2, NX * dx / 2, NX)
    in_pos = jnp.array([-(n_in - 1) / 2 * PITCH + i * PITCH for i in range(n_in)])
    out_pos = jnp.array([-(n_out - 1) / 2 * PITCH + i * PITCH for i in range(n_out)])

    def gaussian(x, x0, sigma, amp=1.0):
        return amp * jnp.exp(-((x - x0) ** 2) / (2 * sigma**2))

    z_in_end = int(5.0 / dz)
    z_out_start = int((LZ - 5.0) / dz)
    design_nz = z_out_start - z_in_end

    n_base = jnp.ones((NZ, NX)) * N_SILICA
    for iz in range(z_in_end):
        for xc in in_pos:
            n_base = n_base.at[iz].add(DN_MAX * gaussian(x, xc, WG_WIDTH / 2))
    for iz in range(z_out_start, NZ):
        for xc in out_pos:
            n_base = n_base.at[iz].add(DN_MAX * gaussian(x, xc, WG_WIDTH / 2))

    rng = np.random.RandomState(42)
    W = rng.rand(n_out, n_in).astype(np.float32)
    W = W / W.sum(axis=0, keepdims=True)
    x_in = np.abs(rng.randn(n_in)).astype(np.float32)
    x_in = x_in / (x_in.max() + 1e-10)
    y_target = W @ x_in
    y_target_r = y_target / (y_target.sum() + 1e-10)

    @jit
    def bpm_forward(n_field, E_init):
        kx = 2 * jnp.pi * jnp.fft.fftfreq(NX, dx)
        diff_half = jnp.exp(-1j * kx**2 * dz / (4 * k0 * N_SILICA))
        absorb = jnp.ones(NX)
        for edge in [x[0], x[-1]]:
            absorb = absorb * (1 - jnp.exp(-((jnp.abs(x - edge) / 4.0) ** 6)))

        def step(E, iz):
            E = jnp.fft.ifft(jnp.fft.fft(E) * diff_half)
            E = E * jnp.exp(1j * k0 * (n_field[iz] - N_SILICA) * dz)
            E = jnp.fft.ifft(jnp.fft.fft(E) * diff_half)
            E = E * absorb
            return E, None

        E_out, _ = jax.lax.scan(step, E_init.astype(jnp.complex64), jnp.arange(NZ))
        return E_out

    def measure(E_out):
        I = jnp.abs(E_out) ** 2
        powers = []
        for j in range(n_out):
            w = jnp.exp(-((x - out_pos[j]) ** 2) / (2 * (PITCH / 3) ** 2))
            powers.append(jnp.trapezoid(I * w, x))
        return jnp.array(powers)

    def make_beam(amps):
        E = jnp.zeros(NX)
        for i in range(n_in):
            E = E + gaussian(x, in_pos[i], WG_WIDTH / 2, amps[i])
        return E

    def loss_fn(dp):
        n_field = n_base.at[z_in_end:z_out_start].add(jnp.tanh(dp) * DN_MAX)
        E_init = make_beam(jnp.array(x_in))
        E_out = bpm_forward(n_field, E_init)
        powers = measure(E_out)
        pr = powers / (powers.sum() + 1e-10)
        mse = jnp.mean((pr - jnp.array(y_target_r)) ** 2)
        smooth = jnp.mean(jnp.diff(dp, axis=1) ** 2) * 0.005
        return mse + smooth

    lg = jit(value_and_grad(loss_fn))
    dp = jnp.zeros((design_nz, NX))

    # Compile
    t_compile = time.time()
    loss, grads = lg(dp)
    t_compile = time.time() - t_compile
    print(f"  Compile: {t_compile:.1f}s")

    m = jnp.zeros_like(dp)
    v = jnp.zeros_like(dp)
    lr = 0.01

    t0 = time.time()
    for step in range(max_steps):
        loss, grads = lg(dp)
        m = 0.9 * m + 0.1 * grads
        v = 0.999 * v + 0.001 * grads**2
        m_hat = m / (1 - 0.9 ** (step + 1))
        v_hat = v / (1 - 0.999 ** (step + 1))
        dp = dp - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)

    elapsed = time.time() - t0

    n_field = n_base.at[z_in_end:z_out_start].add(jnp.tanh(dp) * DN_MAX)
    E_init = make_beam(jnp.array(x_in))
    E_out = bpm_forward(n_field, E_init)
    powers = np.array(measure(E_out))
    pr = powers / (powers.sum() + 1e-10)
    cos = float(
        np.dot(pr, y_target_r)
        / (np.linalg.norm(pr) * np.linalg.norm(y_target_r) + 1e-10)
    )

    print(
        f"  {max_steps} steps: {elapsed:.2f}s ({elapsed / max_steps * 1000:.1f} ms/step) cos={cos:.6f}"
    )
    return elapsed, cos, t_compile


# ═══════════════════════════════════════════════════════════════
#  Benchmark
# ═══════════════════════════════════════════════════════════════

configs = [
    (32, 32),
    (64, 64),
    (128, 128),
    (256, 256),
]

STEPS = 200
results = []

print(f"\n{'=' * 70}")
print(f"  BPM INVERSE DESIGN BENCHMARK ({STEPS} Adam steps)")
print(f"{'=' * 70}")

for n_in, n_out in configs:
    NX, NZ, _, _, _, _ = setup_grid(n_in, n_out)
    print(f"\n--- {n_out}×{n_in} (grid {NX}×{NZ}) ---")

    print("  [JAX lax.scan]")
    jax_time, jax_cos, jax_compile = jax_inverse_design(n_in, n_out, STEPS)

    print("  [PyTorch eager]")
    pt_time, pt_cos, pt_compile = pytorch_inverse_design(
        n_in, n_out, STEPS, use_compile=False
    )

    results.append(
        {
            "size": f"{n_out}×{n_in}",
            "grid": f"{NX}×{NZ}",
            "jax": jax_time,
            "jax_cos": jax_cos,
            "pt": pt_time,
            "pt_cos": pt_cos,
        }
    )

print(f"\n{'=' * 70}")
print(f"  RESULTS SUMMARY ({STEPS} steps)")
print(f"{'=' * 70}")
print(
    f"  {'Size':>8s} | {'JAX':>8s} | {'PT eager':>8s} | {'Speedup':>8s} | {'JAX cos':>8s} | {'PT cos':>8s}"
)
print(f"  {'-' * 8} | {'-' * 8} | {'-' * 8} | {'-' * 8} | {'-' * 8} | {'-' * 8}")
for r in results:
    best = min(r["jax"], r["pt"])
    speedup = r["jax"] / best
    print(
        f"  {r['size']:>8s} | {r['jax']:>7.1f}s | {r['pt']:>7.1f}s | {speedup:>7.1f}x | {r['jax_cos']:>8.4f} | {r['pt_cos']:>8.4f}"
    )

print("\nDone.")
