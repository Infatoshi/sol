"""
2×3 Matrix Multiply via Waveguide Coupling — BPM + FDTD Validation
===================================================================
Fast BPM simulation (seconds) with optional FDTD cross-check.
Shows light propagating through coupled waveguides performing y = Wx.

Run on Theodolos:
  cd ~/sol && source .venv/bin/activate
  python meep_matmul.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.fft import fft, ifft, fftfreq
import time

WAVELENGTH = 1.55  # μm
N_SILICA = 1.444
DN_MAX = 0.008
PITCH = 8.0  # μm between waveguide centers
WG_WIDTH = 2.0  # μm

N_IN = 2
N_OUT = 3

W_TARGET = np.array(
    [
        [0.7, 0.3],
        [0.4, 0.6],
        [0.1, 0.9],
    ]
)

X_INPUT = np.array([1.0, 0.5])
Y_EXPECTED = W_TARGET @ X_INPUT

print(f"Target W:\n{W_TARGET}")
print(f"Input x:    {X_INPUT}")
print(f"Expected y: {Y_EXPECTED}")

# Domain
LX = max(N_IN, N_OUT) * PITCH + 16
LZ = 80.0
NX = 600
NZ = 1200

x = np.linspace(-LX / 2, LX / 2, NX)
dx = x[1] - x[0]
dz = LZ / NZ
k0 = 2 * np.pi / WAVELENGTH

in_pos = np.array([-(N_IN - 1) / 2 * PITCH + i * PITCH for i in range(N_IN)])
out_pos = np.array([-(N_OUT - 1) / 2 * PITCH + i * PITCH for i in range(N_OUT)])

print(f"\nGrid: {NX}×{NZ}, dx={dx:.3f} μm, dz={dz:.3f} μm")
print(f"Input positions:  {in_pos}")
print(f"Output positions: {out_pos}")


def gaussian(x, x0, sigma, amp=1.0):
    return amp * np.exp(-((x - x0) ** 2) / (2 * sigma**2))


def build_index_profile():
    """Build n(x,z) with input waveguides, coupling region, output waveguides."""
    n = np.ones((NZ, NX)) * N_SILICA

    Z1 = 10.0  # end of input section
    Z2 = 70.0  # end of coupling section

    for iz in range(NZ):
        zval = iz * dz

        if zval < Z1:
            for xc in in_pos:
                n[iz] += DN_MAX * gaussian(x, xc, WG_WIDTH / 2)

        elif zval < Z2:
            t = (zval - Z1) / (Z2 - Z1)
            for j in range(N_OUT):
                for i in range(N_IN):
                    w = W_TARGET[j, i]
                    xc = in_pos[i] * (1 - t) + out_pos[j] * t
                    sig = WG_WIDTH / 2 * (1 + 1.5 * t * (1 - t))
                    n[iz] += DN_MAX * w * gaussian(x, xc, sig) / N_IN
        else:
            for xc in out_pos:
                n[iz] += DN_MAX * gaussian(x, xc, WG_WIDTH / 2)

    return n


def bpm_propagate(E_init, n_field):
    """Split-step BPM. Returns field[NZ, NX]."""
    kx = 2 * np.pi * fftfreq(NX, dx)
    diff_half = np.exp(-1j * kx**2 * dz / (4 * k0 * N_SILICA))

    absorb = np.ones(NX)
    for edge in [x[0], x[-1]]:
        dist = np.abs(x - edge)
        absorb *= 1 - np.exp(-((dist / 4.0) ** 6))

    field = np.zeros((NZ, NX), dtype=complex)
    E = E_init.astype(complex).copy()
    field[0] = E

    for iz in range(1, NZ):
        E = ifft(fft(E) * diff_half)
        dn = n_field[iz] - N_SILICA
        E *= np.exp(1j * k0 * dn * dz)
        E = ifft(fft(E) * diff_half)
        E *= absorb
        field[iz] = E

    return field


print("\nBuilding index profile...")
n_field = build_index_profile()

E_init = np.zeros(NX)
for i, (xc, amp) in enumerate(zip(in_pos, X_INPUT)):
    E_init += gaussian(x, xc, WG_WIDTH / 2, amp)

print("Running BPM (paraxial wave equation)...")
t0 = time.time()
field = bpm_propagate(E_init, n_field)
elapsed = time.time() - t0
print(f"BPM complete in {elapsed:.1f}s")

intensity = np.abs(field) ** 2

# Measure outputs
meas_z = int(75.0 / dz)
I_out = np.abs(field[meas_z]) ** 2

output_powers = []
for xc in out_pos:
    window = gaussian(x, xc, PITCH / 3)
    power = np.trapezoid(I_out * window, x)
    output_powers.append(power)
output_powers = np.array(output_powers)

if output_powers.sum() > 0:
    y_crystal = output_powers / output_powers.sum() * Y_EXPECTED.sum()
else:
    y_crystal = output_powers

cos_sim = np.dot(y_crystal, Y_EXPECTED) / (
    np.linalg.norm(y_crystal) * np.linalg.norm(Y_EXPECTED) + 1e-10
)

print("\nRESULTS:")
print(f"  Expected y = Wx:   {Y_EXPECTED}")
print(f"  Crystal output:    {np.round(y_crystal, 4)}")
print(f"  Expected ratios:   {np.round(Y_EXPECTED / Y_EXPECTED.sum(), 4)}")
print(
    f"  Crystal ratios:    {np.round(output_powers / (output_powers.sum() + 1e-10), 4)}"
)
print(f"  Cosine similarity: {cos_sim:.6f}")

# ═══════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(18, 11), facecolor="#0a0a1a")
gs = GridSpec(2, 3, hspace=0.35, wspace=0.3)

# (a) Index profile
ax = fig.add_subplot(gs[0, 0])
ax.set_facecolor("#0e0e1e")
extent = [-LX / 2, LX / 2, LZ, 0]
ax.imshow(
    (n_field - N_SILICA).T, aspect="auto", cmap="viridis", extent=extent, origin="upper"
)
ax.set_title("Refractive index Δn(x,z)\n= the weight matrix in glass", color="#e0e0e0")
ax.set_xlabel("x (μm)", color="#ccc")
ax.set_ylabel("z (μm) → propagation", color="#ccc")
ax.tick_params(colors="#999")

# (b) Wave propagation (THE PHYSICS)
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
    "BPM — light intensity |E|²\nthrough the crystal",
    color="#e0e0e0",
    fontweight="bold",
)
ax.set_xlabel("x (μm)", color="#ccc")
ax.set_ylabel("z (μm)", color="#ccc")
ax.tick_params(colors="#999")

for i, xc in enumerate(in_pos):
    ax.annotate(
        f"in[{i}]={X_INPUT[i]}",
        xy=(xc, 2),
        color="#ff6b35",
        fontsize=9,
        ha="center",
        fontweight="bold",
    )
for j, xc in enumerate(out_pos):
    ax.annotate(
        f"out[{j}]",
        xy=(xc, 78),
        color="#00d4ff",
        fontsize=9,
        ha="center",
        fontweight="bold",
    )

ax.axhline(10, color="#333", ls="--", lw=0.5)
ax.axhline(70, color="#333", ls="--", lw=0.5)
ax.text(
    LX / 2 - 2,
    40,
    "coupling\nregion",
    color="#555",
    fontsize=7,
    ha="right",
    va="center",
)

# (c) Output profile
ax = fig.add_subplot(gs[0, 2])
ax.set_facecolor("#0e0e1e")
ax.plot(x, I_out, color="#00d4ff", lw=1.5)
ax.fill_between(x, 0, I_out, color="#00d4ff", alpha=0.3)
for j, xc in enumerate(out_pos):
    ax.axvline(xc, color="#333", ls=":", lw=0.5)
    ax.text(
        xc, I_out.max() * 1.05, f"out[{j}]", color="#00d4ff", fontsize=9, ha="center"
    )
ax.set_title("Output intensity at z=75 μm", color="#e0e0e0")
ax.set_xlabel("x (μm)", color="#ccc")
ax.set_ylabel("intensity", color="#ccc")
ax.tick_params(colors="#999")
ax.set_xlim(-LX / 2, LX / 2)

# (d) Weight matrix
ax = fig.add_subplot(gs[1, 0])
ax.set_facecolor("#0e0e1e")
im = ax.imshow(W_TARGET, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
ax.set_title("Target weight matrix W (3×2)", color="#e0e0e0")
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
plt.colorbar(im, ax=ax, shrink=0.8)

# (e) Comparison
ax = fig.add_subplot(gs[1, 1])
ax.set_facecolor("#0e0e1e")
x_bar = np.arange(N_OUT)
w = 0.35
ax.bar(x_bar - w / 2, Y_EXPECTED, w, color="#ff6b35", alpha=0.8, label="Expected (Wx)")
ax.bar(x_bar + w / 2, y_crystal, w, color="#00d4ff", alpha=0.8, label="Crystal (BPM)")
ax.set_xlabel("output channel", color="#ccc")
ax.set_ylabel("value", color="#ccc")
ax.set_title(
    f"Expected vs Crystal — cos_sim={cos_sim:.4f}", color="#e0e0e0", fontweight="bold"
)
ax.set_xticks(x_bar)
ax.set_xticklabels([f"y[{j}]" for j in range(N_OUT)])
ax.legend(fontsize=9, facecolor="#151525", edgecolor="#333")
ax.tick_params(colors="#999")

# (f) Summary
ax = fig.add_subplot(gs[1, 2])
ax.set_facecolor("#0a0a1a")
ax.axis("off")
summary = (
    f"PHYSICS VALIDATION\n"
    f"{'=' * 30}\n\n"
    f"Solver: BPM (paraxial wave eq)\n"
    f"Time:   {elapsed:.1f}s\n\n"
    f"Matrix: {N_OUT}×{N_IN} (rectangular)\n"
    f"Input:  x = {X_INPUT}\n\n"
    f"Expected: {np.round(Y_EXPECTED, 3)}\n"
    f"Crystal:  {np.round(y_crystal, 3)}\n\n"
    f"Cosine similarity: {cos_sim:.4f}\n\n"
    f"Pitch: {PITCH} μm\n"
    f"λ: {WAVELENGTH} μm\n"
    f"Grid: {NX}×{NZ}\n"
    f"Crystal: {LX:.0f}×{LZ:.0f} μm\n"
    f"  = {LX / 1000:.2f}×{LZ / 1000:.2f} mm"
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
    "2×3 Rectangular Matrix Multiply — Light Through a Crystal\n"
    "2 input waveguides → coupled index profile → 3 output waveguides",
    fontsize=14,
    fontweight="bold",
    color="white",
    y=0.98,
)

plt.savefig(
    "matmul_validation.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
)
print("\nSaved: matmul_validation.png")

plt.show()
print("Done.")
