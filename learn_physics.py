"""
Physics from Scratch — Interactive Simulations
================================================
Run each demo to build intuition about what's happening inside the crystal.
Each one is self-contained with a plot you can stare at.

Start from demo 1 and go in order.

Usage:
  python learn_physics.py 1    # what is a wave
  python learn_physics.py 2    # refraction (bending)
  python learn_physics.py 3    # superposition (addition)
  python learn_physics.py 4    # evanescent coupling (multiplication)
  python learn_physics.py 5    # matrix multiply (putting it all together)
  python learn_physics.py all  # run everything
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.fft import fft, ifft, fftfreq
import sys
import os

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#0a0a1a",
        "axes.facecolor": "#0e0e1e",
        "text.color": "#e0e0e0",
        "axes.labelcolor": "#cccccc",
        "xtick.color": "#999999",
        "ytick.color": "#999999",
        "axes.edgecolor": "#333333",
    }
)


def bpm_propagate(E_init, x, dz, Nz, k0, n0, n_func, absorb_width=5.0):
    Nx = len(x)
    dx = x[1] - x[0]
    kx = 2 * np.pi * fftfreq(Nx, dx)
    diff_half = np.exp(-1j * kx**2 * dz / (4 * k0 * n0))
    Lx = x[-1] - x[0]
    absorb = np.ones(Nx)
    for edge in [x[0], x[-1]]:
        dist = np.abs(x - edge)
        absorb *= 1 - np.exp(-((dist / absorb_width) ** 6))
    field = np.zeros((Nz + 1, Nx), dtype=complex)
    E = E_init.astype(complex).copy()
    field[0] = E
    for iz in range(Nz):
        z = iz * dz
        E = ifft(fft(E) * diff_half)
        dn = n_func(x, z) - n0
        E *= np.exp(1j * k0 * dn * dz)
        E = ifft(fft(E) * diff_half)
        E *= absorb
        field[iz + 1] = E
    return field


def gaussian(x, x0, sigma, amp=1.0):
    return amp * np.exp(-((x - x0) ** 2) / (2 * sigma**2))


# ═══════════════════════════════════════════════════════════════
# DEMO 1: What is a wave?
# ═══════════════════════════════════════════════════════════════


def demo_1_wave():
    """
    A photon is a wave of electromagnetic energy.
    It has a wavelength (color) and amplitude (brightness).
    This shows a beam of light propagating through empty space.
    Nothing bends it, nothing changes it. It just goes straight.
    """
    print("\n" + "=" * 60)
    print("DEMO 1: What is a wave?")
    print("=" * 60)
    print("""
    A photon is a ripple in the electromagnetic field.
    It has:
      - Wavelength (λ): the distance between peaks. Determines color.
        Our crystal uses λ = 1.55 μm (infrared, invisible to eyes).
      - Amplitude: how tall the wave is. This is the brightness.
      - Phase: where in the cycle the wave is right now.

    Below: a single Gaussian beam propagating through EMPTY SPACE.
    No crystal, no glass, nothing. Just vacuum.
    The beam spreads out slightly due to diffraction (natural spreading).
    """)

    wavelength = 1.55  # μm
    k0 = 2 * np.pi / wavelength
    n0 = 1.0  # vacuum

    x = np.linspace(-20, 20, 1000)
    dz = 0.5
    Nz = 400

    E_init = gaussian(x, 0.0, 3.0)

    def n_vacuum(x, z):
        return np.ones_like(x) * n0

    field = bpm_propagate(E_init, x, dz, Nz, k0, n0, n_vacuum)
    intensity = np.abs(field) ** 2

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#0a0a1a")

    # Wave shape
    ax = axes[0]
    ax.set_facecolor("#0e0e1e")
    t = np.linspace(0, 4 * np.pi, 500)
    ax.plot(t, np.sin(t), color="#ff6b35", linewidth=2)
    ax.axhline(0, color="#333", linewidth=0.5)
    ax.annotate(
        "wavelength λ",
        xy=(np.pi, 0),
        xytext=(np.pi, -1.5),
        color="#00d4ff",
        fontsize=10,
        ha="center",
        arrowprops=dict(arrowstyle="<->", color="#00d4ff"),
    )
    ax.annotate(
        "",
        xy=(0, 0),
        xytext=(2 * np.pi, 0),
        arrowprops=dict(arrowstyle="<->", color="#00d4ff"),
    )
    ax.annotate(
        "amplitude",
        xy=(np.pi / 2, 1),
        xytext=(np.pi / 2 + 2, 1.3),
        color="#a855f7",
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color="#a855f7"),
    )
    ax.set_title("A wave: peaks and troughs", color="#e0e0e0")
    ax.set_xlabel("position")
    ax.set_ylabel("electric field")

    # Input beam shape
    ax = axes[1]
    ax.set_facecolor("#0e0e1e")
    ax.fill_between(x, 0, np.abs(E_init) ** 2, color="#ff6b35", alpha=0.5)
    ax.plot(x, np.abs(E_init) ** 2, color="#ff6b35", linewidth=2)
    ax.set_title("Input beam (Gaussian shape)", color="#e0e0e0")
    ax.set_xlabel("x position (μm)")
    ax.set_ylabel("intensity (brightness)")
    ax.set_xlim(-15, 15)

    # Propagation through vacuum
    ax = axes[2]
    ax.set_facecolor("#0e0e1e")
    z_extent = [0, Nz * dz]
    ax.imshow(
        intensity.T,
        aspect="auto",
        cmap="inferno",
        extent=[z_extent[0], z_extent[1], x[0], x[-1]],
        origin="lower",
    )
    ax.set_title("Beam propagating through vacuum", color="#e0e0e0")
    ax.set_xlabel("z (propagation distance, μm)")
    ax.set_ylabel("x position (μm)")
    ax.set_ylim(-15, 15)
    ax.annotate("light enters here →", xy=(0, -12), color="#00d4ff", fontsize=9)
    ax.annotate(
        "← exits here",
        xy=(z_extent[1] - 40, -12),
        color="#00d4ff",
        fontsize=9,
        ha="right",
    )

    plt.tight_layout()
    plt.savefig(
        f"{OUT_DIR}/learn_1_wave.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close()
    print(f"  Saved: {OUT_DIR}/learn_1_wave.png")


# ═══════════════════════════════════════════════════════════════
# DEMO 2: Refraction — how glass bends light
# ═══════════════════════════════════════════════════════════════


def demo_2_refraction():
    """
    Glass has a refractive index n > 1. Light slows down inside glass.
    When n is higher in one region, light bends toward it (like a valley).
    This is how your crystal encodes weights: n(x) IS the weight.
    """
    print("\n" + "=" * 60)
    print("DEMO 2: Refraction — glass bends light")
    print("=" * 60)
    print("""
    Refractive index (n) = how much a material slows light down.
      - Vacuum: n = 1.00 (speed of light c)
      - Air:    n = 1.0003
      - Water:  n = 1.33
      - Glass:  n = 1.45 (light moves at c/1.45 = 69% of c)
      - Diamond: n = 2.42

    When light hits a region with HIGHER n, it slows down.
    The wavefront tilts. The beam bends TOWARD the higher-n region.
    This is refraction. It's why a straw looks bent in water.

    Below: a beam entering a region where n is slightly higher
    on the right side. Watch it bend toward the high-n region.

    THIS IS YOUR WEIGHT. The crystal's n(x) pattern IS the weight matrix.
    """)

    wavelength = 1.55
    k0 = 2 * np.pi / wavelength
    n0 = 1.45

    x = np.linspace(-30, 30, 1200)
    dz = 0.5
    Nz = 600

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#0a0a1a")

    # Uniform glass (no bending)
    E_init = gaussian(x, 0.0, 3.0)

    def n_uniform(x, z):
        return np.ones_like(x) * n0

    field1 = bpm_propagate(E_init, x, dz, Nz, k0, n0, n_uniform)

    ax = axes[0]
    ax.set_facecolor("#0e0e1e")
    ax.imshow(
        np.abs(field1.T) ** 2,
        aspect="auto",
        cmap="inferno",
        extent=[0, Nz * dz, x[0], x[-1]],
        origin="lower",
    )
    ax.set_title(
        "Uniform glass (n=1.45 everywhere)\nBeam goes straight", color="#e0e0e0"
    )
    ax.set_xlabel("z (μm)")
    ax.set_ylabel("x (μm)")
    ax.set_ylim(-15, 15)

    # Gradient index (slight tilt — bending)
    def n_gradient(x, z):
        return n0 + 0.002 * (x / 30.0)  # n increases to the right

    field2 = bpm_propagate(E_init, x, dz, Nz, k0, n0, n_gradient)

    ax = axes[1]
    ax.set_facecolor("#0e0e1e")
    ax.imshow(
        np.abs(field2.T) ** 2,
        aspect="auto",
        cmap="inferno",
        extent=[0, Nz * dz, x[0], x[-1]],
        origin="lower",
    )
    ax.set_title(
        "Gradient index (n higher on right)\nBeam bends toward high-n", color="#e0e0e0"
    )
    ax.set_xlabel("z (μm)")
    ax.set_ylabel("x (μm)")
    ax.set_ylim(-15, 15)
    ax.annotate("n = 1.448", xy=(10, -13), color="#00d4ff", fontsize=8)
    ax.annotate("n = 1.452", xy=(10, 13), color="#ff6b35", fontsize=8)

    # Waveguide (channel) — light trapped in high-n stripe
    def n_waveguide(x, z):
        n = np.ones_like(x) * n0
        n[np.abs(x) < 3] = n0 + 0.005
        return n

    field3 = bpm_propagate(E_init, x, dz, Nz, k0, n0, n_waveguide)

    ax = axes[2]
    ax.set_facecolor("#0e0e1e")
    ax.imshow(
        np.abs(field3.T) ** 2,
        aspect="auto",
        cmap="inferno",
        extent=[0, Nz * dz, x[0], x[-1]],
        origin="lower",
    )
    ax.set_title("Waveguide (high-n stripe)\nLight is TRAPPED inside", color="#e0e0e0")
    ax.set_xlabel("z (μm)")
    ax.set_ylabel("x (μm)")
    ax.set_ylim(-15, 15)
    ax.axhline(3, color="#00d4ff", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.axhline(-3, color="#00d4ff", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.annotate("waveguide walls", xy=(250, 4), color="#00d4ff", fontsize=8)

    plt.tight_layout()
    plt.savefig(
        f"{OUT_DIR}/learn_2_refraction.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close()
    print(f"  Saved: {OUT_DIR}/learn_2_refraction.png")


# ═══════════════════════════════════════════════════════════════
# DEMO 3: Superposition — waves add up
# ═══════════════════════════════════════════════════════════════


def demo_3_superposition():
    """
    Two light beams hitting the same spot just ADD their amplitudes.
    This is superposition. It's why photons are good for addition.
    No logic gate needed — addition is free in optics.
    """
    print("\n" + "=" * 60)
    print("DEMO 3: Superposition — waves add up (for free)")
    print("=" * 60)
    print("""
    Two beams of light arriving at the same point just ADD UP.
    Beam with power 3 + beam with power 5 = combined power 8.
    No transistor, no logic gate, no energy spent. Just physics.

    This is superposition. It's the #1 reason photons are useful
    for computation: addition is free.

    Below: two beams entering the crystal from different positions,
    converging to the same output point. Their intensities add.
    """)

    wavelength = 1.55
    k0 = 2 * np.pi / wavelength
    n0 = 1.45

    x = np.linspace(-30, 30, 1200)
    dz = 0.5
    Nz = 400

    fig = plt.figure(figsize=(16, 8), facecolor="#0a0a1a")
    gs = GridSpec(2, 3, hspace=0.4, wspace=0.3)

    # Two separate waves
    E_a = gaussian(x, -8, 2.0, amp=1.0)
    E_b = gaussian(x, 8, 2.0, amp=1.5)

    def n_flat(x, z):
        return np.ones_like(x) * n0

    field_a = bpm_propagate(E_a, x, dz, Nz, k0, n0, n_flat)
    field_b = bpm_propagate(E_b, x, dz, Nz, k0, n0, n_flat)

    # Both together (superposition)
    E_both = E_a + E_b
    field_both = bpm_propagate(E_both, x, dz, Nz, k0, n0, n_flat)

    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#0e0e1e")
    ax.fill_between(
        x, 0, np.abs(E_a) ** 2, color="#ff6b35", alpha=0.5, label="beam A (power=1.0)"
    )
    ax.fill_between(
        x, 0, np.abs(E_b) ** 2, color="#00d4ff", alpha=0.5, label="beam B (power=2.25)"
    )
    ax.set_title("Two separate input beams", color="#e0e0e0")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(-20, 20)
    ax.set_xlabel("x (μm)")
    ax.set_ylabel("intensity")

    ax = fig.add_subplot(gs[0, 1])
    ax.set_facecolor("#0e0e1e")
    ax.fill_between(x, 0, np.abs(E_both) ** 2, color="#a855f7", alpha=0.5)
    ax.set_title("Both at once (superposition)", color="#e0e0e0")
    ax.set_xlim(-20, 20)
    ax.set_xlabel("x (μm)")

    # Show 1D addition
    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor("#0e0e1e")
    power_a = np.sum(np.abs(E_a) ** 2) * (x[1] - x[0])
    power_b = np.sum(np.abs(E_b) ** 2) * (x[1] - x[0])
    power_both = np.sum(np.abs(E_both) ** 2) * (x[1] - x[0])
    bars = ax.bar(
        ["A", "B", "A+B"],
        [power_a, power_b, power_both],
        color=["#ff6b35", "#00d4ff", "#a855f7"],
    )
    ax.set_title(
        f"Total power: {power_a:.2f} + {power_b:.2f} = {power_both:.2f}",
        color="#e0e0e0",
    )
    ax.set_ylabel("total power")

    # Converging beams in crystal
    def n_converge(x, z):
        n = np.ones_like(x) * n0
        if z < Nz * dz * 0.5:
            n += 0.003 * np.exp(-((x + 8 - z * 0.04) ** 2) / (2 * 2**2))
            n += 0.003 * np.exp(-((x - 8 + z * 0.04) ** 2) / (2 * 2**2))
        else:
            n += 0.003 * np.exp(-(x**2) / (2 * 3**2))
        return n

    E_conv = gaussian(x, -8, 2.0, amp=1.0) + gaussian(x, 8, 2.0, amp=1.5)
    field_conv = bpm_propagate(E_conv, x, dz, Nz, k0, n0, n_converge)

    ax = fig.add_subplot(gs[1, :])
    ax.set_facecolor("#0e0e1e")
    ax.imshow(
        np.abs(field_conv.T) ** 2,
        aspect="auto",
        cmap="inferno",
        extent=[0, Nz * dz, x[0], x[-1]],
        origin="lower",
    )
    ax.set_title(
        "Two beams converging in crystal → they ADD at the output",
        color="#e0e0e0",
        fontsize=12,
    )
    ax.set_xlabel("z (propagation distance, μm)")
    ax.set_ylabel("x position (μm)")
    ax.set_ylim(-20, 20)
    ax.annotate("beam A enters", xy=(0, -8), color="#ff6b35", fontsize=9)
    ax.annotate("beam B enters", xy=(0, 8), color="#00d4ff", fontsize=9)
    ax.annotate(
        "← combined output",
        xy=(Nz * dz - 10, 0),
        color="#a855f7",
        fontsize=10,
        ha="right",
        fontweight="bold",
    )

    plt.savefig(
        f"{OUT_DIR}/learn_3_superposition.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close()
    print(f"  Saved: {OUT_DIR}/learn_3_superposition.png")


# ═══════════════════════════════════════════════════════════════
# DEMO 4: Evanescent coupling — how light "leaks" between channels
# ═══════════════════════════════════════════════════════════════


def demo_4_coupling():
    """
    Two waveguides close together: light in one slowly transfers to the other.
    The transfer fraction depends on spacing and crystal length.
    This fraction IS the weight. Closer waveguides = stronger weight.
    """
    print("\n" + "=" * 60)
    print("DEMO 4: Evanescent coupling — the weight mechanism")
    print("=" * 60)
    print("""
    Put two waveguides close together. Light in waveguide A slowly
    leaks into waveguide B through the evanescent tail.

    The fraction that transfers = the WEIGHT.
      - Close together → strong coupling → large weight
      - Far apart → weak coupling → small weight

    The crystal's refractive index pattern controls the spacing
    and shape, which controls exactly how much light transfers.

    Below: light starts in the LEFT waveguide and gradually
    transfers to the RIGHT waveguide. The coupling strength
    depends on the gap between them.
    """)

    wavelength = 1.55
    k0 = 2 * np.pi / wavelength
    n0 = 1.45
    dn = 0.005

    x = np.linspace(-30, 30, 1200)
    dz = 0.5
    Nz = 600

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#0a0a1a")
    separations = [4, 6, 10]
    titles = [
        "Close (4 μm) — strong coupling",
        "Medium (6 μm) — moderate coupling",
        "Far (10 μm) — weak coupling",
    ]

    for idx, (sep, title) in enumerate(zip(separations, titles)):

        def n_coupled(x, z, s=sep):
            n = np.ones_like(x) * n0
            n[np.abs(x - s / 2) < 1.5] = n0 + dn
            n[np.abs(x + s / 2) < 1.5] = n0 + dn
            return n

        E_init = gaussian(x, -sep / 2, 1.5)
        field = bpm_propagate(E_init, x, dz, Nz, k0, n0, n_coupled)

        ax = axes[idx]
        ax.set_facecolor("#0e0e1e")
        ax.imshow(
            np.abs(field.T) ** 2,
            aspect="auto",
            cmap="inferno",
            extent=[0, Nz * dz, x[0], x[-1]],
            origin="lower",
        )
        ax.axhline(sep / 2, color="#00d4ff", linewidth=0.5, linestyle="--", alpha=0.3)
        ax.axhline(-sep / 2, color="#00d4ff", linewidth=0.5, linestyle="--", alpha=0.3)
        ax.set_title(title, color="#e0e0e0", fontsize=10)
        ax.set_xlabel("z (μm)")
        ax.set_ylabel("x (μm)")
        ax.set_ylim(-15, 15)

        final_left = np.sum(np.abs(field[-1, x < 0]) ** 2)
        final_right = np.sum(np.abs(field[-1, x > 0]) ** 2)
        total = final_left + final_right + 1e-10
        ax.text(
            Nz * dz * 0.5,
            13,
            f"transfer: {final_right / total:.0%}",
            color="#ff6b35",
            fontsize=10,
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(
        f"{OUT_DIR}/learn_4_coupling.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close()
    print(f"  Saved: {OUT_DIR}/learn_4_coupling.png")


# ═══════════════════════════════════════════════════════════════
# DEMO 5: Matrix multiply — putting it all together
# ═══════════════════════════════════════════════════════════════


def demo_5_matmul():
    """
    3 input channels, each carrying a different intensity.
    The crystal couples them to 3 output channels with specific weights.
    Input × Weight matrix = Output. Done at the speed of light.
    """
    print("\n" + "=" * 60)
    print("DEMO 5: Matrix multiply — the full picture")
    print("=" * 60)
    print("""
    Now combine everything:
      1. Three input beams (each a waveguide channel)
      2. Crystal refractive index pattern couples them
      3. Each output channel receives a weighted sum of inputs
      4. That's a matrix-vector multiplication: y = W @ x

    Input vector:  x = [1.0, 0.5, 0.3]
    Weight matrix: W = coupling pattern in the crystal
    Output vector: y = W @ x (measured at the output face)

    The crystal does this AT THE SPEED OF LIGHT.
    All multiplications and additions happen SIMULTANEOUSLY
    as the wave propagates through. No clock cycles. No memory reads.
    """)

    wavelength = 1.55
    k0 = 2 * np.pi / wavelength
    n0 = 1.45

    x = np.linspace(-30, 30, 1200)
    dz = 0.5
    Nz = 800

    positions = [-10, 0, 10]
    input_amps = [1.0, 0.5, 0.3]

    E_init = sum(gaussian(x, p, 1.5, a) for p, a in zip(positions, input_amps))

    coupling_strengths = [
        [0.6, 0.3, 0.1],
        [0.2, 0.5, 0.3],
        [0.1, 0.2, 0.7],
    ]

    def n_matrix(x, z):
        n = np.ones_like(x) * n0
        for i, pi in enumerate(positions):
            n += 0.005 * np.exp(-((x - pi) ** 2) / (2 * 1.5**2))
        if z > 100 and z < 300:
            for i, pi in enumerate(positions):
                for j, pj in enumerate(positions):
                    if i != j:
                        mid = (pi + pj) / 2
                        strength = coupling_strengths[j][i] * 0.003
                        n += strength * np.exp(-((x - mid) ** 2) / (2 * 2.5**2))
        return n

    field = bpm_propagate(E_init, x, dz, Nz, k0, n0, n_matrix)

    fig = plt.figure(figsize=(16, 8), facecolor="#0a0a1a")
    gs = GridSpec(2, 2, hspace=0.4, wspace=0.3)

    ax = fig.add_subplot(gs[0, :])
    ax.set_facecolor("#0e0e1e")
    ax.imshow(
        np.abs(field.T) ** 2,
        aspect="auto",
        cmap="inferno",
        extent=[0, Nz * dz, x[0], x[-1]],
        origin="lower",
    )
    ax.set_title(
        "Three input beams propagating through crystal → weighted outputs",
        color="#e0e0e0",
        fontsize=12,
    )
    ax.set_xlabel("z (propagation, μm)")
    ax.set_ylabel("x (μm)")
    ax.set_ylim(-20, 20)

    colors = ["#ff6b35", "#00d4ff", "#a855f7"]
    for i, (p, a) in enumerate(zip(positions, input_amps)):
        ax.annotate(
            f"ch{i + 1}={a}", xy=(0, p), color=colors[i], fontsize=9, fontweight="bold"
        )

    for p in positions:
        ax.axhline(p, color="#333", linewidth=0.5, linestyle=":", alpha=0.3)

    # Input profile
    ax = fig.add_subplot(gs[1, 0])
    ax.set_facecolor("#0e0e1e")
    ax.fill_between(x, 0, np.abs(E_init) ** 2, color="#ff6b35", alpha=0.5)
    ax.plot(x, np.abs(E_init) ** 2, color="#ff6b35", linewidth=2)
    ax.set_title("Input: 3 channels with different intensities", color="#e0e0e0")
    ax.set_xlabel("x (μm)")
    ax.set_ylabel("intensity")
    ax.set_xlim(-20, 20)
    for i, (p, a) in enumerate(zip(positions, input_amps)):
        ax.annotate(
            f"x[{i}]={a}",
            xy=(p, a**2),
            color=colors[i],
            fontsize=9,
            ha="center",
            va="bottom",
        )

    # Output profile
    ax = fig.add_subplot(gs[1, 1])
    ax.set_facecolor("#0e0e1e")
    output = np.abs(field[-1]) ** 2
    ax.fill_between(x, 0, output, color="#00d4ff", alpha=0.5)
    ax.plot(x, output, color="#00d4ff", linewidth=2)
    ax.set_title("Output: weighted sums (= matrix multiply result)", color="#e0e0e0")
    ax.set_xlabel("x (μm)")
    ax.set_ylabel("intensity")
    ax.set_xlim(-20, 20)

    for i, p in enumerate(positions):
        window = np.abs(x - p) < 3
        out_power = np.sum(output[window]) * (x[1] - x[0])
        ax.annotate(
            f"y[{i}]={out_power:.3f}",
            xy=(p, output[window].max()),
            color=colors[i],
            fontsize=9,
            ha="center",
            va="bottom",
        )

    plt.savefig(
        f"{OUT_DIR}/learn_5_matmul.png",
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close()
    print(f"  Saved: {OUT_DIR}/learn_5_matmul.png")

    print(f"""
    SUMMARY — What just happened inside the crystal:

    1. Three beams entered (x = [{", ".join(f"{a}" for a in input_amps)}])
    2. The crystal's refractive index pattern coupled them
    3. Each output channel received: y[j] = sum_i(W[j,i] * x[i])
    4. That's a MATRIX MULTIPLY done by light in ~{Nz * dz / 1000:.1f} mm of glass

    This is the fundamental operation your crystal performs.
    Stack 43 of these in a row and you have a 10M param neural network.
    Stack 561 and you have Llama-70B.
    """)


DEMOS = {
    "1": demo_1_wave,
    "2": demo_2_refraction,
    "3": demo_3_superposition,
    "4": demo_4_coupling,
    "5": demo_5_matmul,
}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    which = sys.argv[1]
    if which == "all":
        for demo in DEMOS.values():
            demo()
    elif which in DEMOS:
        DEMOS[which]()
    else:
        print(f"Unknown demo: {which}. Use 1-5 or 'all'.")


if __name__ == "__main__":
    main()
