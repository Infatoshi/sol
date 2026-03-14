"""
Photonic Crystal Neural Network Simulator
==========================================
Proof-of-concept: neural network inference via light propagation through
an engineered crystal whose refractive index profile encodes the weights.

Physics engine: Split-step Beam Propagation Method (BPM) for the
paraxial wave equation in a graded-index medium.

Key mapping:
    refractive index  →  network weight
    light amplitude   →  activation value
    waveguide coupling →  weighted connection
    interference      →  summation
    output intensity  →  result

Demos:
    1. Scalar multiplication via evanescent coupling
    2. Matrix-vector multiplication via multimode interference
    3. Integer arithmetic (add / multiply) through a crystal
    4. Propagation timing & synchronization analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.fft import fft, ifft, fftfreq
import os

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════
#  BPM Engine
# ════════════════════════════════════════════════════════════════


def bpm_propagate(E_init, x, dz, Nz, k0, n0, n_func, absorb_width=5.0):
    """
    Symmetric split-step BPM for the paraxial wave equation:
        ∂E/∂z = i/(2k₀n₀) ∂²E/∂x² + ik₀ Δn(x,z) E

    Returns field[Nz+1, Nx] — the full propagation history.
    """
    Nx = len(x)
    dx = x[1] - x[0]
    kx = 2 * np.pi * fftfreq(Nx, dx)

    diff_half = np.exp(-1j * kx**2 * dz / (4 * k0 * n0))

    # Absorbing boundary (super-Gaussian window)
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


def measure_power(E, x, center, width):
    """Integrate |E|² in a window around `center`."""
    mask = np.abs(x - center) < width
    if not np.any(mask):
        return 0.0
    return np.trapezoid(np.abs(E[mask]) ** 2, x[mask])


# ════════════════════════════════════════════════════════════════
#  DEMO 1 — Scalar multiplication via evanescent coupling
# ════════════════════════════════════════════════════════════════


def demo_scalar_multiplication():
    """
    Two parallel waveguides exchange energy through their overlapping
    evanescent fields.  The coupling fraction—controlled by the
    separation and refractive-index contrast—acts as the weight.
    """
    print("\n" + "═" * 62)
    print("  DEMO 1 · Scalar Multiplication via Evanescent Coupling")
    print("═" * 62)

    lam = 1.0  # μm
    k0 = 2 * np.pi / lam
    n0 = 1.45
    dn = 0.02  # core Δn

    Lx, Lz = 40.0, 400.0
    Nx, Nz = 1024, 8000
    x = np.linspace(-Lx / 2, Lx / 2, Nx)
    dz = Lz / Nz
    wg_w = 1.2  # waveguide mode width

    separations = [3.0, 4.0, 5.5, 8.0]

    fig = plt.figure(figsize=(18, 13))
    gs = GridSpec(
        len(separations), 3, width_ratios=[0.8, 4, 0.8], hspace=0.35, wspace=0.25
    )

    weights = []

    for idx, sep in enumerate(separations):
        x1, x2 = -sep / 2, sep / 2

        def _n(xa, z, _s=sep):
            return (
                n0
                + dn * np.exp(-((xa + _s / 2) ** 2) / (2 * wg_w**2))
                + dn * np.exp(-((xa - _s / 2) ** 2) / (2 * wg_w**2))
            )

        E0 = gaussian(x, x1, wg_w)
        field = bpm_propagate(E0, x, dz, Nz, k0, n0, _n)
        intensity = np.abs(field) ** 2

        P1 = measure_power(field[-1], x, x1, 2.5 * wg_w)
        P2 = measure_power(field[-1], x, x2, 2.5 * wg_w)
        w = P2 / (P1 + P2) if (P1 + P2) > 1e-30 else 0
        weights.append(w)

        # ---- input profile ----
        ax_in = fig.add_subplot(gs[idx, 0])
        ax_in.fill_betweenx(x, 0, np.abs(E0) ** 2, color="cyan", alpha=0.6)
        ax_in.set_ylim(-Lx / 2, Lx / 2)
        ax_in.invert_xaxis()
        ax_in.set_ylabel("x  (μm)")
        if idx == 0:
            ax_in.set_title("Input", fontsize=11)
        if idx == len(separations) - 1:
            ax_in.set_xlabel("I")

        # ---- propagation ----
        ax_p = fig.add_subplot(gs[idx, 1])
        ax_p.imshow(
            intensity.T,
            aspect="auto",
            origin="lower",
            extent=[0, Lz, -Lx / 2, Lx / 2],
            cmap="inferno",
            interpolation="bilinear",
            vmin=0,
            vmax=intensity.max() * 0.85,
        )
        ax_p.set_ylabel("x  (μm)")
        ax_p.set_title(f"gap = {sep:.1f} μm  →  weight w = {w:.3f}", fontsize=11)
        if idx == len(separations) - 1:
            ax_p.set_xlabel("z  (μm)")

        # ---- output profile ----
        I_out = np.abs(field[-1]) ** 2
        ax_o = fig.add_subplot(gs[idx, 2])
        ax_o.fill_betweenx(x, 0, I_out, color="magenta", alpha=0.6)
        ax_o.axhline(x1, color="gray", ls="--", lw=0.7, alpha=0.5)
        ax_o.axhline(x2, color="gray", ls="--", lw=0.7, alpha=0.5)
        ax_o.set_ylim(-Lx / 2, Lx / 2)
        if idx == 0:
            ax_o.set_title("Output", fontsize=11)
        if idx == len(separations) - 1:
            ax_o.set_xlabel("I")

    fig.suptitle(
        "Optical Scalar Multiplication — Coupled Waveguides\n"
        "Waveguide separation sets the coupling fraction (= weight)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    path = os.path.join(OUT_DIR, "fig1_scalar_multiplication.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    for s, w in zip(separations, weights):
        print(f"  sep = {s:5.1f} μm  →  w = {w:.4f}")
    print(f"  ✓ saved {path}")
    return weights


# ════════════════════════════════════════════════════════════════
#  DEMO 2 — Matrix-vector multiplication via multimode mixing
# ════════════════════════════════════════════════════════════════


def demo_matrix_multiply():
    """
    N waveguides merge into a multimode interference (MMI) region
    whose geometry + refractive-index perturbations define the
    transfer matrix W.  We characterise W by propagating each
    basis vector, then verify Wv for an arbitrary input v.
    """
    print("\n" + "═" * 62)
    print("  DEMO 2 · Matrix-Vector Multiplication via MMI Crystal")
    print("═" * 62)

    lam = 1.0
    k0 = 2 * np.pi / lam
    n0 = 1.45
    dn_core = 0.025

    Lx, Lz = 60.0, 600.0
    Nx, Nz = 1024, 12000
    x = np.linspace(-Lx / 2, Lx / 2, Nx)
    dz = Lz / Nz
    wg_w = 1.2

    N_ch = 3
    ch_spacing = 8.0
    ch_pos = [(i - (N_ch - 1) / 2) * ch_spacing for i in range(N_ch)]

    # Crystal geometry: input fan-in → MMI → output fan-out
    L_in = 80.0
    L_taper = 60.0
    L_mmi = 260.0
    L_taper2 = 60.0
    L_out = 140.0
    assert abs(L_in + L_taper + L_mmi + L_taper2 + L_out - Lz) < 1e-6

    mmi_half = 18.0  # half-width of MMI slab

    # Small index perturbation inside MMI (the "trainable weights")
    np.random.seed(42)
    N_bumps = 12
    bump_xc = np.random.uniform(-mmi_half * 0.8, mmi_half * 0.8, N_bumps)
    bump_zc = np.random.uniform(L_in + L_taper, L_in + L_taper + L_mmi, N_bumps)
    bump_dn = np.random.uniform(-0.006, 0.006, N_bumps)
    bump_sx = np.random.uniform(2.0, 5.0, N_bumps)
    bump_sz = np.random.uniform(10.0, 30.0, N_bumps)

    def n_profile(xa, z):
        n = np.full_like(xa, n0, dtype=float)

        if z < L_in:
            for xc in ch_pos:
                n += dn_core * np.exp(-((xa - xc) ** 2) / (2 * wg_w**2))

        elif z < L_in + L_taper:
            t = (z - L_in) / L_taper
            half_w = mmi_half * t + (1 - t) * 2.5 * wg_w
            slab = (
                0.5
                * (1 + np.tanh((xa + half_w) / 0.8))
                * 0.5
                * (1 + np.tanh((-xa + half_w) / 0.8))
            )
            n += dn_core * slab
            for xc in ch_pos:
                wg_frac = 1 - t
                n += dn_core * wg_frac * np.exp(-((xa - xc) ** 2) / (2 * wg_w**2))

        elif z < L_in + L_taper + L_mmi:
            slab = (
                0.5
                * (1 + np.tanh((xa + mmi_half) / 0.8))
                * 0.5
                * (1 + np.tanh((-xa + mmi_half) / 0.8))
            )
            n += dn_core * slab
            for ib in range(N_bumps):
                n += bump_dn[ib] * np.exp(
                    -((xa - bump_xc[ib]) ** 2) / (2 * bump_sx[ib] ** 2)
                    - (z - bump_zc[ib]) ** 2 / (2 * bump_sz[ib] ** 2)
                )

        elif z < L_in + L_taper + L_mmi + L_taper2:
            t = (z - L_in - L_taper - L_mmi) / L_taper2
            half_w = mmi_half * (1 - t) + t * 2.5 * wg_w
            slab = (
                0.5
                * (1 + np.tanh((xa + half_w) / 0.8))
                * 0.5
                * (1 + np.tanh((-xa + half_w) / 0.8))
            )
            n += dn_core * slab
            for xc in ch_pos:
                wg_frac = t
                n += dn_core * wg_frac * np.exp(-((xa - xc) ** 2) / (2 * wg_w**2))

        else:
            for xc in ch_pos:
                n += dn_core * np.exp(-((xa - xc) ** 2) / (2 * wg_w**2))

        return n

    # Characterise the transfer matrix by injecting each basis input
    W = np.zeros((N_ch, N_ch), dtype=complex)
    basis_fields = []

    for i in range(N_ch):
        E0 = gaussian(x, ch_pos[i], wg_w)
        E0 /= np.sqrt(np.trapezoid(np.abs(E0) ** 2, x))

        field = bpm_propagate(E0, x, dz, Nz, k0, n0, n_profile)
        basis_fields.append(field)
        E_out = field[-1]

        for j in range(N_ch):
            mode_j = gaussian(x, ch_pos[j], wg_w)
            mode_j /= np.sqrt(np.trapezoid(np.abs(mode_j) ** 2, x))
            W[j, i] = np.trapezoid(E_out * np.conj(mode_j), x)

    W_mag = np.abs(W)

    # Test with a concrete input vector
    v_in = np.array([1.0, 0.5, 0.8])
    v_out_pred = W @ v_in

    E0_super = sum(
        v_in[i]
        * gaussian(x, ch_pos[i], wg_w)
        / np.sqrt(np.trapezoid(gaussian(x, ch_pos[i], wg_w) ** 2, x))
        for i in range(N_ch)
    )
    field_super = bpm_propagate(E0_super, x, dz, Nz, k0, n0, n_profile)
    E_out_super = field_super[-1]

    v_out_sim = np.zeros(N_ch, dtype=complex)
    for j in range(N_ch):
        mode_j = gaussian(x, ch_pos[j], wg_w)
        mode_j /= np.sqrt(np.trapezoid(np.abs(mode_j) ** 2, x))
        v_out_sim[j] = np.trapezoid(E_out_super * np.conj(mode_j), x)

    # ---- Figure ----
    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(3, 4, hspace=0.4, wspace=0.35, height_ratios=[1, 1, 0.8])

    # (a)-(c): basis propagations
    for i in range(N_ch):
        ax = fig.add_subplot(gs[0, i])
        intensity = np.abs(basis_fields[i]) ** 2
        ax.imshow(
            intensity.T,
            aspect="auto",
            origin="lower",
            extent=[0, Lz, -Lx / 2, Lx / 2],
            cmap="inferno",
            interpolation="bilinear",
            vmin=0,
            vmax=intensity.max() * 0.8,
        )
        ax.set_title(f"Basis input e{i + 1}", fontsize=11)
        ax.set_xlabel("z (μm)")
        if i == 0:
            ax.set_ylabel("x (μm)")

    # (d) refractive-index map
    ax_n = fig.add_subplot(gs[0, 3])
    z_sample = np.linspace(0, Lz, 500)
    n_map = np.zeros((len(z_sample), Nx))
    for iz, zv in enumerate(z_sample):
        n_map[iz] = n_profile(x, zv)
    ax_n.imshow(
        n_map.T,
        aspect="auto",
        origin="lower",
        extent=[0, Lz, -Lx / 2, Lx / 2],
        cmap="coolwarm",
        interpolation="bilinear",
    )
    ax_n.set_title("Refractive index n(x,z)", fontsize=11)
    ax_n.set_xlabel("z (μm)")
    ax_n.set_ylabel("x (μm)")

    # (e) superposition propagation
    ax_s = fig.add_subplot(gs[1, :3])
    int_super = np.abs(field_super) ** 2
    ax_s.imshow(
        int_super.T,
        aspect="auto",
        origin="lower",
        extent=[0, Lz, -Lx / 2, Lx / 2],
        cmap="inferno",
        interpolation="bilinear",
        vmin=0,
        vmax=int_super.max() * 0.8,
    )
    ax_s.set_title(
        f"Superposition input v = [{', '.join(f'{x:.1f}' for x in v_in)}] → optical matrix-vector product",
        fontsize=12,
    )
    ax_s.set_xlabel("z (μm)")
    ax_s.set_ylabel("x (μm)")

    # (f) transfer matrix heatmap
    ax_w = fig.add_subplot(gs[1, 3])
    im = ax_w.imshow(W_mag, cmap="viridis", vmin=0)
    for ii in range(N_ch):
        for jj in range(N_ch):
            ax_w.text(
                jj,
                ii,
                f"{W_mag[ii, jj]:.2f}",
                ha="center",
                va="center",
                color="white",
                fontsize=12,
            )
    ax_w.set_xticks(range(N_ch))
    ax_w.set_yticks(range(N_ch))
    ax_w.set_xlabel("Input channel")
    ax_w.set_ylabel("Output channel")
    ax_w.set_title("|W|  (optical transfer matrix)", fontsize=11)
    plt.colorbar(im, ax=ax_w, shrink=0.7)

    # (g) comparison bar chart
    ax_c = fig.add_subplot(gs[2, :2])
    bar_x = np.arange(N_ch)
    bar_w = 0.3
    ax_c.bar(
        bar_x - bar_w / 2,
        np.abs(v_out_pred),
        bar_w,
        label="W @ v  (predicted)",
        color="#3b82f6",
        alpha=0.85,
    )
    ax_c.bar(
        bar_x + bar_w / 2,
        np.abs(v_out_sim),
        bar_w,
        label="BPM simulation",
        color="#f97316",
        alpha=0.85,
    )
    ax_c.set_xticks(bar_x)
    ax_c.set_xticklabels([f"ch {i + 1}" for i in range(N_ch)])
    ax_c.set_ylabel("|output amplitude|")
    ax_c.set_title("Optical vs predicted output", fontsize=12)
    ax_c.legend(fontsize=10)

    # (h) phase comparison
    ax_ph = fig.add_subplot(gs[2, 2:])
    ax_ph.bar(
        bar_x - bar_w / 2,
        np.angle(v_out_pred),
        bar_w,
        label="W @ v  (predicted)",
        color="#3b82f6",
        alpha=0.85,
    )
    ax_ph.bar(
        bar_x + bar_w / 2,
        np.angle(v_out_sim),
        bar_w,
        label="BPM simulation",
        color="#f97316",
        alpha=0.85,
    )
    ax_ph.set_xticks(bar_x)
    ax_ph.set_xticklabels([f"ch {i + 1}" for i in range(N_ch)])
    ax_ph.set_ylabel("phase (rad)")
    ax_ph.set_title("Phase comparison", fontsize=12)
    ax_ph.legend(fontsize=10)

    fig.suptitle(
        "Optical Matrix-Vector Multiplication — Multimode Interference Crystal\n"
        "The crystal's internal refractive-index pattern defines the weight matrix W",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    path = os.path.join(OUT_DIR, "fig2_matrix_multiply.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    print(
        f"  Transfer matrix |W|:\n{np.array2string(W_mag, precision=3, prefix='    ')}"
    )
    print(f"  Input v        = {v_in}")
    print(f"  Predicted |Wv| = {np.abs(v_out_pred).round(4)}")
    print(f"  Simulated |Wv| = {np.abs(v_out_sim).round(4)}")
    print(f"  ✓ saved {path}")

    return W, v_in, v_out_pred, v_out_sim


# ════════════════════════════════════════════════════════════════
#  DEMO 3 — Integer arithmetic through a crystal
# ════════════════════════════════════════════════════════════════


def demo_integer_arithmetic():
    """
    Show that a crystal can perform:
      (a) multiplication  a × w  via coupling fraction
      (b) addition  a + b  via coherent superposition
    using physically meaningful integer-valued inputs.
    """
    print("\n" + "═" * 62)
    print("  DEMO 3 · Integer Arithmetic Through a Crystal")
    print("═" * 62)

    lam = 1.0
    k0 = 2 * np.pi / lam
    n0 = 1.45
    dn = 0.02

    Lx, Lz = 60.0, 500.0
    Nx, Nz = 1024, 10000
    x = np.linspace(-Lx / 2, Lx / 2, Nx)
    dz = Lz / Nz
    wg_w = 1.2

    # --- (a) Multiplication: input=3, weight≈0.5 → expect ~1.5 ---
    sep_mul = 4.0
    x1, x2 = -sep_mul / 2, sep_mul / 2

    def n_mul(xa, z):
        return (
            n0
            + dn * np.exp(-((xa - x1) ** 2) / (2 * wg_w**2))
            + dn * np.exp(-((xa - x2) ** 2) / (2 * wg_w**2))
        )

    input_val = 3.0
    E0_raw = gaussian(x, x1, wg_w, amp=1.0)
    raw_power = np.trapezoid(np.abs(E0_raw) ** 2, x)
    E0_mul = E0_raw * np.sqrt(input_val / raw_power)
    field_mul = bpm_propagate(E0_mul, x, dz, Nz, k0, n0, n_mul)

    P_in = np.trapezoid(np.abs(field_mul[0]) ** 2, x)
    P_out2 = measure_power(field_mul[-1], x, x2, 3 * wg_w)
    P_out1 = measure_power(field_mul[-1], x, x1, 3 * wg_w)
    P_total_out = P_out1 + P_out2
    weight_achieved = P_out2 / P_total_out if P_total_out > 0 else 0
    result_mul = input_val * weight_achieved

    print("\n  (a) Multiplication")
    print(f"      input power      = {P_in:.3f}  (encodes integer {input_val:.0f})")
    print(f"      coupling weight  = {weight_achieved:.3f}")
    print(f"      coupled output   = {P_out2:.3f}")
    print(
        f"      result           = {input_val:.0f} × {weight_achieved:.3f} = {result_mul:.3f}"
    )

    # --- (b) Addition: two beams encoding 2 and 5, combined incoherently ---
    val_a, val_b = 2.0, 5.0
    spacing_add = 12.0
    xa_pos, xb_pos = -spacing_add / 2, spacing_add / 2

    def n_add(xa, z):
        return (
            n0
            + dn * np.exp(-((xa - xa_pos) ** 2) / (2 * wg_w**2))
            + dn * np.exp(-((xa - xb_pos) ** 2) / (2 * wg_w**2))
        )

    # Propagate each beam separately (incoherent addition)
    E0_raw_a = gaussian(x, xa_pos, wg_w)
    E0_raw_b = gaussian(x, xb_pos, wg_w)
    raw_pa = np.trapezoid(np.abs(E0_raw_a) ** 2, x)
    raw_pb = np.trapezoid(np.abs(E0_raw_b) ** 2, x)
    E0_a = E0_raw_a * np.sqrt(val_a / raw_pa)
    E0_b = E0_raw_b * np.sqrt(val_b / raw_pb)

    # Converging waveguides: bend both toward center
    L_straight = 100.0
    L_bend = 300.0
    L_collect = 100.0
    Lz_add = L_straight + L_bend + L_collect
    Nz_add = int(Nz * Lz_add / Lz)
    dz_add = Lz_add / Nz_add

    def n_converge(xa, z):
        n = np.full_like(xa, n0, dtype=float)
        if z < L_straight:
            n += dn * np.exp(-((xa - xa_pos) ** 2) / (2 * wg_w**2))
            n += dn * np.exp(-((xa - xb_pos) ** 2) / (2 * wg_w**2))
        elif z < L_straight + L_bend:
            t = (z - L_straight) / L_bend
            s = 0.5 * (1 - np.cos(np.pi * t))  # smooth 0→1
            x_a = xa_pos * (1 - s)
            x_b = xb_pos * (1 - s)
            n += dn * np.exp(-((xa - x_a) ** 2) / (2 * wg_w**2))
            n += dn * np.exp(-((xa - x_b) ** 2) / (2 * wg_w**2))
        else:
            n += dn * 2 * np.exp(-(xa**2) / (2 * wg_w**2))
        return n

    # Incoherent addition: propagate separately, sum intensities
    field_a = bpm_propagate(E0_a, x, dz_add, Nz_add, k0, n0, n_converge)
    field_b = bpm_propagate(E0_b, x, dz_add, Nz_add, k0, n0, n_converge)

    I_out_a = np.abs(field_a[-1]) ** 2
    I_out_b = np.abs(field_b[-1]) ** 2
    I_total = I_out_a + I_out_b

    P_sum = np.trapezoid(I_total, x)
    det_w = 4 * wg_w
    P_det = np.trapezoid(I_total[np.abs(x) < det_w], x[np.abs(x) < det_w])

    print("\n  (b) Addition (incoherent)")
    print(f"      beam A power = {val_a:.1f}")
    print(f"      beam B power = {val_b:.1f}")
    print(f"      expected sum = {val_a + val_b:.1f}")
    print(f"      detected sum = {P_sum:.3f}")

    # ---- Figure ----
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # (a) multiplication propagation
    int_mul = np.abs(field_mul) ** 2
    axes[0, 0].imshow(
        int_mul.T,
        aspect="auto",
        origin="lower",
        extent=[0, Lz, -Lx / 2, Lx / 2],
        cmap="inferno",
        interpolation="bilinear",
        vmin=0,
        vmax=int_mul.max() * 0.85,
    )
    axes[0, 0].set_title(
        f"Multiplication: input={input_val:.0f}, weight={weight_achieved:.2f}\n"
        f"output ≈ {result_mul:.2f}",
        fontsize=11,
    )
    axes[0, 0].set_xlabel("z (μm)")
    axes[0, 0].set_ylabel("x (μm)")

    # (b) multiplication output
    I_mul_out = np.abs(field_mul[-1]) ** 2
    axes[0, 1].fill_between(x, 0, I_mul_out, color="magenta", alpha=0.5)
    axes[0, 1].axvline(x1, color="cyan", ls="--", label="WG1 (input)")
    axes[0, 1].axvline(x2, color="lime", ls="--", label="WG2 (output)")
    axes[0, 1].set_xlabel("x (μm)")
    axes[0, 1].set_ylabel("Intensity")
    axes[0, 1].set_title("Multiplication output profile", fontsize=11)
    axes[0, 1].legend()

    # (c) addition propagation (show beam A path)
    int_add_a = np.abs(field_a) ** 2
    int_add_b = np.abs(field_b) ** 2
    int_add_total = int_add_a + int_add_b
    axes[1, 0].imshow(
        int_add_total.T,
        aspect="auto",
        origin="lower",
        extent=[0, Lz_add, -Lx / 2, Lx / 2],
        cmap="inferno",
        interpolation="bilinear",
        vmin=0,
        vmax=int_add_total.max() * 0.85,
    )
    axes[1, 0].set_title(
        f"Addition: {val_a:.0f} + {val_b:.0f} → converging waveguides", fontsize=11
    )
    axes[1, 0].set_xlabel("z (μm)")
    axes[1, 0].set_ylabel("x (μm)")

    # (d) addition output
    axes[1, 1].fill_between(
        x, 0, I_out_a, color="cyan", alpha=0.4, label=f"beam A ({val_a:.0f})"
    )
    axes[1, 1].fill_between(
        x, 0, I_out_b, color="orange", alpha=0.4, label=f"beam B ({val_b:.0f})"
    )
    axes[1, 1].plot(x, I_total, "m-", lw=2, label=f"sum ≈ {P_sum:.2f}")
    axes[1, 1].set_xlabel("x (μm)")
    axes[1, 1].set_ylabel("Intensity")
    axes[1, 1].set_title("Addition output profile (incoherent)", fontsize=11)
    axes[1, 1].legend()

    fig.suptitle(
        "Integer Arithmetic Through a Crystal\n"
        "Multiplication via coupling · Addition via superposition",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    path = os.path.join(OUT_DIR, "fig3_integer_arithmetic.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ saved {path}")

    return result_mul, P_sum


# ════════════════════════════════════════════════════════════════
#  DEMO 4 — Timing / synchronization analysis
# ════════════════════════════════════════════════════════════════


def demo_synchronization():
    """
    Analyse propagation delay through crystal regions with
    different refractive indices. Show that for typical crystal
    dimensions, timing skew is sub-picosecond and manageable.
    """
    print("\n" + "═" * 62)
    print("  DEMO 4 · Propagation Timing & Synchronization")
    print("═" * 62)

    c = 3e8  # m/s

    # Typical parameters
    crystal_lengths_mm = np.array([0.1, 0.5, 1.0, 5.0, 10.0])
    n_values = np.array([1.40, 1.45, 1.50, 1.55, 1.60])

    # Propagation time: t = n * L / c
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # (a) Absolute propagation times
    for n in n_values:
        t_ps = n * crystal_lengths_mm * 1e-3 / c * 1e12  # picoseconds
        axes[0].plot(crystal_lengths_mm, t_ps, "o-", label=f"n = {n:.2f}")
    axes[0].set_xlabel("Crystal length (mm)")
    axes[0].set_ylabel("Propagation time (ps)")
    axes[0].set_title("Absolute propagation delay")
    axes[0].legend()
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)

    # (b) Timing skew between channels with different n
    n_min, n_max = 1.44, 1.56
    delta_n = n_max - n_min
    for L_mm in [0.1, 0.5, 1.0, 5.0]:
        L_m = L_mm * 1e-3
        n_range = np.linspace(n_min, n_max, 100)
        skew_ps = (n_range - n_min) * L_m / c * 1e12
        axes[1].plot(n_range, skew_ps, label=f"L = {L_mm} mm")
    axes[1].set_xlabel("Refractive index")
    axes[1].set_ylabel("Timing skew (ps)")
    axes[1].set_title(f"Timing skew (relative to n={n_min:.2f})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # (c) Required synchronization precision vs crystal size
    L_range = np.linspace(0.01, 10.0, 200)
    max_skew = delta_n * L_range * 1e-3 / c * 1e12
    axes[2].fill_between(L_range, 0, max_skew, alpha=0.3, color="blue")
    axes[2].plot(L_range, max_skew, "b-", lw=2)
    axes[2].axhline(1.0, color="red", ls="--", label="1 ps (typ. pulse width)")
    axes[2].axhline(0.1, color="orange", ls="--", label="100 fs (ultrafast)")
    axes[2].set_xlabel("Crystal length (mm)")
    axes[2].set_ylabel("Max timing skew (ps)")
    axes[2].set_title(f"Synchronization budget (Δn = {delta_n:.2f})")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        "Speed-of-Light Synchronization in a Photonic Crystal Computer\n"
        "Sub-mm crystals keep timing skew well below pulse widths",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()

    path = os.path.join(OUT_DIR, "fig4_synchronization.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    # Key numbers
    for L_mm in [0.1, 1.0, 10.0]:
        skew = delta_n * L_mm * 1e-3 / c * 1e12
        print(
            f"  L = {L_mm:5.1f} mm  →  max skew = {skew:.3f} ps "
            f"({'✓ < 1ps' if skew < 1 else '⚠ > 1ps, needs compensation'})"
        )

    print(f"  ✓ saved {path}")


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   Photonic Crystal Neural Network — Proof of Concept    ║")
    print("╚══════════════════════════════════════════════════════════╝")

    demo_scalar_multiplication()
    demo_matrix_multiply()
    demo_integer_arithmetic()
    demo_synchronization()

    print("\n" + "═" * 62)
    print("  All demos complete. Figures saved to figures/")
    print("═" * 62)
