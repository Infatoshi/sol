"""
Continuous volumetric glass inverse-design module for the 64x64 branch.

This is intentionally a new substrate branch:
  - continuous design region
  - bounded delta-n
  - minimum feature size via blur projection
  - smoothness penalties
  - coherent matched-filter readout
  - optimizer trajectory + dn snapshots
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import jax.numpy as jnp
import numpy as np
from jax import jit, lax, value_and_grad, vmap


@dataclass
class GlassDesignConfig:
    wavelength_um: float = 1.55
    n_background: float = 1.444
    delta_n_max: float = 1e-3
    pitch_um: float = 8.0
    input_mode_width_um: float = 2.0
    width_margin_um: float = 32.0
    depth_um: float = 1500.0
    guide_pad_um: float = 24.0
    min_feature_x_um: float = 2.0
    min_feature_z_um: float = 6.0
    px_per_um_x: float = 1.0
    px_per_um_z: float = 0.25
    tv_weight: float = 1e-4
    hf_weight: float = 1e-4
    basis_weight: float = 0.05
    cosine_weight: float = 0.1
    imag_weight: float = 0.01
    power_weight: float = 0.01


def gaussian(x: jnp.ndarray, x0: float, sigma: float) -> jnp.ndarray:
    return jnp.exp(-((x - x0) ** 2) / (2 * sigma**2))


def _odd_kernel_size(length_um: float, spacing_um: float) -> int:
    width = max(1, int(np.ceil(length_um / max(spacing_um, 1e-6))))
    return width if width % 2 == 1 else width + 1


def box_blur_2d(field: jnp.ndarray, kz: int, kx: int) -> jnp.ndarray:
    kernel = jnp.ones((kz, kx), dtype=field.dtype) / float(kz * kx)
    x = field[jnp.newaxis, jnp.newaxis, :, :]
    w = kernel[jnp.newaxis, jnp.newaxis, :, :]
    y = lax.conv_general_dilated(
        x,
        w,
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    )
    return y[0, 0]


def row_cosine(reference: jnp.ndarray, candidate: jnp.ndarray) -> jnp.ndarray:
    num = jnp.sum(reference * candidate, axis=-1)
    den = (
        jnp.linalg.norm(reference, axis=-1) * jnp.linalg.norm(candidate, axis=-1) + 1e-8
    )
    return num / den


def build_domain(n_in: int, n_out: int, config: GlassDesignConfig) -> dict:
    n_channels = max(n_in, n_out)
    width_um = n_channels * config.pitch_um + config.width_margin_um
    nx = int(np.ceil(width_um * config.px_per_um_x))
    nz = int(np.ceil(config.depth_um * config.px_per_um_z))
    nx = max(nx, 128)
    nz = max(nz, 128)
    dx = width_um / nx
    dz = config.depth_um / nz
    x = jnp.linspace(-width_um / 2, width_um / 2, nx)

    in_pos = jnp.array(
        [-(n_in - 1) / 2 * config.pitch_um + i * config.pitch_um for i in range(n_in)]
    )
    out_pos = jnp.array(
        [-(n_out - 1) / 2 * config.pitch_um + i * config.pitch_um for i in range(n_out)]
    )

    guide_pad_steps = int(config.guide_pad_um / dz)
    design_z_start = guide_pad_steps
    design_z_end = nz - guide_pad_steps

    n_base = jnp.ones((nz, nx), dtype=jnp.float32) * config.n_background
    guide_sigma = config.input_mode_width_um / 2
    for iz in range(design_z_start):
        for xc in in_pos:
            n_base = n_base.at[iz].add(
                config.delta_n_max * gaussian(x, float(xc), guide_sigma)
            )
    for iz in range(design_z_end, nz):
        for xc in out_pos:
            n_base = n_base.at[iz].add(
                config.delta_n_max * gaussian(x, float(xc), guide_sigma)
            )

    input_modes = jnp.stack(
        [gaussian(x, float(xc), guide_sigma) for xc in in_pos], axis=0
    )
    output_modes = jnp.stack(
        [gaussian(x, float(xc), guide_sigma) for xc in out_pos], axis=0
    )

    input_modes = input_modes / jnp.sqrt(
        jnp.sum(input_modes**2, axis=1, keepdims=True) * dx + 1e-8
    )
    output_modes = output_modes / jnp.sqrt(
        jnp.sum(output_modes**2, axis=1, keepdims=True) * dx + 1e-8
    )

    k0 = 2 * np.pi / config.wavelength_um
    kx = jnp.fft.fftfreq(nx, dx) * 2 * np.pi
    diff_half = jnp.exp(-1j * kx**2 * dz / (4 * k0 * config.n_background))

    absorb = jnp.ones(nx, dtype=jnp.float32)
    edge_width = 8.0
    for edge in [x[0], x[-1]]:
        absorb = absorb * (1 - jnp.exp(-((jnp.abs(x - edge) / edge_width) ** 6)))

    return {
        "n_in": n_in,
        "n_out": n_out,
        "width_um": width_um,
        "depth_um": config.depth_um,
        "nx": nx,
        "nz": nz,
        "dx": dx,
        "dz": dz,
        "x": x,
        "in_pos": in_pos,
        "out_pos": out_pos,
        "design_z_start": design_z_start,
        "design_z_end": design_z_end,
        "design_nz": design_z_end - design_z_start,
        "n_base": n_base,
        "input_modes": input_modes.astype(jnp.complex64),
        "output_modes": output_modes.astype(jnp.complex64),
        "diff_half": diff_half.astype(jnp.complex64),
        "absorb": absorb.astype(jnp.complex64),
    }


def project_design(
    raw: jnp.ndarray, domain: dict, config: GlassDesignConfig
) -> jnp.ndarray:
    kz = _odd_kernel_size(config.min_feature_z_um, domain["dz"])
    kx = _odd_kernel_size(config.min_feature_x_um, domain["dx"])
    blurred = box_blur_2d(raw, kz=kz, kx=kx)
    return jnp.tanh(blurred) * config.delta_n_max


def assemble_index_field(
    raw: jnp.ndarray, domain: dict, config: GlassDesignConfig
) -> jnp.ndarray:
    dn = project_design(raw, domain, config)
    return (
        domain["n_base"].at[domain["design_z_start"] : domain["design_z_end"]].add(dn)
    )


def forward_field(
    n_field: jnp.ndarray, e_init: jnp.ndarray, domain: dict, config: GlassDesignConfig
) -> jnp.ndarray:
    def step(e_field, iz):
        e_field = jnp.fft.ifft(jnp.fft.fft(e_field) * domain["diff_half"])
        e_field = e_field * jnp.exp(
            1j
            * (2 * jnp.pi / config.wavelength_um)
            * (n_field[iz] - config.n_background)
            * domain["dz"]
        )
        e_field = jnp.fft.ifft(jnp.fft.fft(e_field) * domain["diff_half"])
        e_field = e_field * domain["absorb"]
        return e_field, None

    out, _ = lax.scan(step, e_init.astype(jnp.complex64), jnp.arange(domain["nz"]))
    return out


def make_input_fields(inputs: jnp.ndarray, domain: dict) -> jnp.ndarray:
    return jnp.matmul(inputs, domain["input_modes"])


def matched_coefficients(e_out: jnp.ndarray, domain: dict) -> jnp.ndarray:
    return jnp.matmul(jnp.conj(domain["output_modes"]), e_out) * domain["dx"]


def capture_fraction(e_out: jnp.ndarray, domain: dict) -> jnp.ndarray:
    total_power = jnp.sum(jnp.abs(e_out) ** 2) * domain["dx"]
    windows = jnp.abs(domain["output_modes"]) ** 2
    captured = (
        jnp.sum(windows * (jnp.abs(e_out)[None, :] ** 2), axis=1).sum() * domain["dx"]
    )
    return captured / (total_power + 1e-8)


def operator_outputs(
    raw: jnp.ndarray, inputs: jnp.ndarray, domain: dict, config: GlassDesignConfig
) -> tuple[jnp.ndarray, jnp.ndarray]:
    n_field = assemble_index_field(raw, domain, config)
    init_fields = make_input_fields(inputs, domain)
    batched_forward = vmap(lambda e: forward_field(n_field, e, domain, config))
    e_out = batched_forward(init_fields)
    coeffs = vmap(lambda e: matched_coefficients(e, domain))(e_out)
    capture = vmap(lambda e: capture_fraction(e, domain))(e_out)
    return coeffs, capture


def compute_operator_matrix(
    raw: jnp.ndarray, domain: dict, config: GlassDesignConfig
) -> np.ndarray:
    basis = np.eye(domain["n_in"], dtype=np.float32)
    coeffs, _ = operator_outputs(raw, jnp.array(basis), domain, config)
    return np.array(jnp.real(coeffs).T, dtype=np.float32)


def fit_positive_operator(
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    val_inputs: np.ndarray,
    val_targets: np.ndarray,
    basis_inputs: np.ndarray,
    basis_targets: np.ndarray,
    output_dir: str,
    config: GlassDesignConfig,
    steps: int = 500,
    batch_size: int = 128,
    basis_batch_size: int = 16,
    lr: float = 1e-2,
    log_every: int = 25,
    snapshot_every: int = 100,
    seed: int = 0,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "snapshots"), exist_ok=True)

    train_inputs_np = train_inputs.astype(np.float32)
    train_targets_np = train_targets.astype(np.float32)
    val_inputs_np = val_inputs.astype(np.float32)
    val_targets_np = val_targets.astype(np.float32)
    basis_inputs_np = basis_inputs.astype(np.float32)
    basis_targets_np = basis_targets.astype(np.float32)

    domain = build_domain(train_inputs_np.shape[1], train_targets_np.shape[1], config)
    rng = np.random.RandomState(seed)

    train_inputs_j = jnp.array(train_inputs_np)
    train_targets_j = jnp.array(train_targets_np)
    basis_inputs_j = jnp.array(basis_inputs_np)
    basis_targets_j = jnp.array(basis_targets_np)

    def loss_fn(
        raw: jnp.ndarray, batch_idx: jnp.ndarray, basis_idx: jnp.ndarray
    ) -> jnp.ndarray:
        batch_inputs = train_inputs_j[batch_idx]
        batch_targets = train_targets_j[batch_idx]
        batch_basis_inputs = basis_inputs_j[basis_idx]
        batch_basis_targets = basis_targets_j[basis_idx]

        coeffs, capture = operator_outputs(raw, batch_inputs, domain, config)
        real_outputs = jnp.real(coeffs)
        imag_outputs = jnp.imag(coeffs)
        mse = jnp.mean((real_outputs - batch_targets) ** 2)
        cos_term = 1.0 - jnp.mean(row_cosine(batch_targets, real_outputs))
        imag_penalty = jnp.mean(imag_outputs**2)
        power_penalty = jnp.mean((1.0 - capture) ** 2)

        basis_coeffs, _ = operator_outputs(raw, batch_basis_inputs, domain, config)
        basis_real = jnp.real(basis_coeffs)
        basis_mse = jnp.mean((basis_real - batch_basis_targets) ** 2)

        dn = project_design(raw, domain, config)
        tv = jnp.mean(jnp.abs(jnp.diff(dn, axis=0))) + jnp.mean(
            jnp.abs(jnp.diff(dn, axis=1))
        )
        hf = jnp.mean(jnp.diff(raw, axis=0) ** 2) + jnp.mean(jnp.diff(raw, axis=1) ** 2)

        return (
            mse
            + config.cosine_weight * cos_term
            + config.basis_weight * basis_mse
            + config.imag_weight * imag_penalty
            + config.power_weight * power_penalty
            + config.tv_weight * tv
            + config.hf_weight * hf
        )

    loss_and_grad = jit(value_and_grad(loss_fn))
    raw = jnp.zeros((domain["design_nz"], domain["nx"]), dtype=jnp.float32)
    m = jnp.zeros_like(raw)
    v = jnp.zeros_like(raw)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    history = {
        "step": [],
        "loss": [],
        "val_cos": [],
        "val_basis_cos": [],
        "val_mae": [],
        "capture": [],
    }
    best_val_cos = -1.0
    best_raw = raw

    def evaluate(raw_eval: jnp.ndarray) -> dict[str, float]:
        val_coeffs, capture = operator_outputs(
            raw_eval, jnp.array(val_inputs_np), domain, config
        )
        val_real = np.array(jnp.real(val_coeffs))
        basis_coeffs, _ = operator_outputs(
            raw_eval, jnp.array(basis_inputs_np), domain, config
        )
        basis_real = np.array(jnp.real(basis_coeffs))

        val_cos = float(
            np.mean(
                np.sum(val_real * val_targets_np, axis=1)
                / (
                    np.linalg.norm(val_real, axis=1)
                    * np.linalg.norm(val_targets_np, axis=1)
                    + 1e-8
                )
            )
        )
        basis_cos = float(
            np.mean(
                np.sum(basis_real * basis_targets_np, axis=1)
                / (
                    np.linalg.norm(basis_real, axis=1)
                    * np.linalg.norm(basis_targets_np, axis=1)
                    + 1e-8
                )
            )
        )
        return {
            "val_cos": val_cos,
            "val_basis_cos": basis_cos,
            "val_mae": float(np.mean(np.abs(val_real - val_targets_np))),
            "capture": float(np.mean(np.array(capture))),
        }

    for step in range(steps):
        batch_idx = rng.choice(
            len(train_inputs_np),
            size=min(batch_size, len(train_inputs_np)),
            replace=False,
        )
        basis_idx = rng.choice(
            len(basis_inputs_np),
            size=min(basis_batch_size, len(basis_inputs_np)),
            replace=False,
        )
        loss, grads = loss_and_grad(raw, jnp.array(batch_idx), jnp.array(basis_idx))

        m = beta1 * m + (1 - beta1) * grads
        v = beta2 * v + (1 - beta2) * (grads**2)
        m_hat = m / (1 - beta1 ** (step + 1))
        v_hat = v / (1 - beta2 ** (step + 1))
        raw = raw - lr * m_hat / (jnp.sqrt(v_hat) + eps)

        if step % log_every == 0 or step == steps - 1:
            metrics = evaluate(raw)
            history["step"].append(step)
            history["loss"].append(float(loss))
            history["val_cos"].append(metrics["val_cos"])
            history["val_basis_cos"].append(metrics["val_basis_cos"])
            history["val_mae"].append(metrics["val_mae"])
            history["capture"].append(metrics["capture"])
            if metrics["val_cos"] > best_val_cos:
                best_val_cos = metrics["val_cos"]
                best_raw = raw
            print(
                f"step {step:>5d} | loss {float(loss):.6f} | val cos {metrics['val_cos']:.6f}"
                f" | basis cos {metrics['val_basis_cos']:.6f} | capture {metrics['capture']:.4f}"
            )

        if step % snapshot_every == 0 or step == steps - 1:
            dn_snapshot = np.array(
                project_design(raw, domain, config), dtype=np.float32
            )
            np.save(
                os.path.join(output_dir, "snapshots", f"dn_step_{step:05d}.npy"),
                dn_snapshot,
            )

    best_dn = np.array(project_design(best_raw, domain, config), dtype=np.float32)
    t_phys = compute_operator_matrix(best_raw, domain, config)
    final_metrics = evaluate(best_raw)

    np.savez(
        os.path.join(output_dir, "fit_artifact.npz"),
        best_raw=np.array(best_raw, dtype=np.float32),
        best_dn=best_dn,
        T_phys=t_phys,
        step=np.array(history["step"], dtype=np.int32),
        loss=np.array(history["loss"], dtype=np.float32),
        val_cos=np.array(history["val_cos"], dtype=np.float32),
        val_basis_cos=np.array(history["val_basis_cos"], dtype=np.float32),
        val_mae=np.array(history["val_mae"], dtype=np.float32),
        capture=np.array(history["capture"], dtype=np.float32),
    )
    with open(
        os.path.join(output_dir, "fit_summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "config": asdict(config),
                "domain": {
                    "nx": domain["nx"],
                    "nz": domain["nz"],
                    "dx": domain["dx"],
                    "dz": domain["dz"],
                    "width_um": domain["width_um"],
                    "depth_um": domain["depth_um"],
                },
                "best_val_cos": best_val_cos,
                "final_metrics": final_metrics,
            },
            handle,
            indent=2,
        )
    return {
        "output_dir": output_dir,
        "best_val_cos": best_val_cos,
        "final_metrics": final_metrics,
        "T_phys": t_phys,
        "best_dn": best_dn,
    }
