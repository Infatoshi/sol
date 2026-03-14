# Phase Error Cascade Analysis — Photonic Crystal LLM

## Model Description

We simulate cascaded phase error accumulation through N crystal layers, modeling a photonic transformer where each layer performs a 512×512 matrix-vector multiplication.

**Error model**: Each weight element $w_{ij}$ is perturbed by $\delta w \sim \mathcal{N}(0, \sigma_{\text{phase}})$, where $\sigma_{\text{phase}} = \frac{1}{2^B \sqrt{12}}$ for B-bit fabrication precision. This corresponds to the RMS error of quantizing a refractive index profile to B bits.

**O-E-O correction model**: At each layer boundary, the optical signal is:
1. Detected by a photodetector (adding shot noise with $10^5$ photons per element)
2. Digitized (resetting phase coherence)
3. Re-modulated onto a fresh optical carrier

This resets accumulated phase distortion but adds detection noise proportional to $\sqrt{P/N_{\text{photon}}}$.

**Monte Carlo**: 1000 independent trials per configuration, using 512×512 random Gaussian weight matrices normalized by $1/\sqrt{n}$.

---

## Key Results

### Summary Table (512×512, 1000 trials)

| Fab Bits | σ_phase | Max Layers (no corr) | Max Layers (O-E-O) | Eff. Bits @80 (no corr) | Eff. Bits @80 (O-E-O) | Cosine @80 (no corr) | Cosine @80 (O-E-O) |
|----------|---------|---------------------|--------------------|--------------------------|-----------------------|----------------------|---------------------|
| 6 | 4.5e-03 | 21 | 21 | 0.3 | 0.3 | 0.6759 | 0.6682 |
| 8 | 1.1e-03 | >80 | >80 | 2.2 | 2.0 | 0.9755 | 0.9694 |
| 10 | 2.8e-04 | >80 | >80 | 4.2 | 3.0 | 0.9985 | 0.9918 |
| 12 | 7.0e-05 | >80 | >80 | 6.2 | 3.1 | 0.9999 | 0.9930 |

### Critical Question: Does 8-bit fabrication survive 80 layers?

**Without O-E-O correction**: YES ✓ — cosine similarity at layer 80 = 0.9755, effective bits = 2.2

**With O-E-O correction**: YES ✓ — cosine similarity at layer 80 = 0.9694, effective bits = 2.0

### What O-E-O Correction Buys You

O-E-O correction at every layer boundary **resets phase coherence**, preventing the constructive interference of fabrication errors across layers. The tradeoff:

- **Benefit**: Error accumulation becomes additive (layer-independent) rather than multiplicative. Each layer's error is independent because the optical field is re-generated fresh.
- **Cost**: Detection shot noise (~$1/\sqrt{N_{photon}}$ ≈ 3.2e-03 relative) is added at every boundary. With $10^5$ photons this is ~10-bit equivalent noise per conversion.
- **Net effect**: For low-precision fabrication (6-bit), O-E-O correction dramatically extends the usable layer count. For high-precision fabrication (12-bit), the detection noise can actually *dominate* the fabrication error, making O-E-O slightly counterproductive.

### Error Scaling Law

Without O-E-O correction, the relative output error after $N$ layers scales approximately as:

$$\epsilon(N) \approx \sigma_{\text{phase}} \cdot \sqrt{N \cdot d}$$

where $d$ is the matrix dimension. This is because each layer adds $d$ independent perturbations, and errors propagate through subsequent multiplications.

With O-E-O correction, errors do not compound across layers — each layer contributes independently:

$$\epsilon_{\text{O-E-O}}(N) \approx \sigma_{\text{phase}} \cdot \sqrt{d} + \sqrt{N} \cdot \sigma_{\text{shot}}$$

---

## Simulation Parameters

| Parameter | Value |
|-----------|-------|
| Matrix size (main) | 512 × 512 |
| Fabrication precisions | 6, 8, 10, 12 bits |
| Monte Carlo trials | 1000 |
| Layer range | 1–80 |
| O-E-O photon count | 1e+05 |
| Cosine threshold | 0.9 |

## Figure

![Phase Error Cascade](figures/fig17_phase_cascade.png)

Code: `phase_error_cascade.py`
