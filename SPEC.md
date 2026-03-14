# Project: Stacked Static Fourier Optics Simulator

## Objective
Build a physically grounded simulator for a rigid, write-once optical cartridge that implements frozen dense linear layers using static modulation planes and Fourier propagation, then verify that a two-layer frozen network with electronic glue matches direct numerical inference in the ideal case and degrades in a measurable way under optical noise.

This is the next-step simulator for the surviving `POMMM / free-space Fourier-style` operator family, not a return to the falsified passive local-waveguide crystal path.

## Success Criteria
- [ ] A single optical layer reproduces `y = W x` for nonnegative dense matrices with negligible numerical error in the ideal simulation.
- [ ] A frozen two-layer network `x -> optical(W1) -> electronic ReLU -> optical(W2)` matches direct PyTorch/NumPy inference in the ideal simulation on a held-out batch.
- [ ] The simulator reports fidelity metrics that are useful for later scaling:
  - cosine similarity
  - max absolute error
  - mean absolute error
  - top-1 agreement
- [ ] The simulator can inject optical imperfections and quantify failure as a function of:
  - mask RMSE
  - phase noise
  - detector noise
- [ ] The simulator exports at least one visualization of the optical planes so the cartridge geometry is inspectable.
- [ ] The implementation is reusable for the next stage: a tiny frozen transformer block with optical dense layers and electronic nonlinear/control glue.

## Architecture

### Core Data Structures
The first implementation is intentionally small and concrete.

#### Logical tensors
- `x`: nonnegative input activation vector, shape `(n_in,)`
- `W`: nonnegative frozen dense weight matrix, shape `(n_out, n_in)`
- `h`: hidden activation vector after first optical layer and electronic `ReLU`, shape `(n_hidden,)`
- `y`: output/logit vector after second optical layer, shape `(n_out2,)`

#### Optical planes
- `fanout_field`: complex optical field before weight modulation, shape `(n_out, padded_cols)`
  - each row contains a copy of the input vector in the active columns
  - zeros occupy the padded columns
- `mask_plane`: complex transmission mask, shape `(n_out, padded_cols)`
  - active columns encode amplitude weights
  - inactive columns are zero
- `modulated_field`: `fanout_field * mask_plane`
- `fourier_plane`: row-wise Fourier transform of `modulated_field`
- `detector_amplitudes`: coherent readout taken from the DC column of `fourier_plane`, shape `(n_out,)`

#### Simulation parameters
- `pad_factor`: integer padding multiplier for the Fourier plane
- `mask_rmse`: normalized fabrication error applied to mask amplitudes
- `phase_sigma`: phase jitter in radians applied per active mask element
- `detector_noise`: additive readout noise applied after coherent extraction

### System Boundaries

#### In scope
- Frozen, nonnegative dense linear layers
- Static amplitude masks
- Fourier propagation represented with FFTs
- Coherent amplitude readout at the detector plane
- A two-layer frozen network with electronic `ReLU` between the optical layers
- Plane dumps / visualization for debugging and intuition
- Batch evaluation against direct numerical inference
- Signed weights on nonnegative activations via dual passive rails plus per-input gains

#### Interfaces
- Input: frozen weight matrices and nonnegative activation batches
- Output:
  - per-layer optical readouts
  - full-network logits
  - fidelity metrics
  - visualization artifact(s)

#### Out of scope
- Training in optics
- Softmax, sampling, LayerNorm, KV cache, or decode loop
- Full 2D metasurface or full Maxwell solver calibration
- Physical units for centimeter-scale packaging
- Claims about real throughput or manufacturability beyond simulation structure
- Arbitrary signed activations without additional input-side encoding

## Constraints & Tradeoffs

### Non-negotiable
- The simulator must preserve the surviving operator family:
  - spatial encoding
  - static modulation
  - Fourier-style summation
  - optical readout
- The ideal simulation must be compared directly against a conventional numerical baseline.
- The implementation must stay small enough to run locally with `uv run python`.
- The simulator must separate optical computation from electronic glue explicitly.

### Acceptable Tradeoffs
- Use a row-wise FFT / cylindrical-lens abstraction instead of a full 2D optical bench in the first version.
- Use coherent amplitude readout rather than intensity-only detection in the first version.
- Start with nonnegative operators first, then add signed weights through dual rails before any broader signed-activation scheme.
- Use small frozen networks first before any transformer block.

### Out of Scope
- Rehabilitating the passive local-waveguide crystal approach
- Reconfigurable SLM hardware
- End-to-end GPT-2 or Qwen decode in this task
- Precise fab tolerances, alignment budgets, or lens prescriptions
- Monolithic volumetric glass compilation in this task

## Implementation Strategy

### Optimization Parameters
Initial validation sizes for the first implementation:
- `n_in = 16`
- `n_hidden = 8`
- `n_out = 4`
- `pad_factor = 4`

These are validation dimensions, not manufacturing claims.

Physical packaging values are intentionally not specified here.
They remain:
- `TBD: needs benchmarking` for propagation distance mapping
- `TBD: needs benchmarking` for detector aperture size
- `TBD: needs benchmarking` for absolute phase stability requirements

### Preferred Patterns
- Keep the simulator in a new standalone script so it does not destabilize the archived passive-waveguide path.
- Reuse the existing repo convention of self-contained research scripts that:
  - train or load a tiny baseline if needed
  - run an optical simulation
  - print quantitative comparisons
  - save a plot artifact
- Keep one reusable optical layer primitive that can later back a tiny transformer-block simulator.
- Prefer deterministic seeds for verification.

### Anti-patterns
- Do not pretend intensity detection alone gives signed or even general linear readout.
- Do not mix optical and electronic steps implicitly.
- Do not claim “single crystal solved” from this simulator.
- Do not bury noise inside opaque helper code without reporting it in the output.
- Do not introduce heavyweight dependencies unless the current stack cannot support the simulation.

## Open Questions
- What is the best next signed extension beyond the implemented dual-rail weights:
  - arbitrary signed activations via input dual-rail
  - phase encoding
  - balanced coherent detection
- How much fidelity is lost when moving from row-wise FFT abstraction to a fuller 2D propagation model?
- What detector model is best for the next stage:
  - coherent amplitude readout
  - balanced detection
  - intensity-only readout with additional encoding tricks
- What physical substrate is most plausible after this simulator:
  - rigid mask/lens cartridge
  - monolithic volumetric diffractive glass
  - integrated photonic static package
- What optical error budget preserves useful transformer-block outputs once layers are stacked?

## Reference Examples

### Optical layer primitive
```text
input vector x
  -> fanout plane
  -> static amplitude/phase mask for W
  -> Fourier propagation (cylindrical lens / FFT)
  -> coherent detector at DC column
  -> output vector y
```

### Two-layer frozen network
```text
x
  -> optical layer W1
  -> electronic ReLU
  -> optical layer W2
  -> logits
```

### First concrete validation shape
```text
x        : (16,)
W1       : (8, 16)
h        : (8,)
W2       : (4, 8)
logits   : (4,)
```

### Exact ideal row-sum identity used by the simulator
For each output row `i`:
```text
fanout_field[i, j] = x[j]
mask_plane[i, j]   = W[i, j]
modulated[i, j]    = W[i, j] * x[j]
DC(fourier_plane[i]) = sum_j W[i, j] * x[j]
```

That identity is the core reason this operator family survives where local waveguide coupling failed.
