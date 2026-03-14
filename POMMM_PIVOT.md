# POMMM / Free-Space Pivot

## Why Pivot
The current passive local waveguide-crystal formulation fails on useful frozen classifiers because the operator family is too constrained.

The most promising next substrate is **POMMM / free-space Fourier optics**, because:
- it already has strong external validation
- it naturally implements dense tensor operations
- it avoids much of the local-coupling representability problem
- it is closer to the existing Nature Photonics state of the art

## New Working Hypothesis
Frozen-model inference may still be served statically in optics, but the right primitive is likely:
- amplitude / phase masks
- Fourier transforms
- spatial multiplexing
- possibly wavelength multiplexing

not a passive local waveguide crystal with direct dense-weight embedding.

## What "POMMM-style operator" means

For a matrix-vector multiply `y = W x` with nonnegative `W` and `x`:

1. **Input encoding**
   - encode `x` as optical amplitudes or intensities across spatial positions

2. **Hadamard product stage**
   - optically multiply each row of `W` against the input vector `x`
   - physically this is done by amplitude modulation of the optical field

3. **Optical summation stage**
   - a lens / Fourier transform integrates the rowwise products
   - that produces the row sums, which are exactly the output entries `y_i`

So the primitive is not “local waveguides leak into each other until a dense matrix appears”.
It is closer to:

> **encode values spatially, modulate them, then let Fourier optics perform the summation in parallel**

This is much more naturally matched to dense matrix/tensor operations than the passive local coupling formulation.

In short:
- **waveguide crystal path**: local coupling tries to approximate dense learned operators
- **POMMM path**: dense optical tensor operator is built directly from modulation + Fourier propagation

## Immediate Next Experiments

### 1. Reproduce a tiny POMMM-style operator
- two small matrices
- free-space / FFT-style simulation
- compare to PyTorch

### 2. Non-negative tiny classifier under POMMM assumptions
- train a small classifier with non-negative constraints
- simulate with FFT/Fourier optics style operator
- compare full test-set divergence to PyTorch

Status:
- done for a tiny nonnegative classifier
- ideal POMMM-style operator preserved PyTorch exactly
- with `~2%` normalized RMSE noise, accuracy dropped only `~3%`

### 3. Signed classifier with explicit phase/differential encoding
- add sign support in the free-space domain
- verify whether this preserves useful accuracy better than local waveguide rails

## Acceptance Criteria
Before more serious investment, one of these must happen:

1. A tiny frozen classifier survives physical simulation with:
   - accuracy gap < 5%
   - agreement with PyTorch > 95%

2. A small physically realizable operator family is shown to compose usefully across layers.

If neither happens, the static-optics thesis likely needs a more radical reformulation.
