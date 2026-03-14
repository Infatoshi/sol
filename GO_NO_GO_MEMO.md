# Go / No-Go Memo

## Question
Can a frozen neural network trained normally in PyTorch be compiled into a **write-once passive waveguide crystal** and still behave like the original model closely enough to justify sending a design to a university photonics lab?

## Short Answer
**No-go for the current passive waveguide-coupling crystal formulation.**

**Go for the broader static-optical-inference thesis, but only with a pivot to a different operator family or substrate.**

## What Was Proven

### 1. Core optical arithmetic is real
- Small optical matrix-like transforms can be inverse-designed and verified numerically.
- Square operator inverse design works very well in the current BPM/JAX pipeline.
- Addition is natural in optics.

### 2. Signed weights and gain overflow can be compiled away
- Negative weights can be represented exactly with **dual-rail** decomposition:
  - `W = P - N`
- Passive energy constraints can be satisfied with **per-input gains**:
  - normalize crystal columns/rails to be physically passive
  - restore gain electronically before/after the crystal
- This arithmetic compile matches PyTorch exactly in floating point.

### 3. Static inference is still conceptually valid
- Reconfigurability is not required for frozen-model inference.
- The write-once idea still has a real density/power argument.

## What Was Falsified

### 1. Naive direct export of learned weights into one passive crystal
This fails badly.

- Tiny frozen classifier `16 -> 8 -> 4`
- PyTorch baseline: about `88–93%`
- Physics-derived passive crystal realization: about `20–44%`

This means the main issue is not noise. It is **representability of the learned operators**.

### 2. Current passive local waveguide/BPM substrate is too constrained
Even after:
- dual-rail sign handling
- gain normalization
- frozen inference only

the **physically realized rails** still diverge too much from the target matrices.

Typical rail cosine similarities were only around:
- `0.31–0.57`

That is not enough to preserve useful classifier behavior.

### 3. Tiny useful frozen classifiers do not survive
Sweeping tiny MLPs showed:
- trivial / weak classifiers survive
- useful classifiers collapse once realized in the current waveguide crystal formulation

## Root Cause
The bottleneck is now very clear:

> The current passive waveguide-coupling crystal parameterization does not naturally realize the operator family produced by standard learned neural network weights.

This is **not** primarily a training problem, quantization problem, detector problem, or thermal problem.

It is an **operator-family mismatch**.

## Decision

### No-Go
Do **not** send the current passive waveguide-crystal formulation for a useful frozen classifier to a lab yet.

### Go
Continue only if pivoting to a better-matched optical operator family:
- free-space / Fourier / POMMM-style optics
- more structured unitary / interferometric decompositions
- other photonic substrates whose native operators better match learned transforms

The strongest positive result so far is the **POMMM-style family**:
- ideal nonnegative POMMM preserved a tiny frozen classifier exactly
- moderate optical error (`~2%` normalized RMSE per layer) only caused a `~3%` accuracy drop
- this is dramatically better than the passive local waveguide crystal path

## Recommended Next Step
Pivot the repo and experiments toward:

1. **POMMM / free-space optical operator family**
   - already validated in Nature Photonics
   - directly supports large tensor ops better than local waveguide coupling

2. **Operator-aware model export**
   - constrain or factor the learned model into the substrate’s natural operator family

3. **Lab outreach only after one physically matched tiny PoC**
   - not just arithmetic compile
   - not just BPM on toy square matrices
   - one end-to-end small classifier that survives physical realization

## Practical Interpretation
The idea did **not** die.

What died is the simplified story:

> “Train a normal network, dump the weights into a passive local waveguide crystal, and expect it to work.”

The stronger version that still survives is:

> “Compile frozen inference into a static optical substrate whose native operator family matches the computation.”

That is still worth pursuing.
