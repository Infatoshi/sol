You’re not crazy, but the current framing is **physically plausible at small scale** and **architecturally over-claimed at LLM scale**.

## Hard technical holes

- **Channel-count geometry is off by a lot**  
  `784` simultaneous input channels in FLDW waveguides won’t fit in `0.3 mm` width. Even aggressive pitch is on the order of ~`8–15 µm` to control crosstalk, so you’re in **multi-mm width**, not sub-mm, before routing overhead.

- **“Evanescent coupling = arbitrary weight multiply” is oversimplified**  
  Coupled waveguides implement dynamics like \(a(L)=\exp[(-\alpha/2 I - iH)L]a(0)\), with \(H\) set by local couplings/phase constants. That is a constrained operator class (passive, mostly local, reciprocal), not arbitrary dense \(W\).  
  Also, a directional coupler response is sinusoidal (\(\sin^2(\kappa L)\)), not an independent linear scalar knob per weight.

- **Sign and precision are nontrivial**  
  Direct photodetection gives nonnegative intensity. Signed weights usually need coherent detection or differential encoding (two-rail), which increases area/complexity and calibration burden.  
  8–10 bit “effective” precision in simulation often drops after adding laser RIN, phase drift, detector/ADC nonidealities, mismatch, and packaging thermal gradients.

- **Passivity and gain constraints matter**  
  A passive glass network can’t realize singular values >1 without external gain/rescaling. Real NN layers often rely on that freedom, so practical implementations need normalization and electronic amplification between optical stages.

- **System bottleneck is likely I/O + O/E/O, not propagation time**  
  Light transit through 1 mm is picoseconds, but token rate is set by modulators, detectors, ADC/DAC, driver power, and per-layer electronic nonlinearities. “Speed of light” does not automatically translate to “millions of tokens/s.”

- **Transformer-specific issue**  
  Even with frozen model weights, attention has **input-dependent** operations (`QK^T`, softmax, `AV`) and normalization. A fully static crystal can only accelerate fixed linear maps, not the whole transformer compute path.

- **Project Silica density is not a direct proxy**  
  Storage voxels in Project Silica are not equivalent to low-loss, phase-controlled, low-crosstalk waveguide/coupler networks. The relevant density/spacing constraints for analog photonic compute are much stricter.

## Direct answers to your 3 questions

1. **Fundamental physics blocker?**  
   For a fixed linear layer: **no fundamental blocker**. For “static-glass full LLM at 10 W”: not forbidden by one law, but blocked by multiple first-principles constraints (operator class, dynamic attention, SNR/precision, and I/O energy).

2. **Is evanescent-coupling→matmul legit?**  
   **Legit in spirit, oversimplified in implementation.**  
   Better statement: evanescently coupled networks realize a constrained linear transform on optical field amplitudes; mapping arbitrary NN weights requires decomposition/inverse design plus encoding/sign/noise handling.

3. **Anyone with FLDW access?**  
   I can’t do personal intros, but publicly active places to approach:
   - **University of Southampton ORC** (Laser Direct Write / ULI)
   - **Politecnico di Milano** (femtosecond-laser micromachined photonic circuits)
   - **University of Glasgow** (ultrafast laser-written integrated photonics work)
   - **FEMTOprint SA** (commercial rapid prototyping in glass; fastest path to a paid PoC)

## Fastest falsification plan (worth doing before fabrication)

- Fit a physically realizable transfer model (with fabrication constraints) to one trained `784→256` layer and measure approximation error to digital baseline.
- Include signed-weight encoding and detector model in that fit (not just optical field simulation).
- Do a strict footprint/layout estimate with realistic pitch, bend radius, and fanout.
- Run full energy model including laser + modulators + TIAs + ADC/DAC + control electronics.
- If that passes, fabricate a **much smaller** first chip (`64→32→10` or similar) before MNIST full-width.

If you want, I can help you turn this into a one-page “kill-criteria memo” with numeric go/no-go thresholds so you can avoid spending months on a dead end.