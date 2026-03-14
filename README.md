# Photonic Crystal Neural Network Inference — Complete Reference

> **What this doc is:** A searchable reference for every concept, decision, number, and pushback encountered while exploring photonic crystal inference. Written so Elliot can ctrl+F any term and not repeat questions with physics experts.
>
> **What this doc is NOT:** A narrative, tutorial, or pitch deck.

---

## 1. The Core Idea

Static neural network weights are baked into a piece of glass (fused silica) as a spatially-varying refractive index profile using femtosecond laser direct writing. When coherent light propagates through this crystal, evanescent coupling between closely-spaced waveguides performs matrix-vector multiplication at the speed of light with zero dynamic power. The architecture is hybrid: matmuls happen in optics (photons, bosons — linear operations only), while every nonlinear operation (ReLU, softmax, layernorm, sampling) happens in electronics (electrons, fermions — the only particles that can do nonlinear logic). An O-E-O (optical-electrical-optical) boundary between crystal sections converts light to electrons, applies the nonlinearity on an FPGA/ASIC, and re-injects as light for the next crystal. The crystal is write-once and not reconfigurable — this is a feature for frozen-model inference, not a limitation.

---

## 2. The MNIST MLP Prototype Pipeline

A 784→256→10 MLP classifying 28×28 handwritten digits:

```
                    OPTICAL DOMAIN                    ELECTRONIC      OPTICAL DOMAIN
                                                       DOMAIN
  ┌─────────────────────────────────────────┐    ┌──────────────┐    ┌──────────────────┐
  │          CRYSTAL SECTION 1              │    │   O-E-O      │    │  CRYSTAL SECT 2  │
  │         784 → 256 matmul                │    │  BOUNDARY    │    │   256 → 10       │
  │                                         │    │              │    │    matmul         │
  │  784 input    ═══╗                      │    │              │    │                  │
  │  waveguides      ║  Evanescent coupling │    │ 256 photo-   │    │  256 re-injected │
  │  (from SLM)      ║  through Δn(x,y,z)  │    │ detectors    │    │  channels        │
  │                  ║  voxels encodes      │    │     │        │    │       │          │
  │  n₁ n₂ n₃...    ║  W₁ [784×256]        │    │     ▼        │    │       ▼          │
  │  │  │  │        ║                      │    │  FPGA/ASIC   │    │  Coupling via    │
  │  ▼  ▼  ▼        ║                      │    │  applies     │    │  W₂ [256×10]     │
  │  ~~~~~~~~~~~~    ║                      │    │  ReLU(x)     │    │                  │
  │  light bends     ╚══► 256 output       │    │     │        │    │       │          │
  │  toward higher        channels          │    │     ▼        │    │       ▼          │
  │  Δn regions                             │    │  256 modu-   │    │  10 output       │
  │                                         │    │  lators      │    │  waveguides      │
  └────────────────────────────────────┬────┘    │  re-inject   │    └──────┬───────────┘
                                       │         │  as light    │           │
                                       └────────►│              │──────────►│
                                                 └──────────────┘           ▼
                                                                    10 PHOTODETECTORS
                                                                    brightest = digit
```

**Physical dimensions (MNIST prototype):**

| Property | Value |
|----------|-------|
| Crystal depth (z, propagation) | ~1.5 mm total (two sections) |
| Crystal cross-section (x,y) | ~0.3 mm |
| Waveguide pitch | ~2 μm |
| Operating wavelength | 1550 nm |
| Propagation time | ~7 ps per section |
| Total inference time | ~15 ps optical + ~10 ns electronic |

**Input encoding:** A spatial light modulator (SLM) encodes pixel intensities as light amplitudes across 784 input waveguides (or 64 for the 8×8 downsampled version already built in simulation).

---

## 3. Physics Laws That Help Us

| Law | Equation | Plain English | How It Helps the Crystal |
|-----|----------|---------------|--------------------------|
| **Snell's Law** | n₁ sin θ₁ = n₂ sin θ₂ | Light bends toward regions of higher refractive index | Weights steer light: higher Δn = stronger coupling = larger weight value |
| **Superposition** | E_total = E₁ + E₂ | Electric fields of multiple waves add linearly | Addition is free — residual connections and accumulation cost zero energy |
| **Beer-Lambert Law** | I = I₀ exp(−αL) | Light intensity decays exponentially through absorbing material | Gives us exp() physically — useful for softmax via SOA gain medium |
| **Evanescent coupling** | κ ∝ exp(−d / d₀) | Light leaks between nearby waveguides; coupling strength decays exponentially with separation | This IS multiplication — waveguide separation encodes weight magnitude |
| **Paraxial wave equation** | ∂E/∂z = i/(2k₀n₀) · ∂²E/∂x² + i·k₀·Δn(x,z)·E | The BPM master equation governing how an optical field evolves as it propagates through a medium with varying refractive index | This is what the simulator solves. The Δn(x,z) term is where weights live |

---

## 4. Physics Laws That Work Against Us

| Constraint | Equation / Number | What It Means | Mitigation |
|------------|-------------------|---------------|------------|
| **Shot noise** | SNR = √N_photons | Photodetection is inherently noisy — you're counting discrete photons | Need ≥10⁵ photons/channel for 8-bit; 1 mW laser gives ~780,000 photons per 100 ps window |
| **Thermal drift** | dn/dT ≈ 10⁻⁵/°C (silica) | Temperature shifts refractive index, changing weights | ±10°C stability for 10-bit (easy); ±0.6°C for 14-bit (hard). Standard Peltier cooler suffices for 10-bit |
| **Pauli exclusion** | Fermions obey it, bosons don't | Photons (bosons) cannot do nonlinear operations alone — no ReLU, no exp(), no comparison, no logic. Every nonlinearity requires fermion (electron) interaction somewhere | Hybrid architecture: optical matmuls + electronic nonlinearities. This is fundamental, not engineering |
| **Phase error accumulation** | ε(N) ≈ σ_phase × √(N × d) | Fabrication errors compound across layers when light stays coherent | O-E-O conversion resets phase between layers, quarantining errors per-layer |
| **Crosstalk** | Adjacent channel leakage | Neighboring waveguides steal signal via evanescent tails | Need −25 dB isolation; standard photonic chips achieve −30 dB. Minimum pitch ≈ λ/n ≈ 1.07 μm |

---

## 5. Key Vocabulary

| Term | Definition |
|------|------------|
| **Refractive index (n)** | How much a material slows light. Higher n = slower light = shorter wavelength inside the material. Silica n ≈ 1.444 at 1550 nm. |
| **Δn (delta-n)** | The change in refractive index written by the laser. Each voxel's Δn encodes one weight value. Range: 10⁻⁴ to 10⁻² in silica. |
| **Waveguide** | A channel of slightly higher refractive index that confines light, like a fiber optic cable but written inside glass. |
| **Evanescent field** | The exponentially decaying tail of light that extends beyond a waveguide's boundary. When two waveguides are close, their evanescent fields overlap, causing energy transfer (coupling). This is how multiplication works. |
| **BPM (Beam Propagation Method)** | Numerical algorithm that simulates light propagation through a medium by stepping through the paraxial wave equation slice-by-slice along z. This is what `optical_crystal_sim.py` implements. |
| **FLDW (Femtosecond Laser Direct Writing)** | Fabrication technique: ultrafast laser pulses (< 100 fs) focused inside glass permanently modify the refractive index at the focus point. The only proven way to write arbitrary 3D Δn patterns in silica. |
| **SOA (Semiconductor Optical Amplifier)** | Active device where light intensity is amplified by stimulated emission in a semiconductor gain medium. Gain is exponential — g(I) = g₀·I — giving us the exp() function optically for softmax. |
| **O-E-O (Optical-Electrical-Optical)** | Conversion boundary: light → photodetector → electronics → modulator → light. Resets phase coherence. Each conversion adds ~4 ns latency. Required at every nonlinearity. |
| **SLM (Spatial Light Modulator)** | Device that encodes data onto a light beam by modulating amplitude/phase across a 2D pixel array. Used to encode the input vector (e.g., 784 pixel values for MNIST). |
| **Saturable absorber** | Material that absorbs light at low intensities but becomes transparent at high intensities. Behaves like ReLU: blocks weak (negative-mapped) signals, passes strong (positive-mapped) signals. ~0.4% error vs ideal ReLU. |
| **Coupling coefficient (κ)** | Rate of energy transfer between two coupled waveguides, measured in rad/m. Determined by waveguide separation and Δn contrast. κ sets the effective weight value. |
| **Mode confinement** | How tightly light is trapped inside a waveguide. Tighter confinement = smaller evanescent tail = less crosstalk but harder to couple intentionally. |
| **Phase coherence** | Light waves maintaining a stable phase relationship. Required for interference-based addition. O-E-O conversion destroys and resets it. |
| **Shot noise** | Fundamental noise from quantized nature of photons. When counting N photons, the uncertainty is √N. Sets minimum photon budget for desired bit precision. |
| **Crosstalk** | Unwanted signal leakage between adjacent channels via evanescent coupling. Measured in dB of isolation (−30 dB = 0.1% leakage). |
| **WTA (Winner-Take-All)** | Circuit/mechanism where the strongest signal suppresses all others. In optics: a laser array where modes compete for gain — only the strongest lases. Implements argmax for top-K routing. |
| **AGC (Automatic Gain Control)** | Feedback circuit that normalizes signal level. In the optical softmax design, AGC provides the division-by-sum normalization. |
| **Fused silica** | Ultra-pure glass (SiO₂). The best material for photonic weight crystals: lowest loss (0.07 dB/cm), excellent thermal stability (dn/dT = 10⁻⁵/K), 3D FLDW compatible, cheap (~$10/cm³). |
| **Borosilicate glass** | Glass with boron oxide (e.g., Pyrex). Alternative to fused silica — similar FLDW compatibility but slightly higher loss (~0.1 dB/cm). Easier to process. |
| **RMSNorm** | Normalization layer: x / RMS(x). Simpler than LayerNorm (no learned bias, no mean subtraction). Fewer ops to implement electronically in the hybrid pipeline. |
| **SwiGLU** | Activation function: SwiGLU(x) = (xW₁) ⊙ σ(xW₃) × W₂. Used in Llama/Qwen. Two of the three ops (W₁, W₃ matmuls) are optical; the gating σ and elementwise multiply are electronic. |
| **Unitary matrix** | A matrix U where U†U = I. Energy-conserving transformations in passive optics are unitary. General NN weights are NOT unitary — this is a key constraint. |
| **SVD (Singular Value Decomposition)** | Factorization W = UΣV* into two unitary matrices and a diagonal of singular values. Used to decompose arbitrary weights into optical-implementable components. |
| **Dual-rail encoding** | Using two physical channels (positive/negative) to represent one signed value. Required because photodetectors only measure positive intensity. |
| **Coupled-mode theory (CMT)** | Mathematical framework describing how light transfers between nearby waveguides. The coupling evolves as sin²(κL), not linearly. |
| **Inverse design / adjoint optimization** | Computational method that optimizes the full 3D Δn(x,y,z) profile to approximate a target transfer matrix. Required because you can't set individual couplings independently. |

---

## 6. Architecture Decisions Made

| Decision | Why |
|----------|-----|
| **Hybrid (optical matmuls + electronic glue)** | Photons are bosons. Bosons cannot do nonlinear operations — period. Every ReLU, exp, comparison, or conditional requires fermion interaction. Benjamin Spector's framing: "bosons for communication, fermions for computation." |
| **RMSNorm over LayerNorm** | Fewer electronic ops (no mean subtraction, no learned bias). The sum-of-squares reduction can use an optical combiner (merge all channels to one detector), requiring only electronic rsqrt + broadcast. |
| **Standard softmax possible optically** | SOA gain medium provides exp() physically. AGC feedback loop provides normalization. Not needed for Tier 1 prototype (electronic softmax is fine), but means full-optical pipeline is possible for Tier 2+. |
| **Flash linear attention considered** | Eliminates KV cache entirely — huge win for optical pipeline since KV cache must be electronic SRAM otherwise. Tradeoff: slightly lower quality on very long sequences. Decision: support both, let user choose. |
| **Write-once crystal (not reconfigurable)** | This is the core density advantage: 10,000× denser than MZI meshes (2 μm voxel vs 100 μm phase shifter), zero dynamic power. For inference serving with frozen models (the 99% use case), reconfigurability is unnecessary. Re-fab a new crystal when the model updates — write time for 70B is ~10 hrs, acceptable for months-long deployments. |
| **Byte-level tokenization (vocab=256)** | Avoids tokenizer complexity for the prototype. Every byte maps to one embedding vector. Larger vocab just means a larger embedding lookup crystal section. |
| **KV cache stays electronic (SRAM)** | KV cache is dynamic (grows with sequence length). Cannot be baked into a static crystal. Lives in SRAM on the ASIC. With flash linear attention, KV cache is eliminated entirely. |
| **Tier 1 prototype: pure silica + FPGA** | No SOAs, no doped glass, no exotic materials. Just: fused silica crystal (FLDW), standard photodetectors, FPGA for nonlinearities, standard modulators. Minimizes unknowns. |

---

## 7. The Numbers That Matter

### Crystal Dimensions

| Model | Parameters | Crystal Volume | Dimensions | Write Time (parallel FLDW) |
|-------|-----------|----------------|------------|----------------------------|
| MNIST MLP | 2,368 | negligible | 0.14 × 0.18 mm | 0.02 sec |
| ResNet-50 | 25M | 0.2 mm³ | ~6 mm per side | ~15 sec |
| GPT-2 | 1.5B | 12 mm³ | ~2.3 mm cube | ~12 min |
| Qwen-0.5B | 494M | 4 mm³ | ~1.6 mm cube | ~4 min |
| LLaMA-7B | 7B | 56 mm³ | ~3.8 mm cube | ~58 min |
| LLaMA-70B | 70B | 560 mm³ | ~8.2 mm cube | ~10 hr |
| GPT-3 | 175B | 1,400 mm³ | ~11.2 mm cube | ~24 hr |

A 10M parameter model: **3.7 cm long, 0.36 mm cross-section.** Propagation time: **~178 ps.**

### Precision vs Quality

| Crystal Config | Cosine Sim to FP32 | Perplexity (Qwen-0.5B) | Degradation |
|----------------|--------------------|-----------------------|-------------|
| 10-bit, 10⁶ photons | 0.999+ | 11.73 | −0.7% (better!) |
| 10-bit, 10⁵ photons | 0.976 | ~12 | ~+2% |
| 9-bit, 10⁵ photons | — | 12.51 | +5.9% |
| 8-bit, 10⁵ photons, 1°C drift | — | 14.01 | +18.6% |
| 6-bit, 10⁴ photons | — | 32.83 | +178% |
| 4-bit, 10³ photons | — | 373M | destroyed |

**Cliff is between 6-bit and 4-bit.** At 8-bit (achievable today), text generation is perfectly coherent.

### KL Divergence (Pipeline Comparison)

| Distribution Type | Typical KL Divergence |
|-------------------|-----------------------|
| Untrained (flat distributions) | 0.034 |
| Trained (peaked distributions) | 1.17 |

### Token Throughput (with Flash Linear Attention)

| Model | Tokens/sec | Latency/token |
|-------|-----------|---------------|
| Qwen-0.5B | ~71,000 | 14 μs |
| GPT-2 124M | ~5.3M | 0.19 μs |
| Qwen-0.6B | ~2.8M | 0.36 μs |
| LLaMA-70B | ~826K | 1.2 μs |

### Energy Comparison

| Platform | Energy per MAC |
|----------|---------------|
| H100 GPU (FP16) | ~450,000 fJ |
| Photonic crystal (10⁵ photons) | ~12.8 fJ |
| **Ratio** | **~35,000× less energy** |

### Datacenter Comparison

| Metric | 8× H100 GPU Rack | 8× Crystal Units |
|--------|-------------------|-------------------|
| Power | 5,600 W | 80 W |
| Throughput (70B model) | ~120 tok/s | ~480,000 tok/s |
| Ratio | 1× | 4,000× throughput, 1/70th power |

---

## 8. What's Built (Software)

### Core Simulation Pipeline

| File | What It Does | When to Use |
|------|-------------|-------------|
| `model.py` | PyTorch reference transformer with RMSNorm + SwiGLU (Llama/Qwen style). Supports standard softmax and flash linear attention. | Ground truth baseline for comparison against crystal sim |
| `crystal_sim.py` | Full photonic crystal + electronic ASIC simulator. Models shot noise, thermal drift, crosstalk, fabrication quantization, O-E-O conversion latency. Cycle-accurate timing. | Simulating what a real crystal would produce |
| `pipeline.py` | Runs same input through PyTorch and crystal sim side-by-side. Reports per-layer cosine similarity, KL divergence, timing breakdown, generated text comparison. | End-to-end validation: "does the crystal match PyTorch?" |
| `train.py` | Trains a ~10M param transformer on TinyShakespeare (byte-level, vocab=256), then runs crystal comparison. | Training a model to then test through the crystal simulator |
| `blueprint.py` | Takes trained weights → produces computational graph, 3D voxel map of Δn values, crystal layout visualization, and `fabrication_blueprint.json`. | Pre-fabrication: "what would we send to the fab?" |

### Physics & Learning

| File | What It Does | When to Use |
|------|-------------|-------------|
| `learn_physics.py` | 5 interactive BPM demos: (1) what is a wave, (2) refraction/bending, (3) superposition/addition, (4) evanescent coupling/multiplication, (5) matrix multiply. | Building physics intuition from scratch. Run `python learn_physics.py 1` through `5`. |
| `optical_crystal_sim.py` | Core BPM engine (`bpm_propagate`). Demos: scalar multiplication, matrix multiply, integer arithmetic through glass. | The foundational physics simulator everything else builds on |
| `relu_demo.py` | Optical ReLU via knife-edge (spatial aperture) and saturable absorber. 2-layer network with nonlinearity. | Understanding how nonlinearity works in optics |
| `transformer_ops.py` | Maps every transformer op (matmul, addition, subtraction, exp, sqrt, etc.) to an optical primitive. Feasibility table. | Reference for "can operation X be done optically?" |

### Analysis

| File | What It Does | When to Use |
|------|-------------|-------------|
| `hybrid_analysis.py` | FLOPs and latency breakdown: optical matmuls vs electronic glue. Scaling from 1B to 2T params. | Understanding where time is spent (answer: 99.8% in electronic glue) |
| `kv_cache_analysis.py` | Prefill/decode pipeline latency for Qwen-0.6B with electronic KV cache. | Analyzing the KV cache bottleneck |
| `physics_constraints.py` | Monte Carlo simulation (500 trials): shot noise, thermal drift, crosstalk, fab precision. Energy per MAC calculation. | Answering "are the physics constraints limiting?" (answer: no) |
| `phase_error_cascade.py` | Phase error accumulation across 1–80 layers. O-E-O reset analysis. Scaling law derivation. | Answering "does error blow up across layers?" |
| `photonic_inference.py` | End-to-end Qwen-0.5B inference with photonic noise injected into all 169 linear layers. Perplexity measurement. | The definitive "does a real LLM work through a crystal?" test |

### Visualization & Export

| File | What It Does | When to Use |
|------|-------------|-------------|
| `mnist_crystal_demo.py` | Trains 8×8 MNIST classifier, converts to crystal, runs BPM wave simulation with real handwritten digits. | The simplest possible end-to-end demo |
| `model_to_crystal.py` | CLI: takes any HuggingFace model (ResNet-18, GPT-2, Qwen, etc.) → extracts weights → exports crystal JSON. | Converting arbitrary models to crystal specifications |
| `crystal_viewer_3d.py` | PyVista/VTK 3D volume viewer with BPM wave propagation overlay. Interactive slicing. | Visualizing crystal structures in 3D |

### Generated Artifacts

| File | What It Is |
|------|-----------|
| `fabrication_blueprint.json` | Crystal fabrication spec output by `blueprint.py` — voxel-level Δn map, physical dimensions, layer assignments |
| `figures/` | 17+ figures (fig1–fig17): BPM propagation, ReLU demos, transformer ops, MNIST classification, phase cascade, crystal blueprints |

---

## 9. What's NOT Built Yet (Hardware Roadmap)

### Step 0: 4×4 Matrix Multiply

- **What:** 4×4 matmul in crystal. Prove light through carved glass gives correct output.
- **Why it's the right first step:** Minimal routing complexity, no sign or width issues at this scale (~40-60 μm wide). Validates the core physics before scaling.
- **What you need:**
  - Fused silica blank (~$20)
  - FLDW access (~$500/hr academic rate, seconds of laser time)
  - 4 input channels (fiber-coupled or SLM)
  - 4 photodetectors for output
- **Crystal size:** smaller than a grain of sand

### Step 0.5: 8×4 Matrix Multiply

- **What:** 8×4 non-square matmul in crystal.
- **Why it matters:** Tests non-square matrices, fan-in routing (8 inputs → 4 outputs), and validates coupling design beyond trivial symmetric case.

### Step 1: 64→32→10 Small Classifier

- **What:** First classification demo. Small enough to inverse-design; large enough to be meaningful.
- **Why it matters:** First neural network with O-E-O nonlinearity in crystal. Proves the optical-to-electrical-to-optical transition works.
- **Additional hardware:** FPGA, 32 photodetectors, 32 modulators

### Step 2: 784→256→10 MNIST MLP

- **What:** Full MNIST classification with one O-E-O boundary applying ReLU between crystal sections.
- **Why it matters:** The original target. Requires solving width/routing/sign issues first (see Section 13).
- **Crystal width:** ~6-12 mm (not 0.3 mm — see Section 13.1)
- **Additional hardware:** FPGA, 256 photodetectors, 256 modulators, dual-rail encoding for signed weights

### Step 3: Tiny Transformer

- **What:** 2–4 layer transformer with optical matmuls + electronic softmax/layernorm.
- **Why it matters:** Proves the architecture scales to the real target (LLMs).
- **What it requires:** Everything from Steps 0–2 plus KV cache SRAM and attention score computation on ASIC.

### The Bottleneck

Finding a photonics lab with FLDW access is the first real bottleneck. Target labs:
- MIT (photonics groups)
- University of Southampton (ORC — 5D storage, FLDW pioneers)
- Politecnico di Milano (Osellame group — photonic integrated circuits)
- Commercial services: FEMTOprint, Nanoscribe

---

## 10. Key Pushback Received (and Responses)

### Language and Claims

| Critique | Source | Response |
|----------|--------|----------|
| "Proven language overstates evidence" | Multiple AI reviewers | Fair. Should say "Simulated" or "Demonstrated in BPM" not "Proven." No physical crystal has been fabricated yet. |
| "Simulation ≠ proof" | General | Correct. The simulator solves real wave equations (paraxial BPM) with physically grounded noise models. It's strong evidence, not proof. Proof requires a physical crystal. |

### Engineering Concerns

| Critique | Source | Response |
|----------|--------|----------|
| "O-E-O power budget underestimated" | AI reviewers | Addressed by phase error analysis: O-E-O resets quarantine errors per-layer. Each conversion costs ~4 ns and ~100 fJ. At 80 layers = 320 ns + 8 pJ. Still negligible vs GPU. |
| "Write-once kills economics with model updates" | AI reviewers | 10 hr write time for 70B is acceptable for months-long deployments. Crystal cost ~$2000 for 100B. Compare: H100 costs $30K and burns $5K/month in electricity. |
| "Phase error accumulates across layers" | AI reviewers | O-E-O resets quarantine errors per layer. Without reset: ε(N) ≈ σ_phase × √(N×d). With reset: each layer independent + small shot noise floor. 8-bit fab survives 80 layers at cosine similarity 0.97. |
| "8-bit isn't enough for frontier models" | AI reviewers | Modern LLMs run at INT8 and INT4 in production (GPTQ, AWQ, GGUF). Lightmatter's Nature paper argues 4–8 bit suffices. Our sim showed coherent text at 8-bit crystal. |

### Fundamental Physics

| Critique | Source | Response |
|----------|--------|----------|
| "Bosons for communication, fermions for computation" | Benjamin Spector | **Confirms** the hybrid architecture. Photons carry data (linear ops). Electrons provide nonlinearity (ReLU, softmax, sampling). This is not a limitation we're working around — it's the design principle. |
| "Amdahl's law concern — electronic glue becomes the wall" | Prateek (friend) | Exactly right. Once matmuls are instant (~2 ns for 80 layers), electronic glue is 99.8% of latency. Addressed by: (1) optical softmax via SOA, (2) optical RMSNorm via combiner + MZI, (3) reducing electronic ops to just token sampling. Each piece moved to optics shrinks the wall. |

---

## 11. Conversation with Industry

### Companies in the Space (2025)

| Company | Approach | Stage | Key Metric |
|---------|----------|-------|------------|
| **Lightmatter** | Reconfigurable MZI meshes + photonic interconnect (Passage M1000) | Shipping product | $4.4B valuation, $400M raised |
| **Neurophos** | Metamaterial optical modulators, 1M elements/chip | Test chip | 300 TOPS/W demonstrated. Gates+Microsoft backed ($118M) |
| **Q.ANT** | Thin-film LiNbO₃ processor (LENA) | First commercial unit shipped | Delivered to Leibniz Supercomputing Centre |
| **Volantis** | VCSEL-based optical interconnects | Seed stage | Sam Altman, YC backed ($9M) |
| **Xanadu** | Photonic quantum computing (not classical AI) | Aurora quantum computer | Large funding, quantum focus |
| **iPronics** | SmartLight programmable photonic processor | Product | Reconfigurable |
| **Nobody** | Write-once 3D volumetric crystal (FLDW) | — | — |

**Total photonic AI investment as of 2025:** ~$8.9B across 23 companies.

### The Gap Nobody Fills

Everyone builds **reconfigurable** systems because it's the obvious GPU analogy. But reconfigurability costs:
- 10,000× in density (100 μm phase shifter vs 2 μm voxel)
- 20 mW dynamic power per weight
- Thermal crosstalk between adjacent phase shifters

For **inference serving** (99% of production AI compute), fixed weights are not a limitation — they're an advantage. Zero dynamic power, maximum density, fabricate a new crystal for each model version.

### Why NVIDIA Won't Do This

- Would cannibalize their GPU business (inference is the growth market)
- Would destroy the CUDA moat (crystals need no programming model)
- Only serves frozen-model inference, not training
- Doesn't fit their business model of selling reconfigurable hardware at high margins

### Microsoft Project Silica

- Proves FLDW at scale for data storage: 301 layers, 1.59 Gbit/mm³, 2M voxels/sec
- But: analog compute (continuous Δn for weights) is harder than digital storage (binary bits)
- Key gap: Silica team optimized for bit density, not Δn precision. Converting their platform from storage to compute is the opportunity.

---

## 12. Personal Notes & Study Plan

### Physics Study Order

1. What is a photon (quantized EM field excitation, boson)
2. Superposition (waves add, amplitudes sum)
3. Pauli exclusion (fermions can't share states → nonlinearity; bosons can share → linearity only)
4. How lasers work (stimulated emission, coherent light source)
5. Refractive index (speed of light in medium, Snell's law, waveguides)

Use `python learn_physics.py 1` through `5` — these demos were built specifically for this.

### Key Intuitions to Internalize

- The crystal for the prototype is **the size of a grain of rice**
- Light propagation through the crystal takes **picoseconds** — the electronic glue (softmax, layernorm) takes **microseconds** and dominates
- Software stack is mostly built; the gap is the **physical-to-digital interface** (SLM → crystal → photodetectors)
- Finding a photonics lab with FLDW access is the **first real bottleneck**
- The matmul-to-optics mapping is not exact (simplified MMI layout) — an **adjoint/inverse-design optimization** would give exact correspondence, but that's standard photonic design

### When Talking to Physics Experts

**Lead with:**
- "We want to encode trained neural network weights as a static refractive index profile in fused silica via FLDW"
- "Light propagation through the crystal performs the matrix-vector multiplication"
- "We handle nonlinearities electronically with O-E-O conversion between crystal sections"

**Don't say:**
- "We proved it works" (say "simulated" or "demonstrated in BPM")
- "The crystal does everything" (it only does linear ops — matmuls and addition)
- "This replaces GPUs" (it replaces GPU inference for frozen models; training still needs GPUs)

**Questions to ask them:**
1. Can you write arbitrary Δn profiles at 10-bit precision across a 5 mm cube?
2. What's your measured Δn repeatability voxel-to-voxel?
3. Can you verify the written index profile at 10⁵+ voxel scale?
4. What's the incremental scattering loss per index discontinuity?
5. Do you have experience with multimode interference (MMI) or evanescent coupling in FLDW waveguides?

---

## 13. Critical Corrections (from External Review)

> Corrections sourced from frontier model feedback (Codex/GPT-5.3, Gemini 3.1, Grok 4.20) and the POMMM paper (Nature Photonics, Jan 2026). None of these kill the concept — but they correct significant errors in earlier estimates and framing.

### 13.1 Width Estimate Was Wrong

- Original claim: 0.3mm cross-section for 784-channel MNIST crystal
- Correct: at realistic waveguide pitch (8-15 μm for controlled crosstalk), 784 channels need **6-12mm width**
- The 2 μm pitch used in earlier estimates causes massive mode overlap and uncontrolled coupling
- This doesn't kill the concept but the crystal is much wider than originally stated
- For a 4×4 proof of concept: ~40-60 μm wide — still tiny

### 13.2 "Evanescent Coupling = Weight" is Oversimplified

- Coupling between two waveguides follows sin²(κL), not a linear scalar
- In a dense array, all waveguides couple collectively — can't set individual w_ij independently
- The full array evolution is a **unitary matrix** U = exp(iHz), not arbitrary dense W
- A PyTorch weight matrix W is generally NOT unitary (has arbitrary singular values and signs)
- **Correct framing**: "An inverse-designed 3D refractive index profile implements an approximation of a target linear transform"
- Solutions: (1) Adjoint/inverse design of full Δn(x,y,z) profile, (2) SVD decomposition W=UΣV* with MZI mesh, (3) Retrain model aware of physical constraints
- Feasible for small matrices; scales poorly to 784×256 without advanced inverse design

### 13.3 The Sign Problem

- Photodetectors measure intensity |E|² — always positive
- Neural network weights are signed (positive and negative)
- Three solutions:
  - **Dual-rail encoding**: two waveguides per value (pos/neg paths), balanced detector subtracts. Doubles width.
  - **Coherent homodyne detection**: local oscillator per output channel extracts signed amplitude. Complex alignment.
  - **Non-negative weight training**: constrain weights ≥ 0 during training. The POMMM paper showed this works with ~1-3% accuracy drop.

### 13.4 Passivity Constrains Singular Values ≤ 1

- A passive crystal cannot amplify light — energy conservation
- If trained W has singular values > 1, the crystal physically can't implement it without gain
- Solution: normalize per layer + electronic rescaling at O-E-O boundary (natural fit for hybrid arch)

### 13.5 Start Smaller Than MNIST

- All three reviewers recommended starting at 4×4 or 8×4 matrix, not full 784
- Full MNIST (784 channels) introduces severe routing, crosstalk, and inverse design complexity
- Progression: 4×4 → 16×8 → 64→32→10 → full MNIST

### 13.6 POMMM Paper Validates Core Concept (Nature Photonics, Jan 2026)

- Zhang et al., "Direct tensor processing with coherent light", Nature Photonics 20, 102-108 (2026)
- Demonstrated full matrix-MATRIX multiplication (not just matrix-vector) in single coherent light propagation
- CNN and ViT inference on MNIST: 97.75% (CNN), 96.48% (ViT)
- Scales to [256, 9216] × [9216, 256] for U-Net style transfer
- Handles both non-negative constrained AND unconstrained real-valued weights
- Uses free-space optics (SLMs + lenses + Fourier transforms) rather than waveguide coupling
- Code: github.com/DecadeBin/POMMM
- Key insight: their approach avoids the evanescent coupling complexity entirely by using spatial Fourier transforms

### 13.6b C3 Paper Validates Scalable Depth (arXiv, Feb 2026)

- Sun et al., "Novel High-Scalability Architecture for Photonic Deep Learning", arXiv:2602.20910 (2026)
- Proves mathematically: **incoherent** optical NNs provably cannot scale (correlation collapses to 1, losing all discriminability)
- Only **coherent** amplitude processing (preserving phase) enables deep expressive networks
- Identifies the **contraction mapping** problem: lossy linear layers (singular values < 1) compress signal manifold. Power compensation alone can't fix this — need residual connections.
- Introduces the **C3 unit**: coherent nonlinearity + active loss compensation + native optical residual connectivity
- Results: 1,623-class Omniglot recognition at 77.92% accuracy. Non-residual architectures fail to converge (< 16%).
- Fabricated on standard 90nm SOI foundry process
- **Implication for our architecture**: Tier 1 (passive crystal + FPGA) is fine for prototype. For scaling beyond a few layers, need active coherent nonlinearity (C3-like) + optical residual paths between crystal sections.

### 13.7 Recommended Labs (Consensus Across All Reviewers)

| Lab | Location | Why |
|-----|----------|-----|
| Roberto Osellame / IFN-CNR | Politecnico di Milano, Italy | World leader in FLDW 3D photonic circuits. Appeared in ALL three reviews. |
| Alexander Szameit | University of Rostock, Germany | Large 3D FLDW waveguide arrays, topological photonics |
| FEMTOprint SA | Switzerland | Commercial FLDW rapid prototyping. Fastest path to paid PoC. |
| University of Alberta | Edmonton, Canada | Femtosecond laser capability, silicon photonics expertise |
| NRC Canada | Ottawa | Canadian Photonics Fabrication Centre |
| Optoscribe | UK | Commercial 3D glass waveguide prototyping service |
| LightFab | Germany | FLDW machines + foundry service |
| Ephos | — | FLDW for quantum photonic chips |

### 13.8 Updated "When Talking to Experts"

**Don't say anymore:**
- "Evanescent coupling fraction equals the weight value" (oversimplified — use "inverse-designed index profile")
- "0.3mm cross-section" (wrong — use "several mm for hundreds of channels")
- "We proved it works in simulation" (the BPM sims don't include sign encoding, unitarity constraints, or realistic fan-out loss)

**Do say:**
- "We're aware the transfer matrix is unitary and we need inverse design or SVD decomposition"
- "We plan to start with a 4×4 or 8×4 matrix as the first physical test"
- "We've seen the POMMM paper in Nature Photonics — their free-space approach validates the concept"

---

## 14. Latest Falsification Results (March 2026)

### 14.1 What Was Actually Tested

Three progressively stronger tests were run:

1. **Naive passive-waveguide physics transfer**
   - Train tiny frozen classifiers in PyTorch
   - Inverse-design the optical layers directly under the current passive waveguide/BPM parameterization
   - Extract the resulting physical transfer matrices
   - Run the classifier with those physics-derived operators

2. **Signed crystal compiler**
   - Compile signed weights into dual rails:
     - `W = P - N`
   - Normalize overflow with per-input gains so each passive rail is physically legal
   - Verify arithmetic exactness against PyTorch

3. **Compiled rails + physics realization**
   - Inverse-design the four passive rails (`L1+`, `L1-`, `L2+`, `L2-`)
   - Evaluate the full frozen classifier using the physics-derived rail transfer matrices

### 14.2 What Passed

- **Arithmetic compile passed exactly**
  - Tiny signed frozen classifier `16→8→4`
  - PyTorch accuracy: ~`93.3%`
  - Compiled arithmetic accuracy: ~`93.3%`
  - Agreement with PyTorch: `100%`
  - Layer exactness error: about `1e-7`

This means:
- negative weights can be handled with **dual-rail**
- passive overflow can be handled with **per-input gain normalization**
- the compiler itself is not the bottleneck

### 14.3 What Failed

#### A. Naive passive-waveguide realization of useful frozen classifiers

- Small useful classifiers collapse once realized under the current passive waveguide/BPM substrate
- Example tiny sweep:
  - `4×4 -> 8 -> 2`: PyTorch `95.6%` → physics `46.2%`
  - `4×4 -> 8 -> 4`: PyTorch `84.0%` → physics `18.3%`
  - `4×4 -> 16 -> 4`: PyTorch `87.6%` → physics `20.7%`

#### B. Compiled rails + physics still fails

For the signed compiled `16→8→4` classifier:

- PyTorch accuracy: `93.53%`
- Physics-compiled accuracy: `29.68%`
- Agreement: `29.44%`
- Accuracy gap: `63.84%`

Rail-level cosine similarities were only:
- `L1+`: ~`0.41`
- `L1-`: ~`0.36`
- `L2+`: ~`0.53`
- `L2-`: ~`0.57`

### 14.4 Interpretation

The main failure mode is now clearly identified:

> The current passive local waveguide-coupling crystal parameterization does not naturally realize the operator family produced by useful learned neural network weights.

This is **not primarily** a:
- noise problem
- quantization problem
- thermal problem
- detector problem
- sign problem
- gain-normalization problem

Those have largely been isolated or solved conceptually.

It is an **operator-family mismatch**.

### 14.5 Decision

#### No-Go
Do **not** send the current passive-waveguide crystal formulation for a useful frozen classifier to a lab yet.

#### Go
Continue only if pivoting to a better-matched substrate/operator family, especially:
- **POMMM / free-space Fourier optics**
- more structured interferometric / unitary decompositions
- other optical systems whose native transforms better match learned dense operators

### 14.5b Why POMMM / Free-Space Is Now the Lead Path

A tiny nonnegative frozen classifier was evaluated under a **POMMM-style operator family**:

- PyTorch baseline: about `88–89%`
- Ideal POMMM-style operator: **exact match** to PyTorch (`0%` gap, `100%` agreement)
- With normalized RMSE optical error:
  - `0.02` → only about `~3%` accuracy drop
  - `0.05` → about `~13%` drop
  - `0.10` → about `~29%` drop

This is dramatically better than the passive local waveguide crystal formulation.

**Meaning:** the broader static optical inference thesis is still alive, but the substrate/operator family matters a lot.

### 14.5c What "POMMM-style operator" means

For nonnegative `W` and `x`, a POMMM-style matrix-vector multiply is conceptually:

1. Encode `x` into a spatial optical field
2. Perform elementwise row-wise multiplication with `W` by amplitude modulation
3. Use a lens / Fourier transform to sum those products optically
4. Read out the row sums as `y = W x`

So the primitive is:

> **modulation + Fourier summation**

not:

> **local waveguide leakage approximating a dense learned operator**

That is why it is a much better fit for dense frozen inference.

### 14.5d Why GPT-2 Is Still the Right Next Scale Target

The tiny classifier work is not the end goal. It is only the operator-family filter.

The real target is still:

> **frozen greedy decode for a GPT-2-class transformer under a static optical operator family**

Why GPT-2 remains the right next target:
- it has the full transformer structure
- it is small enough to simulate blockwise
- it still exercises the real deployment problem:
  - embeddings
  - projection layers
  - MLP blocks
  - residuals
  - autoregressive decoding

So the roadmap after the tiny POMMM-style validation is:

1. frozen tiny transformer block in the POMMM/free-space family
2. frozen multi-block tiny decode loop
3. frozen GPT-2 blockwise comparison
4. full greedy decode agreement and throughput estimation

### 14.6 What Still Survives

- Static write-once optical inference is still conceptually viable
- Reconfigurability is still unnecessary for frozen inference
- The signed/passive compiler is still valuable
- The high-level insight survives:
  - **compile frozen inference into a static optical substrate whose native operator family matches the computation**

What died is the simplified version:

> “Train a normal network, dump the weights into a passive local waveguide crystal, and expect it to work.”

### 14.7 New Primary Files

- `GO_NO_GO_MEMO.md` — concise decision memo
- `POMMM_PIVOT.md` — next-step pivot plan
- `GPT2_SCALING_ROADMAP.md` — path from tiny validated operators to frozen GPT-2 decode
- `compiled_signed_crystal.json` — arithmetic compile artifact
- `lab_package_signed_tiny_classifier.json` — signed compiled lab package artifact
- `figures/signed_crystal_compile.png`
- `figures/compiled_rails_physics.png`
- `figures/sweep_tiny_mlps.png`
- `figures/operator_family_sweep.png`
- `figures/pommm_tiny_classifier.png`
- `figures/pommm_fft_sim.png`

---

## Appendix A: Key Equations Quick Reference

| Equation | What It Is | Where Used |
|----------|-----------|------------|
| n₁ sin θ₁ = n₂ sin θ₂ | Snell's law | Weight steering |
| E_total = Σ Eᵢ | Superposition | Free addition |
| I = I₀ exp(−αL) | Beer-Lambert | Optical exp() for softmax |
| κ ∝ exp(−d/d₀) | Evanescent coupling | Weight multiplication |
| ∂E/∂z = i/(2k₀n₀)·∂²E/∂x² + ik₀Δn·E | Paraxial wave / BPM | Crystal simulation engine |
| ε(N) ≈ σ_phase·√(N·d) | Phase error scaling (no O-E-O) | Layer budget planning |
| ε_OEO(N) ≈ σ_phase·√d + √N·σ_shot | Phase error scaling (with O-E-O) | Layer budget with resets |
| SNR = √N_photons | Shot noise limit | Photon budget calculation |
| dn/dT ≈ 10⁻⁵/K | Silica thermal drift | Temperature stability requirements |
| max voxels ≈ V / (λ/2n)³ | Diffraction-limited density | Fundamental capacity ceiling |

## Appendix B: Material Comparison at 1550 nm

| Material | n | Loss (dB/cm) | Δn achievable | 3D writable? | dn/dT (/K) | Temp stability for 10-bit |
|----------|---|-------------|---------------|-------------|-----------|--------------------------|
| Fused silica | 1.444 | 0.07 | 10⁻⁴ to 10⁻² | Yes (FLDW) | 1.0×10⁻⁵ | ±10°C |
| Silicon | 3.48 | 0.1 | N/A (etched) | No (2D only) | 1.8×10⁻⁴ | ±0.56°C |
| Si₃N₄ | 2.0 | 0.0177 | N/A (etched) | No (2D only) | 2.5×10⁻⁵ | ±4°C |
| LiNbO₃ | 2.21 | 0.03 | Up to 0.165 | Partial (2.5D) | 3.9×10⁻⁵ | ±2.6°C |
| Borosilicate | ~1.50 | ~0.1 | 10⁻⁴ to 10⁻² | Yes (FLDW) | ~1.0×10⁻⁵ | ±10°C |
| Photopolymer | 1.5–1.6 | 1–10 | > 0.3 (SCRIBE) | Yes (2PP) | ~10⁻⁴ | ±1°C |

**Winner: fused silica.** Lowest loss of any 3D-writable material, excellent thermal stability, cheap, permanent.

## Appendix C: Every Transformer Op → Optical Primitive

| Operation | Optical Mechanism | Status |
|-----------|------------------|--------|
| Matmul (QKV, FFN, LM head) | Crystal refractive index coupling | Simulated |
| Addition (residual) | Beam superposition | Simulated |
| Subtraction (layernorm) | Balanced MZI, π-phase shift | Simulated |
| Multiplication (scaling) | MZI / evanescent coupler | Simulated |
| ReLU / activation | Saturable absorber | Simulated |
| Exponentiation (softmax) | SOA gain | Feasible |
| Division (softmax norm) | AGC feedback | Feasible |
| Square root (layernorm) | Optical parametric amplification | Feasible |
| Top-K (MoE routing) | Winner-take-all laser array | Feasible |
| Softmax (combined) | SOA array + shared gain medium | Feasible |
| LayerNorm (combined) | Combiner + MZI + SHG + OPA + AGC | Feasible |
| Embedding lookup | Holographic memory / electronic | Hard |
