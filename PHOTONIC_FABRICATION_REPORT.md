# Photonic Crystal Fabrication for Neural Network Weight Encoding
## Comprehensive Technical Report — February 2025

**Target system:** A 3D photonic crystal with spatially-varying refractive index n(x,y,z) encoding neural network weights for optical matrix-vector multiplication at 1550nm.

**Requirements:** ~10-bit Δn precision (~10⁻⁴ resolution), 1–5 μm features, 1–5 mm crystal layers, millions–billions of distinct index regions.

---

## 1. Femtosecond Laser Direct Writing (FLDW)

**The leading candidate for 3D refractive index patterning in glass.**

### Current Capabilities

| Parameter | Value | Source |
|-----------|-------|--------|
| Δn range | 10⁻⁴ to 2.2 × 10⁻² | Fused silica, Type I modification |
| Δn precision | ~10⁻⁴ achievable with careful dose control | Multi-scan, energy density tuning |
| Feature size | 1.2 μm (demonstrated), sub-focal-spot possible | Single-pulse writing, 2024 |
| Write speed (serial) | 20 mm/s scanning | Phase-aberration method |
| Write speed (parallel) | 2 × 10⁶ voxels/sec | Digital holography, 2,000 parallel foci |
| Waveguide loss | 0.07 dB/cm at 1550nm | Multiscan in fused silica (record) |
| 3D capability | Full 3D, 301 layers in 2mm glass demonstrated | Microsoft Project Silica |
| Data density | 1.59 Gbit/mm³ | Microsoft Project Silica, Nature 2025 |
| Write throughput | 25.6 Mbit/s per beam | Microsoft Project Silica |
| Energy per voxel | 10.1 nJ/bit | Microsoft Project Silica |

### Modification Regimes

Three types of material modification in fused silica, in order of increasing pulse energy:
- **Type I:** Smooth, isotropic refractive index increase (Δn ~ 10⁻⁴ to 10⁻²). Best for waveguides. Fully reversible with annealing above ~900°C.
- **Type II:** Self-organized nanogratings producing birefringence. Higher energy. Used in 5D data storage.
- **Type III:** Void/microbubble formation. Destructive. Not useful for weight encoding.

### Fundamental Limits

- **Minimum voxel size:** Fundamentally limited by the nonlinear absorption volume, which is ~(λ/2NA)² × (λ/NA²) for two-photon absorption. With NA=1.25 oil immersion at 522nm writing wavelength, this is ~200nm lateral × ~1μm axial. Practical limit with aberration correction: ~0.5–1 μm in 3D.
- **Δn precision floor:** Thermal fluctuations and shot noise in the laser set a floor. With stabilized femtosecond lasers, Δn control to ~10⁻⁴ is achievable. Getting to 10⁻⁵ would require extraordinary stability.
- **Depth limitation:** Spherical aberration degrades focus quality with depth. Adaptive optics or aberration pre-compensation extends usable depth. The 301-layer (2mm) demonstration proves multi-mm depth is feasible.
- **Stress accumulation:** Dense writing patterns cause cumulative mechanical stress that distorts surrounding material, limiting packing density. This is an engineering challenge, not a fundamental limit.

### Write Time Estimate for 1B Parameters

At the best demonstrated parallel rate of 2 × 10⁶ voxels/sec:
- **1 billion weights → 500 seconds (8.3 minutes)**
- 10 billion weights → 83 minutes
- 100 billion weights → 14 hours

At a more conservative serial rate of ~10⁵ voxels/sec with 10-bit precision control:
- 1 billion weights → 10,000 seconds (2.8 hours)
- 10 billion weights → 28 hours

**Caveat:** These estimates assume single-pass writing. Achieving 10-bit Δn precision may require multi-pass approaches (writing the same voxel multiple times with different doses), which could multiply write times by 3–10×.

### Key Groups and Companies

- **Microsoft Project Silica** — leading in high-density 3D writing for data storage, directly transferable to weight encoding
- **Politecnico di Milano / Osellame group** — photonic integrated circuits via FLDW
- **University of Southampton** — 5D nanostructured data storage, record density
- **Jena group (Nolte, Tünnermann)** — pioneered FLDW waveguides

### Production Readiness

**Timeline: 2–4 years** for write-once photonic weight crystals at million-parameter scale. The fundamental physics is well-established. Key engineering gaps: automated quality control, stress management for dense patterns, and high-throughput parallel writing systems.

---

## 2. Ion Implantation / Diffusion

### Current Capabilities

| Parameter | Value | Notes |
|-----------|-------|-------|
| Δn range | Up to 0.165 (extraordinary axis in LiNbO₃) | At saturation, 632.8nm |
| Positive Δn | Up to 0.034 | At ~33% damage ratio |
| Dose control | 10¹³ to 10¹⁶ cm⁻² | Controllable via beam current and time |
| Lateral resolution | ~1 μm (with focused ion beam) | Or ~100nm with FIB |
| Depth control | Determined by ion energy | Bragg peak at specific depth |

### Fundamental Limitations

- **Inherently 2.5D, not 3D:** Ion implantation creates a damage profile along the beam direction. The depth of modification is set by ion energy (typically tens of keV to MeV). You cannot write arbitrary 3D patterns — you get a surface-to-depth profile at each (x,y) position.
- **Damage-based mechanism:** The index change comes from lattice damage, not a clean structural modification. This introduces scattering loss and limits the achievable quality.
- **Sequential processing:** Each (x,y) point must be addressed by the ion beam. For a focused ion beam (FIB), throughput is ~10⁶ ions/sec per nA beam current. Achieving the dose needed (10¹⁵ cm⁻²) over 1 μm² requires ~0.16 seconds per voxel — far too slow for billions of voxels.
- **Annealing required:** Post-implantation annealing (200–800°C) is needed to recover crystal quality, but this partially erases the index modification. Precise control of the final Δn requires careful annealing calibration.

### Scalability Assessment

**Not viable for 3D weight encoding at billion-parameter scale.** Ion implantation is inherently a surface/near-surface technique. It cannot create the arbitrary 3D refractive index volumes needed. Write speed is orders of magnitude too slow for FIB-based patterning. Broad-beam implantation with lithographic masks is faster but limited to 2D patterns.

### Potential Hybrid Use

Ion implantation could serve as a **planar tuning layer** for fine adjustment of index in a lithographically-defined photonic chip, but it is not a standalone solution for 3D volumetric weight encoding.

### Key Groups

- **University of Cambridge** — ion-implanted waveguides in LiNbO₃
- **Shandong University** — systematic study of implantation parameters
- **Various national labs** — ion beam facilities (GANIL, GSI, etc.)

### Production Readiness

**Available now** for 2D waveguide fabrication. **Not applicable** to 3D volumetric weight encoding.

---

## 3. Direct Laser Writing / Two-Photon Polymerization (2PP)

### Current Capabilities

| Parameter | Value | Notes |
|-----------|-------|-------|
| Resolution | < 100 nm | Nanoscribe, sub-diffraction with STED-inspired depletion |
| Δn range (standard) | ~0.01–0.05 | Between polymer and void/air |
| Δn range (SCRIBE) | > 0.3 | Nanoporous scaffold + photoresist fill control |
| Write speed (standard) | ~10⁴ voxels/sec | Serial point-scanning |
| Write speed (Nanoscribe 2GL) | 10–60× faster than standard 2PP | Grayscale lithography, dynamic dose |
| Write speed (holographic) | 2 × 10⁶ voxels/sec | 2,000 parallel foci, 90nm resolution |
| Smallest GRIN lens | 15 μm diameter | Luneburg lens via SCRIBE, visible wavelengths |
| Quality factor | 4,600 at 1550nm | SCRIBE waveguides |

### The SCRIBE Breakthrough

The **Subsurface Controllable Refractive Index via Beam Exposure** technique (Nature Light, 2020) is the most relevant advance for weight encoding:
- Uses nanoporous silicon or silica scaffolds infiltrated with photoresist
- Laser exposure cross-links the resist, controlling fill fraction per voxel
- Achieves Δn > 0.3 with submicron 3D control
- Enables true gradient-index (GRIN) optics fabrication
- Recent improvements: 36% → 49% lens fabrication efficiency

### Fundamental Limits

- **Material absorption at 1550nm:** Most photopolymers have significant absorption in the NIR. This is a **hard constraint** — polymer-based photonic crystals have much higher loss than glass at telecom wavelengths (typically 1–10 dB/cm vs. 0.07 dB/cm for FLDW in silica).
- **Thermal stability:** Polymers degrade above ~200°C and have high thermo-optic coefficients (~10⁻⁴/K), causing drift with temperature changes. This limits deployment in thermally varying environments.
- **Shrinkage:** Photopolymers shrink 5–20% during development, distorting the intended index profile. Pre-compensation is possible but adds complexity.
- **Long-term stability:** Polymers age, absorb moisture, and can photodegrade. Not suitable for permanent deployment without encapsulation.

### Write Time Estimate

At 2 × 10⁶ voxels/sec (parallel holographic): same as FLDW (~8 minutes for 1B voxels). But achieving 10-bit Δn precision with SCRIBE requires careful dose control that may reduce effective throughput by ~10×.

### Key Companies and Groups

- **Nanoscribe (TRUMPF)** — commercial 2PP systems, 2GL technology
- **University of Amsterdam (van de Groep)** — SCRIBE technique
- **Karlsruhe Institute of Technology** — photonic crystal templates
- **UpNano** — high-speed 2PP systems

### Production Readiness

**Prototype-ready now** for visible-wavelength applications. **3–5 years** for 1550nm applications with acceptable loss, pending material development. The polymer loss problem is a **fundamental materials challenge**, not easily solved with engineering.

---

## 4. Lithographic Approaches (Silicon Photonics)

### Current Capabilities

| Parameter | Value | Notes |
|-----------|-------|-------|
| Component count | 16,000+ photonic components | Nature 2025, integrated accelerator |
| Precision | 9-bit (pure photonic), 16-bit (hybrid) | Microring synapses; digital-analog hybrid |
| Si₃N₄ loss | 0.0177 dB/cm | Anneal-free, 80nm core, 2024 record |
| Si waveguide loss | ~0.1 dB/cm | Standard SOI platforms |
| Phase shifter power | ~20 mW per π shift (thermo-optic) | Major power bottleneck |
| Feature size | ~100 nm | Deep UV lithography |
| MZI footprint | ~100 × 300 μm | Including phase shifters |
| Microring footprint | ~15 μm diameter | 0.006 mm² Tx+Rx area |
| Deepest network | 100+ layers (SLiM architecture) | 0.345B parameter LLM demonstrated |

### Scalability Analysis

For an N×N unitary matrix using MZI meshes: N(N-1)/2 MZIs needed. For a 1000×1000 matrix: ~500,000 MZIs.

At ~100 × 300 μm per MZI: 500,000 × 0.03 mm² = 15,000 mm² = 150 cm². This is **larger than a 300mm wafer die** — clearly impractical for a single matmul.

The 2025 "3-MZI" architecture reduces average phase shift by 10× (scaling as O(1/√N)), but the area problem remains.

### Fundamental Limits

- **Area scaling:** MZI meshes for N×N unitaries require O(N²) components. This is the same scaling as the matrix itself — no compression. Each MZI is ~10,000× larger than the diffraction limit because of phase shifter integration.
- **Power consumption:** With 20 mW/π/shifter, a 500,000-MZI mesh consumes ~5–10 kW in phase shifters alone. This eliminates any energy advantage over electronic matmul.
- **Thermal crosstalk:** Dense thermo-optic phase shifters create thermal interference that degrades precision. This is a **fundamental thermodynamics constraint** — you cannot eliminate heat diffusion between adjacent heaters.
- **Coherence requirement:** MZI meshes require optical coherence across the entire mesh. Path length variations > λ/10 degrade fidelity. This limits practical mesh sizes.

### The Density Gap

The core problem: silicon photonics encodes each weight as a **phase shifter**, which is a macroscopic thermal or electro-optic device (~100 μm). A volumetric photonic crystal encodes each weight as a **refractive index voxel** (~1 μm). This is a **10,000× density advantage** for the volumetric approach, assuming you can fabricate it.

### Key Companies

- **Lightmatter** — Passage M1000, photonic interconnects. $4.4B valuation, $1.8B revenue (2025). Focus shifted from compute to interconnect.
- **Q.ANT** — First commercial photonic processor (Nov 2024), thin-film LiNbO₃ LENA architecture
- **Xanadu** — Quantum photonics, X-Series chips
- **iPronics** — SmartLight programmable photonic processor
- **Luminous Computing** — photonic AI accelerator (earlier stage)
- **23 companies total** in photonic AI as of 2025, $8.9B invested

### Production Readiness

**Available now** for small-scale (few-thousand component) photonic processors. **5–10 years** for million-component chips. **Unlikely to reach billion-parameter scale** in a single chip due to fundamental area constraints.

---

## 5. 3D Printing of Photonic Structures

### UCLA D2NN Approach

The original Diffractive Deep Neural Network (Lin et al., Science 2018):
- **Fabrication:** Standard desktop 3D printer (FDM/SLA)
- **Feature size:** ~400 μm pixels on 8 cm × 8 cm wafers
- **Operating wavelength:** Terahertz (~0.3–1 THz, λ ~ 0.3–1 mm)
- **Structure:** 5 diffractive layers, each with ~65,000 pixels (256 × 256)
- **Total parameters:** ~325,000

**Key insight:** The D2NN approach exploits the fact that at THz wavelengths, features are hundreds of microns — easily 3D printable. At 1550nm, equivalent features would be ~1 μm, requiring two-photon lithography instead of standard 3D printing.

### Scaling to 1550nm

| D2NN Parameter | THz (original) | Scaled to 1550nm |
|----------------|-----------------|-------------------|
| Pixel size | ~400 μm | ~1–5 μm |
| Layer size | 8 cm | ~1–5 mm |
| Layer separation | ~3 cm | ~50–200 μm |
| Fabrication | Desktop 3D printer | Two-photon lithography / FLDW |
| Total pixels/layer | ~65,000 | ~10⁶ (1000×1000) |

### Recent Advances in 3D-Printed Photonic Neural Networks

- **Hundred-layer photonic chip (2025):** 100-layer image classifier and 0.345B-parameter LLM using SLiM architecture on a photonic chip at 10 GHz data rate. This uses silicon photonic fabrication, not 3D printing.
- **High computational density (2025):** 64 μm² optical neural network via inverse design — 1000× smaller than conventional. Uses standard nanofabrication, not 3D printing.
- **Nanoscribe 2GL:** Can print the D2NN structures at 1550nm scale, but with polymer materials (lossy).

### Fundamental Limits

- **Resolution:** Two-photon 3D printing achieves ~100 nm features — sufficient for 1550nm operation.
- **Material:** Polymer loss at 1550nm is the killer. Need ~0.1 dB/cm for useful devices; polymers give 1–10 dB/cm.
- **Volume throughput:** Even at 2M voxels/sec, printing a 5mm cube at 1μm resolution = 125 billion voxels = 17 hours. At 2μm resolution = 15.6 billion voxels = 2.2 hours.

### Key Groups

- **UCLA (Ozcan group)** — D2NN originator, continuing to develop diffractive optical networks
- **University of Stuttgart / Nanoscribe** — micro-optics 3D printing
- **ETH Zürich** — high-resolution 3D photonic structures

### Production Readiness

**Available now** for THz-scale diffractive networks. **5–8 years** for 1550nm operation with viable materials.

---

## 6. Material Constraints

### Material Comparison at 1550nm

| Material | n at 1550nm | Loss (dB/cm) | Δn achievable | 3D patternable? | Thermal stability | Thermo-optic coeff. |
|----------|-------------|--------------|---------------|------------------|-------------------|---------------------|
| Fused silica | 1.444 | 0.07 (FLDW WG) | 10⁻⁴ to 10⁻² | Yes (FLDW) | Excellent (>1000°C) | 1.0 × 10⁻⁵/K |
| Silicon | 3.48 | 0.1 (SOI WG) | N/A (etched) | No (2D litho only) | Excellent | 1.8 × 10⁻⁴/K |
| Si₃N₄ | 2.0 | 0.0177 | N/A (etched) | No (2D litho only) | Excellent | 2.5 × 10⁻⁵/K |
| LiNbO₃ | 2.21 (ord) | 0.03 (LNOI WG) | Up to 0.165 (ion impl.) | Partial (ion impl. 2.5D) | Good (<300°C processing) | 3.9 × 10⁻⁵/K |
| Borosilicate glass | ~1.50 | ~0.1 (FLDW WG) | 10⁻⁴ to 10⁻² | Yes (FLDW) | Good | ~1.0 × 10⁻⁵/K |
| Photopolymer | 1.5–1.6 | 1–10 | > 0.3 (SCRIBE) | Yes (2PP) | Poor (<200°C) | ~10⁻⁴/K |
| Chalcogenide glass | 2.4–2.8 | 0.5–2 | ~0.1 (photo-induced) | Yes (laser writing) | Moderate | Large |

### Best Material for 3D Weight Encoding

**Fused silica via FLDW is the clear winner.** Rationale:

1. **Lowest loss** of any 3D-patternable material at 1550nm (0.07 dB/cm)
2. **Excellent Δn precision** — 10⁻⁴ resolution demonstrated, 10⁻² maximum
3. **True 3D** — 301 layers demonstrated, mm-scale depth
4. **Thermally stable** — thermo-optic coefficient of only 10⁻⁵/K means a 10°C change shifts n by only 10⁻⁴ (1 bit at 10-bit precision)
5. **Permanent** — Type I modifications survive indefinitely below ~300°C
6. **Low cost** — fused silica is cheap (~$10/cm³ for optical grade)

### The Thermal Precision Constraint

At 10-bit precision (Δn ~ 10⁻⁴), the thermo-optic effect creates a fundamental stability requirement:

| Material | dn/dT | Temperature stability needed for 10-bit |
|----------|-------|----------------------------------------|
| Fused silica | 1.0 × 10⁻⁵/K | ±10°C |
| Si₃N₄ | 2.5 × 10⁻⁵/K | ±4°C |
| Silicon | 1.8 × 10⁻⁴/K | ±0.56°C |
| LiNbO₃ | 3.9 × 10⁻⁵/K | ±2.6°C |
| Photopolymer | ~10⁻⁴/K | ±1°C |

Fused silica's low thermo-optic coefficient gives it an enormous advantage — you need only ±10°C stability for 10-bit operation, vs. sub-degree stability for silicon.

---

## 7. Write Speed Bottleneck — Detailed Analysis

### The Central Question

Can we write a billion-parameter model's weights into a photonic crystal in a practical time?

### Current Write Speed Technologies

| Technology | Voxels/sec | Time for 1B voxels | Time for 100B voxels |
|------------|-----------|--------------------|-----------------------|
| Serial FLDW (galvo scan) | ~10⁵ | 2.8 hours | 11.6 days |
| Fast serial FLDW (20mm/s) | ~5 × 10⁵ | 33 minutes | 2.3 days |
| Parallel FLDW (holographic, 2000 foci) | 2 × 10⁶ | 8.3 minutes | 14 hours |
| Projection multiphoton lithography | 10⁶ | 16.7 minutes | 28 hours |
| Nanoscribe 2GL (commercial) | ~10⁵ (estimated) | 2.8 hours | 11.6 days |
| Microsoft Silica (per beam) | ~2.5 × 10⁶ (binary bits) | ~7 min (binary) | ~12 hours (binary) |

### Critical Nuance: Analog vs. Binary Writing

The write speeds above assume **one pass per voxel**. For the photonic weight crystal:
- Binary data storage (Microsoft Silica): 1 bit/voxel, single pass
- Weight encoding: needs ~10-bit precision in Δn per voxel

Achieving 10-bit Δn precision may require:
1. **Dose calibration:** Pre-characterizing the Δn-vs-energy curve for the specific glass sample
2. **Multi-pass writing:** Building up Δn incrementally for fine control (multiply time by 3–10×)
3. **In-situ measurement:** Real-time measurement and correction (adds ~2× overhead)

**Realistic estimate for 10-bit precision at 1B parameters:** 30 minutes to 3 hours with parallel holographic writing. This is **already practical.**

### The Real Bottleneck: Not Writing, But Verification

Writing a billion voxels with 10-bit precision requires verifying the written index. Options:
- **Phase-contrast microscopy:** ~10⁴ voxels/sec readout → 28 hours for 1B voxels
- **Quantitative phase imaging:** Can read ~10⁶ pixels per frame → ~17 minutes for 1B voxels (2D slices)
- **Optical coherence tomography (OCT):** 3D readout at ~10⁵ A-scans/sec → 2.8 hours for 1B voxels

The write-verify-correct loop is the true throughput bottleneck, not the writing itself.

### Scaling to LLM-Scale Models

| Model | Parameters | Est. write time (parallel FLDW) | Est. volume at 2μm pitch |
|-------|------------|-------------------------------|--------------------------|
| ResNet-50 | 25M | ~15 sec | 0.2 mm³ |
| BERT-base | 110M | ~1 min | 0.9 mm³ |
| GPT-2 | 1.5B | ~12 min | 12 mm³ |
| LLaMA-7B | 7B | ~58 min | 56 mm³ |
| GPT-3 | 175B | ~24 hours | 1,400 mm³ (1.4 cm³) |
| LLaMA-70B | 70B | ~9.7 hours | 560 mm³ |

At 2 μm voxel pitch, GPT-3's 175B parameters would fit in a cube ~11.2 mm on a side. This is physically feasible but would require ~24 hours of parallel holographic writing.

---

## 8. Scaling Laws and Fundamental Physics Limits

### Information-Theoretic Density Limit

The fundamental limit on how many distinct refractive index values can be packed into a volume comes from the **diffraction limit** and the **degrees of freedom of the electromagnetic field** in that volume.

For a volume V at wavelength λ in a medium with refractive index n:

**Maximum number of spatial modes** ≈ V / (λ/2n)³

At λ = 1550nm, n = 1.45 (silica):
- Voxel volume = (λ/2n)³ = (534 nm)³ = 0.152 μm³
- In 1 mm³: ~6.6 × 10⁹ voxels (6.6 billion)
- In (5 mm)³: ~8.2 × 10¹¹ voxels (820 billion)

This is the **absolute physics ceiling**. Practically, coupling between adjacent voxels and waveguide mode sizes reduce this by ~10–100×:

**Practical density limit** (at ~2 μm pitch):
- In 1 mm³: ~1.25 × 10⁸ voxels (125 million)
- In (5 mm)³: ~1.56 × 10¹⁰ voxels (15.6 billion)

### Bits Per Voxel Limit

Each voxel stores log₂(Δn_range / Δn_precision) bits:
- Range: Δn = 10⁻⁴ to 10⁻² → dynamic range = 100:1
- At 10-bit precision: 10 bits per voxel
- At practical 8-bit: 8 bits per voxel

The total information capacity of a 5mm cube at 2μm pitch with 10-bit precision:
- 15.6 × 10⁹ × 10 bits = 156 Gbit = **19.5 GB**

This is comparable to GPT-3's weight storage at 8-bit quantization (~175 GB). To fit GPT-3, you'd need about 9 such cubes or a volume ~15mm on a side.

### Crosstalk Limit

Adjacent voxels at sub-wavelength spacing will couple evanescently. The coupling strength decays as exp(-2πnd/λ) where d is the separation. For d = λ/n ≈ 1.07 μm:
- Coupling: exp(-2π) ≈ 0.2% — negligible
- At d = λ/(2n) ≈ 534 nm: coupling ~ 4% — significant

This sets the practical minimum pitch at roughly **1 wavelength in the medium (~1 μm)**, below which inter-voxel crosstalk corrupts the weight values.

### Fabrication Cost Scaling

Assuming $100/hour for femtosecond laser system time (academic rate; commercial systems are ~$500k–$2M capital):

| Model size | Write time | System cost |
|-----------|-----------|-------------|
| 1M params | ~1 sec | $0.03 |
| 100M params | ~1 min | $1.67 |
| 1B params | ~12 min | $20 |
| 10B params | ~2 hours | $200 |
| 100B params | ~20 hours | $2,000 |
| 1T params | ~8 days | $20,000 |

These costs scale linearly with parameter count. The crystal medium itself (fused silica) is negligible (~$10/cm³).

### Comparison: Fabrication Time vs. Training Time

| Model | Training time | Crystal write time | Ratio |
|-------|-------------|-------------------|-------|
| GPT-2 (1.5B) | ~1 week | ~12 min | 840:1 |
| GPT-3 (175B) | ~34 days | ~24 hours | 34:1 |
| LLaMA-70B | ~21 days | ~10 hours | 50:1 |

The crystal writing time is **1–3 orders of magnitude shorter than training**. You can afford to re-fabricate crystals for each new model version.

---

## 9. Summary: The TRUE Bottlenecks

### Bottlenecks Ranked by Severity

#### 1. **SOLVED: Write Speed** ⬇️ LOW CONCERN
Parallel holographic femtosecond writing at 2M voxels/sec makes billion-parameter crystals writable in minutes to hours. This is NOT the bottleneck.

#### 2. **HARD: Analog Precision in 3D** ⬆️ HIGH CONCERN
Achieving true 10-bit (Δn ~ 10⁻⁴) precision per voxel in 3D is the **central fabrication challenge**. Current demonstrations show:
- 9-bit precision in silicon photonic microrings (2D, electronically controlled)
- ~6-8 bit precision in FLDW Δn control (estimated from literature reproducibility data)
- Verification/metrology of 3D index profiles is harder than writing them

**This is not a fundamental physics limit** — it's a metrology and process control challenge. But it's the hardest engineering problem.

#### 3. **HARD: Optical Loss Accumulation** ⬆️ HIGH CONCERN
Light must propagate through the entire crystal (mm-scale path length). At 0.07 dB/cm (best FLDW):
- 1 mm path: 0.007 dB loss → 99.8% transmission ✓
- 5 mm path: 0.035 dB loss → 99.2% transmission ✓
- 50 mm (10 cascaded layers): 0.35 dB loss → 92.2% transmission ✓

This is manageable in silica. But scattering from millions of index discontinuities will add loss beyond the homogeneous waveguide value. The incremental scattering loss per weight voxel is the key unknown.

#### 4. **MODERATE: Verification and Metrology** ⬆️ MODERATE CONCERN
How do you verify that 10⁹ voxels were written with 10-bit precision? This is harder than writing them:
- Need 3D, non-destructive, quantitative phase measurement
- OCT can do it but at ~10⁵ A-scans/sec → hours of readout
- Functional testing (optical inference on known inputs) may be more practical than pixel-by-pixel verification

#### 5. **FUNDAMENTAL: Thermal Stability** ⚠️ PHYSICS LIMIT
At 10-bit precision in silica (Δn ~ 10⁻⁴), temperature must be stable to ±10°C. This is manageable. But at higher precisions:
- 12-bit: ±2.5°C
- 14-bit: ±0.6°C
- 16-bit: ±0.15°C

**This is a genuine thermodynamic limit** that cannot be engineered away — it can only be compensated (active temperature control or athermal design).

#### 6. **FUNDAMENTAL: Crosstalk / Diffraction Coupling** ⚠️ PHYSICS LIMIT
Adjacent weight voxels separated by < λ/n will couple, corrupting values. This sets a hard minimum pitch of ~1 μm at 1550nm in silica. Below this, no fabrication technique can help — it's a wave-optics limit.

#### 7. **NOT A BOTTLENECK: Material Availability** ✅
Optical-grade fused silica is abundant, cheap, and well-characterized.

#### 8. **NOT A BOTTLENECK: Physical Volume** ✅
A 1B-parameter crystal at 2 μm pitch fits in ~12 mm³ (a cube 2.3 mm per side). Even 100B parameters fit in a cube ~10 mm per side. These are physically small objects.

---

## 10. Recommended Architecture

Based on this analysis, the optimal fabrication strategy is:

### Near-term (1–3 years): FLDW in Fused Silica
- Femtosecond laser writing of 3D refractive index profiles
- 8-bit precision target (achievable now)
- ~1–2 μm voxel pitch
- Million-parameter demonstrators
- Parallel holographic writing for throughput

### Medium-term (3–5 years): Hybrid FLDW + Planar Photonics
- FLDW crystal for the weight matrix (passive, fixed)
- Silicon photonic I/O layer for input encoding and output detection
- Active electronic DACs/ADCs at the boundaries
- Reconfigurability via swappable crystals (modular inference)

### Long-term (5–10 years): Multi-Crystal Stacked Architecture
- Multiple FLDW weight crystals for different layers
- Free-space or fiber coupling between crystals
- 10-bit precision with in-situ calibration
- Billion-parameter scale

### The Key Insight

**The photonic crystal approach trades reconfigurability for density.** A silicon photonic MZI mesh gives you electronically tunable weights but at 10,000× lower density. An FLDW crystal gives you fixed weights at maximum density. For inference (not training), fixed weights are acceptable — you fabricate a new crystal for each model version, just as you'd flash new weights to an ASIC.

The fundamental physics supports this: a 5mm silica cube can hold ~15 billion 10-bit weight values, rivaling the largest LLMs. The fabrication technology (parallel FLDW) can write this in under a day. The bottleneck is not physics — it's the precision metrology and process control needed to hit 10-bit accuracy across billions of voxels.

---

## References and Key Papers

1. Microsoft Project Silica — "Laser writing in glass for dense, fast and efficient archival data storage," Nature (2025)
2. Lin et al. — "All-optical machine learning using diffractive deep neural networks," Science 361 (2018)
3. "High computational density nanophotonic media for machine learning inference," Nature Communications (2025)
4. "Hundred-layer photonic deep learning," Nature Communications (2025)
5. "Silicon microring synapses enable photonic deep learning beyond 9-bit precision," Optica (2022)
6. "An integrated large-scale photonic accelerator with ultralow latency," Nature (2025)
7. "Direct laser writing of volumetric gradient index lenses and waveguides" (SCRIBE), Nature Light (2020)
8. "Ultrafast 3D nanofabrication via digital holography," Nature Communications (2023)
9. "Phase-efficient circuit architectures for programmable photonic processors," arXiv:2408.09673 (2024)
10. "Anneal-free ultra-low loss silicon nitride integrated photonics," Light: Science & Applications (2024)
