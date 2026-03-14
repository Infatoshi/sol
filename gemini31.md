Directly addressing the concept: baking frozen neural network weights into fused silica via femtosecond laser direct writing (FLDW) for a passive, optical matrix-vector multiplier. The idea of zero-power inference using light propagation is an excellent target, and utilizing a 3D glass volume theoretically escapes the 2D planar constraints of silicon photonics.

However, moving from a 784 to 256 to 10 MLP prototype introduces severe physical and mathematical constraints that beam propagation method simulations often obscure if not configured with strict physical noise models. Unlike the deterministic memory hierarchies and kernels you are used to optimizing on Hopper architectures, optical wave propagation is a continuous analog domain where precision is entirely dictated by thermal stability and fabrication tolerances.

Here is the direct pushback on the three specific areas you highlighted.

**1. Is there a fundamental physics reason this cannot work?**

There are two massive physical hurdles: energy conservation regarding fan-out loss, and phase coherence.

* **Fan-out and Signal-to-Noise Ratio:** In a dense matrix multiplication, every input neuron must connect to every output neuron in the next layer. For a 784 to 256 layer, each of the 784 input waveguides must split its optical power 256 ways. Even assuming zero propagation loss, the optical power reaching the photodetector is fundamentally attenuated by a factor of $1/N$. In reality, FLDW waveguides have propagation losses of roughly 0.1 to 0.5 dB/cm, plus scattering losses at every coupling junction. At the detector, you will be fighting the shot noise limit. To achieve 8 to 10 bit precision at the output, you must inject significant optical power at the input, which heavily erodes the power efficiency advantage over a traditional GPU.
* **Phase Coherence and the Sign Problem:** Superposition only gives you addition if the light is perfectly phase-coherent. If you use coherent light, the electric fields add: $E_{out} = E_1 + E_2$. To maintain perfect phase matching across a 3D mesh of thousands of waveguides, the path lengths must be matched to sub-wavelength precision. Fused silica has a thermo-optic coefficient ($\frac{dn}{dT}$). A temperature gradient of a fraction of a degree across your 1.5mm crystal will scramble the phases, turning your matrix multiply into random noise.

If you avoid phase sensitivity by using incoherent light, you sum intensities: $I_{out} = I_1 + I_2$. Intensity is strictly positive. A neural network requires negative weights to function. You would have to implement a dual-rail architecture, using two waveguides per value to represent positive and negative weights, subtracting them electronically at the photodetector. This doubles the footprint and complexity.

**2. Is the evanescent coupling to matrix multiply mapping legit or oversimplified?**

It is highly oversimplified.

Evanescent coupling does not act as a discrete multiplication gate. It is a continuous wave evolution governed by coupled-mode theory. When two waveguides are brought close together, the power transfers sinusoidally along the propagation axis $z$ according to $\sin^2(\kappa z)$, where $\kappa$ is the coupling coefficient.

When you scale this to an array of waveguides, the modes couple into "supermodes". The evolution of light through a coupled waveguide array represents a symmetric Hamiltonian evolution, mathematically described by a unitary matrix $U = e^{iHz}$.

A standard dense weight matrix $W$ trained in PyTorch is not unitary. To implement an arbitrary matrix $W$ optically, you cannot just place waveguides near each other and set the distance to match the weight. You must decompose the matrix using Singular Value Decomposition ($W = U \Sigma V^*$) and implement it using a cascaded mesh of Mach-Zehnder Interferometers (such as Reck or Clements designs), or embed the non-unitary matrix into a much larger unitary system. A direct mapping of "coupling fraction equals weight value" only works for a single 1-to-2 splitter, not an $N \times N$ crossbar.

Furthermore, waveguide crossings in 3D FLDW suffer from crosstalk. If waveguide A needs to cross over waveguide B to reach its destination, the evanescent field will cause unintended coupling unless the crossing angle is steep, which extends the length of the chip and increases propagation loss.

**3. Do you know anyone with FLDW access who might try a proof of concept?**

There are specific academic and commercial hubs that possess this exact capability and take on collaborative prototype work.

* **Academic Hubs:** * **Politecnico di Milano (IFN-CNR, Italy):** Roberto Osellame's group is a global pioneer in writing complex 3D photonic circuits and quantum walks in glass using FLDW. They routinely build the exact architectures you are describing.
* **University of Rostock (Germany):** Alexander Szameit's group specializes in topological photonics using large 3D arrays of FLDW waveguides in fused silica.


* **Commercial Foundries:**
* **LightFab (Germany):** They sell the FLDW machines (using their 3D Selective Laser-induced Etching technology) but also operate as a foundry service to print custom 3D glass microstructures and photonic circuits.
* **Ephos:** A startup building glass-based photonic chips for quantum computing. They are utilizing FLDW specifically because of the 3D routing capabilities and low coupling losses.



Would you like me to walk through the math of running an SVD on your PyTorch weight matrices to determine exactly how many Mach-Zehnder meshes it would physically require to encode your MNIST prototype?

