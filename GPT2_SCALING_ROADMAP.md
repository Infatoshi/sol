# GPT-2 Scaling Roadmap

## Goal
Scale from tiny POMMM-style toy operators to **frozen GPT-2-level decode inference** in a physically credible optical operator family.

The point is not to train in optics. The point is:

1. train once on silicon
2. freeze weights
3. compile into an optical operator family that naturally supports the computation
4. verify physics-level fidelity
5. hand the resulting structure / mask stack / optical program to a lab

## Why GPT-2
GPT-2 is the smallest historically meaningful transformer that still has:
- embeddings
- attention
- MLP blocks
- residual structure
- autoregressive decoding

So it is the right first “real LLM” target.

## Current State

### Falsified
- Passive local waveguide crystal as a direct carrier of arbitrary dense learned operators

### Surviving
- POMMM / free-space / Fourier-style operator family
- nonnegative frozen operator simulation matches PyTorch exactly in the ideal case
- moderate optical error degrades accuracy gracefully

## Scaling Plan

### Stage 0: Tiny Operator Validation
Already done / underway:
- tiny nonnegative classifier
- ideal POMMM-style operator: exact match
- FFT/spatial toy: same conclusion

### Stage 1: Frozen Block-Level GPT-2 Components
Validate one operator family piece at a time:

1. **Embedding projection block**
   - frozen token embedding lookup represented as a static optical tensor operator or an electronic lookup feeding optical blocks

2. **Single MLP block**
   - nonnegative or phase-aware factorized operator for:
     - `d_model -> d_ff`
     - nonlinearity outside optics if needed
     - `d_ff -> d_model`

3. **Single attention linear pieces**
   - `Q = XWq`
   - `K = XWk`
   - `V = XWv`
   - `O = AWo`

At this stage, do not force full end-to-end decoding yet.
Only verify that frozen block outputs match PyTorch closely.

### Stage 2: Attention Operator Family
The critical question is whether the operator family can support attention economically.

There are three candidate paths:

1. **POMMM for dense linear pieces only**
   - keep softmax / masking / KV logic electronic
   - optical only for the large dense multiplies

2. **Nonnegative attention reformulation**
   - constrain or reparameterize attention so it fits the optical family more naturally

3. **Phase-aware signed extension**
   - preserve sign / richer linear structure in the free-space domain

Acceptance criterion:
- one frozen attention block matches PyTorch within small KL / cosine gap on held-out examples

### Stage 3: Tiny Transformer Decode Loop
Build a tiny frozen autoregressive transformer:
- 1–2 layers
- tiny vocab
- small context window
- greedy decoding only

Need to verify:
- block-level fidelity accumulates acceptably
- decode loop remains stable across many tokens
- electronic glue cost is still acceptable

Acceptance criterion:
- generated token stream matches PyTorch greedy decode at high agreement

### Stage 4: GPT-2 Blockwise Emulation
Move to real GPT-2 dimensions, but still verify blockwise first:
- embeddings
- one full transformer block
- lm head

Then:
- stack multiple frozen blocks
- evaluate full-model next-token logits
- compare to PyTorch on real prompts

Acceptance criterion:
- next-token top-1 / top-k agreement stays high enough to preserve coherent text generation

### Stage 5: Full Frozen GPT-2 Greedy Decode
Only after the above:
- frozen GPT-2
- greedy decoding
- compare token stream and throughput estimates

## Key Engineering Choices

### Keep electronic
- tokenizer / vocab lookup
- softmax if needed
- masking
- sampling / argmax
- any control logic

### Make optical
- largest dense frozen multiplies
- especially MLP and projection blocks

### Only move a function into optics if
- it is repeated enough to matter
- it naturally matches the operator family
- it does not force extreme physical complexity

## What Must Be Proven Before Claiming GPT-2 Is Plausible

1. A frozen nontrivial transformer block survives the optical operator family
2. Block errors do not explode across depth
3. Decode-time electronic glue does not erase the throughput advantage
4. The optical representation remains physically packageable

## Current Best Guess

Most plausible path:
- **optical dense frozen linear blocks**
- **electronic nonlinear / control glue**
- **POMMM/free-space Fourier-style substrate**

Least plausible current path:
- direct dense learned operators in passive local waveguide crystals

## Immediate Next Experiment

Build a **tiny frozen transformer block simulator** in the POMMM-style operator family:
- one attention projection set
- one MLP pair
- residual + ReLU/normalization outside optics
- compare block outputs to PyTorch

If that survives, GPT-2-level scaling becomes a real engineering roadmap instead of speculation.
