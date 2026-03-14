"""
Photonic Crystal + Electronic ASIC Simulator
=============================================
Simulates every stage of the hybrid photonic-electronic inference pipeline
with physically grounded noise models and cycle-accurate timing.

Optical domain:
  - Matmul via crystal refractive index coupling (BPM-derived noise model)
  - Shot noise (photon counting at detectors)
  - Thermal drift (dn/dT refractive index shift)
  - Crosstalk (inter-channel leakage)
  - Fabrication quantization (N-bit index precision)
  - Residual addition via beam superposition

Electronic domain:
  - O-E-O conversion (photodetection + TIA + ADC -> DAC + modulator)
  - RMSNorm ASIC (optical sum-to-detector + electronic rsqrt + broadcast)
  - SwiGLU activation (electronic, on ASIC)
  - Softmax / linear attention normalization (electronic)
  - Token sampling (argmax / multinomial on ASIC)

Timing model:
  Each component reports its latency in nanoseconds. The pipeline accumulates
  these to give total per-token decode time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CrystalConfig:
    fab_bits: int = 10
    photon_budget: float = 1e5
    delta_T: float = 1.0  # temperature fluctuation in Celsius
    dn_dT: float = 1e-5  # silica thermo-optic coefficient
    crosstalk_db: float = -25  # inter-channel isolation
    n_base: float = 1.45  # base refractive index of silica
    voxel_pitch_um: float = 2.0  # spatial pitch between voxels
    wavelength_um: float = 1.55  # operating wavelength
    asic_clock_ghz: float = 2.0  # electronic ASIC clock frequency
    oeo_settling_ns: float = 0.8  # O-E-O conversion settling time
    adc_bits: int = 8  # ADC resolution at O-E-O boundary


@dataclass
class TimingReport:
    """Accumulates latency from each pipeline stage."""

    optical_matmul_ns: float = 0.0
    oeo_conversion_ns: float = 0.0
    rmsnorm_ns: float = 0.0
    activation_ns: float = 0.0
    attention_electronic_ns: float = 0.0
    residual_add_ns: float = 0.0
    embedding_ns: float = 0.0
    sampling_ns: float = 0.0
    feedback_routing_ns: float = 0.0
    details: list = field(default_factory=list)

    @property
    def total_ns(self) -> float:
        return (
            self.optical_matmul_ns
            + self.oeo_conversion_ns
            + self.rmsnorm_ns
            + self.activation_ns
            + self.attention_electronic_ns
            + self.residual_add_ns
            + self.embedding_ns
            + self.sampling_ns
            + self.feedback_routing_ns
        )

    @property
    def tokens_per_sec(self) -> float:
        if self.total_ns == 0:
            return float("inf")
        return 1e9 / self.total_ns

    def log(self, stage: str, ns: float):
        self.details.append((stage, ns))

    def summary(self) -> str:
        lines = ["=" * 60, "TIMING REPORT", "=" * 60]
        for stage, ns in self.details:
            lines.append(f"  {stage:<40s} {ns:>10.2f} ns")
        lines.append("-" * 60)
        lines.append(f"  {'TOTAL':<40s} {self.total_ns:>10.2f} ns")
        lines.append(f"  {'Tokens/sec':<40s} {self.tokens_per_sec:>10.0f}")
        lines.append("=" * 60)
        return "\n".join(lines)


class CrystalMatmul:
    """
    Simulates an optical matrix-vector multiplication through a crystal
    section with realistic noise. Weights are "fabricated" once (quantized +
    thermal drift), then used for all forward passes with per-inference
    shot noise and crosstalk.
    """

    def __init__(self, weight: torch.Tensor, config: CrystalConfig, name: str = ""):
        self.config = config
        self.name = name
        self.out_features, self.in_features = weight.shape

        w = weight.clone()
        scale = w.abs().max().clamp(min=1e-8)

        levels = 2**config.fab_bits
        w_q = torch.round(w / scale * (levels // 2)) / (levels // 2) * scale

        weight_range = scale.item() * 2
        drift_sigma = config.dn_dT * config.delta_T / max(weight_range, 1e-10)
        w_q = w_q + drift_sigma * scale * torch.randn_like(w_q)

        self.fabricated_weight = w_q
        self.scale = scale
        self.crosstalk_frac = 10 ** (config.crosstalk_db / 10)

        crystal_depth_mm = self.in_features * config.voxel_pitch_um / 1000
        c_medium = 3e8 / config.n_base  # m/s
        self.propagation_ns = (crystal_depth_mm * 1e-3) / c_medium * 1e9

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        y = F.linear(x, self.fabricated_weight)

        if self.config.photon_budget < 1e9:
            snr = self.config.photon_budget**0.5
            noise_std = y.detach().abs() / (snr + 1e-10)
            y = y + noise_std * torch.randn_like(y)

        if self.crosstalk_frac > 1e-8 and y.shape[-1] > 2:
            leaked = torch.roll(y, 1, -1) + torch.roll(y, -1, -1)
            y = y + self.crosstalk_frac * leaked

        return y, self.propagation_ns


class ElectronicASIC:
    """
    Simulates the electronic components: O-E-O conversion, RMSNorm,
    activations, attention normalization, and sampling.
    """

    def __init__(self, config: CrystalConfig):
        self.config = config
        self.clock_period_ns = 1.0 / config.asic_clock_ghz

    def oeo_convert(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        """
        Optical -> Electronic -> Optical conversion at layer boundary.
        Models ADC quantization noise and settling time.
        """
        adc_levels = 2**self.config.adc_bits
        x_max = x.detach().abs().max().clamp(min=1e-8)
        x_quantized = (
            torch.round(x / x_max * (adc_levels // 2)) / (adc_levels // 2) * x_max
        )
        return x_quantized, self.config.oeo_settling_ns

    def rmsnorm(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
    ) -> tuple[torch.Tensor, float]:
        """
        Hybrid optical-electronic RMSNorm:
        - Optical: all channels focused onto one photodetector (sum of squares)
        - Electronic: rsqrt of single scalar, broadcast multiply
        Timing: ~1 ns for optical sum + ~0.5 ns for rsqrt + ~0.5 ns for broadcast
        """
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
        out = x / rms * weight

        d = x.shape[-1]
        optical_sum_ns = 0.1  # focusing all channels to one detector
        rsqrt_ns = self.clock_period_ns  # one LUT cycle
        broadcast_ns = 0.3  # remodulate all channels with scalar
        total_ns = optical_sum_ns + rsqrt_ns + broadcast_ns
        return out, total_ns

    def silu_gate(
        self, gate: torch.Tensor, up: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """
        SwiGLU activation: silu(gate) * up. Done electronically.
        silu is elementwise, so it's O(d) work on the ASIC.
        """
        out = F.silu(gate) * up
        d = gate.shape[-1]
        cycles = math.ceil(d / 64)  # 64-wide SIMD on ASIC
        ns = cycles * self.clock_period_ns
        return out, ns

    def softmax_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, float]:
        """
        Standard softmax attention -- done electronically.
        This is the most expensive electronic operation.
        """
        d_head = q.shape[-1]
        scale = 1.0 / math.sqrt(d_head)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        if mask is not None:
            T = q.shape[-2]
            attn = attn.masked_fill(mask[:, :, :T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)

        seq_len = q.shape[-2]
        exp_cycles = seq_len * d_head * 4  # exp is ~4 cycles each
        div_cycles = seq_len * seq_len
        total_cycles = exp_cycles + div_cycles + seq_len * seq_len  # matmul
        ns = total_cycles * self.clock_period_ns / 64  # 64-wide SIMD
        return out, ns

    def linear_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """
        Flash linear attention with ELU feature map -- mostly electronic
        for the feature map, but the matmuls (KV, QS) go through crystal.
        Here we simulate the electronic part: feature map application.
        """
        phi_q = F.elu(q, alpha=1.0) + 1.0
        phi_k = F.elu(k, alpha=1.0) + 1.0

        kv = torch.einsum("bhnd,bhne->bhde", phi_k, v)
        z = 1.0 / (torch.einsum("bhnd,bhd->bhn", phi_q, phi_k.sum(dim=2)) + 1e-6)
        out = torch.einsum("bhnd,bhde,bhn->bhne", phi_q, kv, z)

        d_head = q.shape[-1]
        elu_cycles = q.shape[-2] * d_head * 2  # ELU is ~2 cycles
        ns = elu_cycles * self.clock_period_ns / 64
        return out, ns

    def residual_add(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Beam superposition -- optically free (sub-picosecond)."""
        return a + b, 0.01  # ~10 ps

    def sample_token(
        self, logits: torch.Tensor, temperature: float = 1.0
    ) -> tuple[torch.Tensor, float]:
        """
        Electronic argmax / multinomial sampling.
        Tree-structured comparator: log2(vocab) stages on wide SIMD.
        """
        probs = F.softmax(logits / temperature, dim=-1)
        token = torch.multinomial(probs, 1)
        vocab_size = logits.shape[-1]
        tree_stages = math.ceil(math.log2(max(vocab_size, 2)))
        ns = tree_stages * self.clock_period_ns
        return token, ns

    def embedding_lookup(
        self,
        idx: torch.Tensor,
        emb_weight: torch.Tensor,
        pos_weight: torch.Tensor,
        pos: int,
    ) -> tuple[torch.Tensor, float]:
        """Electronic embedding + position encoding + modulation to optical."""
        tok_emb = F.embedding(idx, emb_weight)
        pos_emb = pos_weight[pos : pos + 1]
        x = tok_emb + pos_emb
        ns = 2.0  # SRAM lookup + DAC modulation
        return x, ns


class PhotonicPipeline:
    """
    Full hybrid photonic-electronic inference pipeline.
    Mirrors the PyTorch Transformer architecture but routes each operation
    through either the crystal (matmuls) or the ASIC (everything else).
    """

    def __init__(self, model: nn.Module, config: CrystalConfig):
        self.config = config
        self.asic = ElectronicASIC(config)

        self.crystal_layers = {}
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                self.crystal_layers[name] = CrystalMatmul(
                    module.weight.data, config, name=name
                )

        self.rmsnorm_weights = {}
        for name, module in model.named_modules():
            if hasattr(module, "weight") and hasattr(module, "eps"):
                if "norm" in name.lower() or isinstance(
                    module, type(list(model.modules())[0])
                ):
                    pass
            if type(module).__name__ == "RMSNorm":
                self.rmsnorm_weights[name] = (module.weight.data.clone(), module.eps)

        self.model = model
        self.use_linear_attn = model.config.use_linear_attention
        self.num_heads = model.config.num_heads
        self.d_head = model.config.d_model // model.config.num_heads

    def _crystal_matmul(
        self, name: str, x: torch.Tensor, timing: TimingReport
    ) -> torch.Tensor:
        crystal = self.crystal_layers[name]
        y, ns = crystal.forward(x)
        timing.optical_matmul_ns += ns
        timing.log(f"optical matmul [{name}]", ns)
        return y

    def _oeo(
        self, x: torch.Tensor, timing: TimingReport, label: str = ""
    ) -> torch.Tensor:
        y, ns = self.asic.oeo_convert(x)
        timing.oeo_conversion_ns += ns
        timing.log(f"O-E-O [{label}]", ns)
        return y

    def _rmsnorm(
        self, name: str, x: torch.Tensor, timing: TimingReport
    ) -> torch.Tensor:
        weight, eps = self.rmsnorm_weights[name]
        y, ns = self.asic.rmsnorm(x, weight.to(x.device), eps)
        timing.rmsnorm_ns += ns
        timing.log(f"RMSNorm [{name}]", ns)
        return y

    def _attention_block(
        self,
        block_idx: int,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        timing: TimingReport,
    ) -> torch.Tensor:
        prefix = f"blocks.{block_idx}"

        q = self._crystal_matmul(f"{prefix}.attn.w_q", x, timing)
        k = self._crystal_matmul(f"{prefix}.attn.w_k", x, timing)
        v = self._crystal_matmul(f"{prefix}.attn.w_v", x, timing)

        q = self._oeo(q, timing, f"post-QKV L{block_idx}")
        k = self._oeo(k, timing, f"post-QKV L{block_idx}")
        v = self._oeo(v, timing, f"post-QKV L{block_idx}")

        B, T = x.shape[0], x.shape[-2]
        q = q.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_head).transpose(1, 2)

        if self.use_linear_attn:
            attn_out, ns = self.asic.linear_attention(q, k, v)
        else:
            attn_out, ns = self.asic.softmax_attention(q, k, v, mask)
        timing.attention_electronic_ns += ns
        timing.log(f"attention compute L{block_idx}", ns)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)

        out = self._crystal_matmul(f"{prefix}.attn.w_o", attn_out, timing)
        out = self._oeo(out, timing, f"post-Wo L{block_idx}")

        return out

    def _ffn_block(
        self, block_idx: int, x: torch.Tensor, timing: TimingReport
    ) -> torch.Tensor:
        prefix = f"blocks.{block_idx}"

        gate = self._crystal_matmul(f"{prefix}.ffn.w_gate", x, timing)
        up = self._crystal_matmul(f"{prefix}.ffn.w_up", x, timing)

        gate = self._oeo(gate, timing, f"post-gate L{block_idx}")
        up = self._oeo(up, timing, f"post-up L{block_idx}")

        activated, ns = self.asic.silu_gate(gate, up)
        timing.activation_ns += ns
        timing.log(f"SwiGLU activation L{block_idx}", ns)

        down = self._crystal_matmul(f"{prefix}.ffn.w_down", activated, timing)
        down = self._oeo(down, timing, f"post-down L{block_idx}")

        return down

    def forward_one_token(
        self, idx: torch.Tensor, pos: int, timing: Optional[TimingReport] = None
    ) -> tuple[torch.Tensor, TimingReport]:
        """
        Forward pass for a single token position through the full pipeline.
        Returns logits and timing report.
        """
        if timing is None:
            timing = TimingReport()

        x, ns = self.asic.embedding_lookup(
            idx, self.model.tok_emb.weight.data, self.model.pos_emb.weight.data, pos
        )
        timing.embedding_ns += ns
        timing.log("embedding + pos enc", ns)

        mask = self.model.causal_mask if hasattr(self.model, "causal_mask") else None

        for i in range(len(self.model.blocks)):
            normed = self._rmsnorm(f"blocks.{i}.norm1", x, timing)

            attn_out = self._attention_block(i, normed, mask, timing)

            x, ns = self.asic.residual_add(x, attn_out)
            timing.residual_add_ns += ns
            timing.log(f"residual add (attn) L{i}", ns)

            normed = self._rmsnorm(f"blocks.{i}.norm2", x, timing)

            ffn_out = self._ffn_block(i, normed, timing)

            x, ns = self.asic.residual_add(x, ffn_out)
            timing.residual_add_ns += ns
            timing.log(f"residual add (ffn) L{i}", ns)

        x = self._rmsnorm("norm_f", x, timing)

        logits = self._crystal_matmul("lm_head", x, timing)
        logits = self._oeo(logits, timing, "post-lm_head")

        timing.feedback_routing_ns = 3.0
        timing.log("feedback routing (optical return path)", 3.0)

        return logits, timing

    def generate(
        self, start_tokens: torch.Tensor, max_new: int = 16, temperature: float = 1.0
    ) -> tuple[torch.Tensor, list[TimingReport]]:
        """Autoregressive generation with per-token timing."""
        tokens = start_tokens.clone()
        all_timings = []

        for step in range(max_new):
            timing = TimingReport()
            pos = tokens.shape[1] - 1

            logits, timing = self.forward_one_token(tokens, pos, timing)
            last_logits = logits[:, -1, :] if logits.dim() == 3 else logits

            next_tok, ns = self.asic.sample_token(last_logits, temperature)
            timing.sampling_ns += ns
            timing.log("token sampling", ns)

            tokens = torch.cat([tokens, next_tok], dim=1)
            all_timings.append(timing)

        return tokens, all_timings


def build_pipeline(
    model, crystal_config: Optional[CrystalConfig] = None
) -> PhotonicPipeline:
    """Convenience constructor."""
    if crystal_config is None:
        crystal_config = CrystalConfig()
    return PhotonicPipeline(model, crystal_config)


if __name__ == "__main__":
    from model import Transformer, TransformerConfig

    mconfig = TransformerConfig(
        d_model=64, num_heads=2, num_layers=2, d_ff=256, vocab_size=128
    )
    model = Transformer(mconfig)
    model.eval()

    cconfig = CrystalConfig(fab_bits=10, photon_budget=1e5)
    pipeline = build_pipeline(model, cconfig)

    x = torch.randint(0, mconfig.vocab_size, (1, 4))
    timing = TimingReport()
    logits, timing = pipeline.forward_one_token(x, pos=3, timing=timing)

    print(f"Input: {x.shape}, Output logits: {logits.shape}")
    print()
    print(timing.summary())
