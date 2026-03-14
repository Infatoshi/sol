"""
End-to-End Comparison Pipeline
==============================
Runs the same input through:
  1. PyTorch reference model (exact FP32 baseline)
  2. Photonic crystal simulator (noise + timing)

Reports:
  - Per-layer cosine similarity (how much error accumulates)
  - KL divergence on output logits
  - Full timing breakdown (where the nanoseconds go)
  - Generated token comparison

Usage:
  python pipeline.py                          # default config
  python pipeline.py --layers 8 --d_model 256 # larger model
  python pipeline.py --fab_bits 8 --photon_budget 1e4  # noisier crystal
  python pipeline.py --linear_attention       # flash linear attention mode
"""

import torch
import torch.nn.functional as F
import argparse
import math

from model import Transformer, TransformerConfig
from crystal_sim import PhotonicPipeline, CrystalConfig, TimingReport, build_pipeline


def kl_divergence(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    """KL(P || Q) where P = reference, Q = crystal."""
    p = F.softmax(p_logits, dim=-1)
    log_p = F.log_softmax(p_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    kl = (p * (log_p - log_q)).sum(dim=-1).mean().item()
    return kl


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a_flat = a.flatten().float()
    b_flat = b.flatten().float()
    return F.cosine_similarity(a_flat.unsqueeze(0), b_flat.unsqueeze(0)).item()


def compare_forward_pass(
    model: Transformer, pipeline: PhotonicPipeline, input_ids: torch.Tensor
):
    """
    Run the same input through both the reference model and the crystal
    pipeline. Collect per-layer activations from the reference model
    and compare against crystal outputs.
    """
    model.eval()

    with torch.no_grad():
        ref_logits = model(input_ids)

    timing = TimingReport()
    with torch.no_grad():
        crystal_logits, timing = pipeline.forward_one_token(
            input_ids, pos=input_ids.shape[1] - 1, timing=timing
        )

    ref_last = ref_logits[:, -1, :]
    cry_last = crystal_logits[:, -1, :] if crystal_logits.dim() == 3 else crystal_logits

    kl = kl_divergence(ref_last, cry_last)
    cos = cosine_sim(ref_last, cry_last)

    ref_probs = F.softmax(ref_last, dim=-1)
    cry_probs = F.softmax(cry_last, dim=-1)
    ref_top5 = torch.topk(ref_probs, 5, dim=-1)
    cry_top5 = torch.topk(cry_probs, 5, dim=-1)

    ref_token = ref_probs.argmax(dim=-1).item()
    cry_token = cry_probs.argmax(dim=-1).item()
    token_match = ref_token == cry_token

    return {
        "kl_divergence": kl,
        "cosine_similarity": cos,
        "ref_top5_tokens": ref_top5.indices[0].tolist(),
        "ref_top5_probs": ref_top5.values[0].tolist(),
        "cry_top5_tokens": cry_top5.indices[0].tolist(),
        "cry_top5_probs": cry_top5.values[0].tolist(),
        "greedy_token_match": token_match,
        "ref_greedy": ref_token,
        "cry_greedy": cry_token,
        "timing": timing,
    }


def compare_generation(
    model: Transformer,
    pipeline: PhotonicPipeline,
    prompt: torch.Tensor,
    max_new: int = 32,
):
    """
    Generate tokens autoregressively from both systems.
    Compare the output sequences.
    """
    model.eval()

    with torch.no_grad():
        ref_tokens = model.generate(prompt.clone(), max_new=max_new, temperature=0.01)

    with torch.no_grad():
        cry_tokens, timings = pipeline.generate(
            prompt.clone(), max_new=max_new, temperature=0.01
        )

    ref_generated = ref_tokens[0, prompt.shape[1] :].tolist()
    cry_generated = cry_tokens[0, prompt.shape[1] :].tolist()

    matches = sum(r == c for r, c in zip(ref_generated, cry_generated))
    match_rate = matches / len(ref_generated) if ref_generated else 0

    total_ns = sum(t.total_ns for t in timings)
    avg_ns = total_ns / len(timings) if timings else 0

    return {
        "ref_tokens": ref_generated,
        "cry_tokens": cry_generated,
        "match_rate": match_rate,
        "total_tokens": len(ref_generated),
        "matched_tokens": matches,
        "avg_ns_per_token": avg_ns,
        "total_ns": total_ns,
        "tokens_per_sec": 1e9 / avg_ns if avg_ns > 0 else float("inf"),
        "timings": timings,
    }


def sweep_precision(
    model: Transformer,
    input_ids: torch.Tensor,
    fab_bits_range: list[int],
    photon_budgets: list[float],
):
    """Sweep crystal precision parameters and measure KL divergence."""
    results = []
    for bits in fab_bits_range:
        for photons in photon_budgets:
            config = CrystalConfig(fab_bits=bits, photon_budget=photons)
            pipe = build_pipeline(model, config)
            with torch.no_grad():
                res = compare_forward_pass(model, pipe, input_ids)
            results.append(
                {
                    "fab_bits": bits,
                    "photon_budget": photons,
                    "kl_divergence": res["kl_divergence"],
                    "cosine_similarity": res["cosine_similarity"],
                    "greedy_match": res["greedy_token_match"],
                }
            )
    return results


def print_header(text: str):
    print(f"\n{'=' * 70}")
    print(f"  {text}")
    print(f"{'=' * 70}")


def main():
    parser = argparse.ArgumentParser(
        description="Photonic crystal vs PyTorch comparison"
    )
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--vocab_size", type=int, default=256)
    parser.add_argument("--fab_bits", type=int, default=10)
    parser.add_argument("--photon_budget", type=float, default=1e5)
    parser.add_argument("--delta_T", type=float, default=1.0)
    parser.add_argument("--crosstalk_db", type=float, default=-25)
    parser.add_argument("--linear_attention", action="store_true")
    parser.add_argument("--gen_tokens", type=int, default=32)
    parser.add_argument("--sweep", action="store_true", help="Run precision sweep")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    mconfig = TransformerConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.layers,
        d_ff=args.d_ff,
        vocab_size=args.vocab_size,
        use_linear_attention=args.linear_attention,
    )
    model = Transformer(mconfig)
    model.eval()

    cconfig = CrystalConfig(
        fab_bits=args.fab_bits,
        photon_budget=args.photon_budget,
        delta_T=args.delta_T,
        crosstalk_db=args.crosstalk_db,
    )

    print_header("MODEL CONFIGURATION")
    print(
        f"  Architecture: {mconfig.num_layers}L, d={mconfig.d_model}, "
        f"{mconfig.num_heads}H, d_ff={mconfig.d_ff}"
    )
    print(f"  Parameters: {model.count_params():,}")
    print(
        f"  Attention: {'Flash Linear (ELU)' if mconfig.use_linear_attention else 'Standard Softmax'}"
    )
    print(f"  Linear layers: {len(model.get_linear_layers())}")

    print_header("CRYSTAL CONFIGURATION")
    print(f"  Fabrication precision: {cconfig.fab_bits} bits")
    print(f"  Photon budget: {cconfig.photon_budget:.0e} photons/channel")
    print(f"  Temperature fluctuation: +/-{cconfig.delta_T} C")
    print(f"  Crosstalk isolation: {cconfig.crosstalk_db} dB")
    print(f"  ASIC clock: {cconfig.asic_clock_ghz} GHz")
    print(f"  O-E-O settling: {cconfig.oeo_settling_ns} ns")

    pipeline = build_pipeline(model, cconfig)
    prompt = torch.randint(0, mconfig.vocab_size, (1, 8))

    print_header("SINGLE FORWARD PASS COMPARISON")
    result = compare_forward_pass(model, pipeline, prompt)
    print(f"  KL divergence:      {result['kl_divergence']:.6f}")
    print(f"  Cosine similarity:  {result['cosine_similarity']:.6f}")
    print(f"  Greedy token match: {result['greedy_token_match']}")
    print(
        f"  Reference top-5:    {result['ref_top5_tokens']} "
        f"({[f'{p:.3f}' for p in result['ref_top5_probs']]})"
    )
    print(
        f"  Crystal top-5:      {result['cry_top5_tokens']} "
        f"({[f'{p:.3f}' for p in result['cry_top5_probs']]})"
    )
    print()
    print(result["timing"].summary())

    print_header(f"AUTOREGRESSIVE GENERATION ({args.gen_tokens} tokens)")
    gen = compare_generation(model, pipeline, prompt, max_new=args.gen_tokens)
    print(
        f"  Token match rate:   {gen['match_rate']:.1%} "
        f"({gen['matched_tokens']}/{gen['total_tokens']})"
    )
    print(f"  Avg latency/token:  {gen['avg_ns_per_token']:.2f} ns")
    print(f"  Throughput:         {gen['tokens_per_sec']:,.0f} tokens/sec")
    print(
        f"  Reference tokens:   {gen['ref_tokens'][:20]}{'...' if len(gen['ref_tokens']) > 20 else ''}"
    )
    print(
        f"  Crystal tokens:     {gen['cry_tokens'][:20]}{'...' if len(gen['cry_tokens']) > 20 else ''}"
    )

    per_token_ns = [t.total_ns for t in gen["timings"]]
    print(
        f"\n  Per-token latency range: {min(per_token_ns):.1f} - {max(per_token_ns):.1f} ns"
    )

    last_timing = gen["timings"][-1]
    total = last_timing.total_ns
    if total > 0:
        print("\n  Latency breakdown (last token):")
        print(
            f"    Optical matmuls:     {last_timing.optical_matmul_ns:>8.2f} ns ({last_timing.optical_matmul_ns / total * 100:>5.1f}%)"
        )
        print(
            f"    O-E-O conversions:   {last_timing.oeo_conversion_ns:>8.2f} ns ({last_timing.oeo_conversion_ns / total * 100:>5.1f}%)"
        )
        print(
            f"    RMSNorm:             {last_timing.rmsnorm_ns:>8.2f} ns ({last_timing.rmsnorm_ns / total * 100:>5.1f}%)"
        )
        print(
            f"    Activations:         {last_timing.activation_ns:>8.2f} ns ({last_timing.activation_ns / total * 100:>5.1f}%)"
        )
        print(
            f"    Attention (elec):    {last_timing.attention_electronic_ns:>8.2f} ns ({last_timing.attention_electronic_ns / total * 100:>5.1f}%)"
        )
        print(
            f"    Residual adds:       {last_timing.residual_add_ns:>8.2f} ns ({last_timing.residual_add_ns / total * 100:>5.1f}%)"
        )
        print(
            f"    Embedding:           {last_timing.embedding_ns:>8.2f} ns ({last_timing.embedding_ns / total * 100:>5.1f}%)"
        )
        print(
            f"    Sampling:            {last_timing.sampling_ns:>8.2f} ns ({last_timing.sampling_ns / total * 100:>5.1f}%)"
        )
        print(
            f"    Feedback routing:    {last_timing.feedback_routing_ns:>8.2f} ns ({last_timing.feedback_routing_ns / total * 100:>5.1f}%)"
        )

    if args.sweep:
        print_header("PRECISION SWEEP")
        bits_range = [4, 6, 8, 10, 12, 14]
        photon_range = [1e3, 1e4, 1e5, 1e6]
        sweep = sweep_precision(model, prompt, bits_range, photon_range)

        print(
            f"  {'Bits':>4s} | {'Photons':>10s} | {'KL Div':>10s} | {'Cos Sim':>8s} | {'Match':>5s}"
        )
        print(f"  {'-' * 4} | {'-' * 10} | {'-' * 10} | {'-' * 8} | {'-' * 5}")
        for r in sweep:
            print(
                f"  {r['fab_bits']:>4d} | {r['photon_budget']:>10.0e} | "
                f"{r['kl_divergence']:>10.6f} | {r['cosine_similarity']:>8.5f} | "
                f"{'Y' if r['greedy_match'] else 'N':>5s}"
            )

    print_header("SCALING PROJECTIONS")
    configs = [
        ("Qwen-0.6B-like", 24, 896, 14, 4864, 151936),
        ("GPT-2 124M", 12, 768, 12, 3072, 50257),
        ("Llama-7B-like", 32, 4096, 32, 11008, 32000),
        ("Llama-70B-like", 80, 8192, 64, 28672, 32000),
    ]
    for name, layers, d, heads, dff, vocab in configs:
        num_matmuls = layers * 7 + 1  # 7 per layer (Q,K,V,O,gate,up,down) + lm_head
        num_oeo = num_matmuls  # one per matmul output
        num_rmsnorm = layers * 2 + 1  # 2 per layer + final

        crystal_depth_m = d * cconfig.voxel_pitch_um * 1e-6 * num_matmuls
        c_medium = 3e8 / cconfig.n_base
        optical_ns = crystal_depth_m / c_medium * 1e9

        oeo_ns = num_oeo * cconfig.oeo_settling_ns
        rmsnorm_ns = num_rmsnorm * 0.9  # ~0.9 ns each
        activation_ns = layers * 2.0  # SwiGLU per layer
        attn_ns = layers * 5.0  # attention overhead (linear attn)
        embed_ns = 2.0
        sample_ns = math.ceil(math.log2(max(vocab, 2))) * (1.0 / cconfig.asic_clock_ghz)
        feedback_ns = 3.0

        total_ns = (
            optical_ns
            + oeo_ns
            + rmsnorm_ns
            + activation_ns
            + attn_ns
            + embed_ns
            + sample_ns
            + feedback_ns
        )
        tps = 1e9 / total_ns

        print(f"\n  {name} ({layers}L, d={d}, {heads}H)")
        print(
            f"    Matmuls: {num_matmuls}, Crystal depth: {crystal_depth_m * 1000:.1f} mm"
        )
        print(
            f"    Optical propagation:  {optical_ns:>8.2f} ns ({optical_ns / total_ns * 100:>5.1f}%)"
        )
        print(
            f"    O-E-O conversions:    {oeo_ns:>8.2f} ns ({oeo_ns / total_ns * 100:>5.1f}%)"
        )
        print(
            f"    RMSNorm:              {rmsnorm_ns:>8.2f} ns ({rmsnorm_ns / total_ns * 100:>5.1f}%)"
        )
        print(
            f"    Activations:          {activation_ns:>8.2f} ns ({activation_ns / total_ns * 100:>5.1f}%)"
        )
        print(
            f"    Attention (elec):     {attn_ns:>8.2f} ns ({attn_ns / total_ns * 100:>5.1f}%)"
        )
        print(
            f"    Sampling:             {sample_ns:>8.2f} ns ({sample_ns / total_ns * 100:>5.1f}%)"
        )
        print(f"    Total:                {total_ns:>8.2f} ns")
        print(f"    Throughput:           {tps:>12,.0f} tokens/sec")


if __name__ == "__main__":
    main()
