"""
Train a small transformer on TinyShakespeare, then compare
PyTorch baseline vs photonic crystal simulation.

~10M params, byte-level tokenization (vocab=256), trains in minutes on GPU.

Usage:
  python train.py                    # train + compare
  python train.py --device cuda      # force CUDA (Theodolos)
  python train.py --device mps       # force Apple Metal
  python train.py --eval_only --ckpt checkpoint.pt  # skip training
"""

import torch
import torch.nn.functional as F
import os
import time
import urllib.request
import argparse

from model import Transformer, TransformerConfig
from crystal_sim import CrystalConfig, build_pipeline, TimingReport


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = "data/tinyshakespeare.txt"


def download_data():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print("Downloading TinyShakespeare...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    with open(DATA_PATH, "r") as f:
        text = f.read()
    print(f"Dataset: {len(text):,} characters")
    return text


def encode(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def decode(tokens: list[int]) -> str:
    return bytes(tokens).decode("utf-8", errors="replace")


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: str):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y


def train(model, data, config, device, args):
    model.train()
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    train_split = int(len(data) * 0.9)
    train_data = data[:train_split]
    val_data = data[train_split:]

    best_val_loss = float("inf")
    start = time.time()

    for step in range(args.steps):
        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.log_every == 0:
            elapsed = time.time() - start
            tps = (
                (step + 1) * args.batch_size * args.seq_len / elapsed
                if elapsed > 0
                else 0
            )
            print(f"step {step:>5d} | loss {loss.item():.4f} | {tps:,.0f} tok/s")

        if step % args.eval_every == 0 and step > 0:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(20):
                    xv, yv = get_batch(val_data, args.batch_size, args.seq_len, device)
                    logits = model(xv)
                    vl = F.cross_entropy(logits.view(-1, logits.size(-1)), yv.view(-1))
                    val_losses.append(vl.item())
            avg_val = sum(val_losses) / len(val_losses)
            print(f"         val loss {avg_val:.4f}")
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                torch.save(model.state_dict(), args.ckpt)
                print("         saved checkpoint (best val)")
            model.train()

    torch.save(model.state_dict(), args.ckpt)
    elapsed = time.time() - start
    print(f"\nTraining complete: {elapsed:.1f}s, best val loss: {best_val_loss:.4f}")
    return model


def compare_crystal(model, device, args):
    """Run trained model through crystal sim and compare."""
    model.eval()
    model.to("cpu")

    print("\n" + "=" * 70)
    print("  CRYSTAL vs PYTORCH COMPARISON (trained weights)")
    print("=" * 70)

    configs = [
        ("10-bit, 1e5 photons", CrystalConfig(fab_bits=10, photon_budget=1e5)),
        ("8-bit, 1e5 photons", CrystalConfig(fab_bits=8, photon_budget=1e5)),
        ("8-bit, 1e4 photons", CrystalConfig(fab_bits=8, photon_budget=1e4)),
        ("6-bit, 1e5 photons", CrystalConfig(fab_bits=6, photon_budget=1e5)),
        ("6-bit, 1e4 photons", CrystalConfig(fab_bits=6, photon_budget=1e4)),
        ("4-bit, 1e5 photons", CrystalConfig(fab_bits=4, photon_budget=1e5)),
    ]

    prompt_text = "ROMEO:\nO, she doth teach"
    prompt_tokens = encode(prompt_text)
    prompt = prompt_tokens.unsqueeze(0)

    print(f"\nPrompt: {repr(prompt_text)}")
    print(f"Prompt tokens: {prompt.shape[1]}")

    with torch.no_grad():
        ref_out = model.generate(prompt.clone(), max_new=100, temperature=0.8)
    ref_text = decode(ref_out[0].tolist())
    print("\n--- PyTorch reference ---")
    print(ref_text)

    ref_logits = model(prompt)[:, -1, :]
    ref_probs = F.softmax(ref_logits, dim=-1)
    ref_entropy = -(ref_probs * torch.log(ref_probs + 1e-10)).sum().item()
    print(f"\nRef entropy at last position: {ref_entropy:.3f}")

    print(
        f"\n{'Config':<25s} | {'KL Div':>10s} | {'Cos Sim':>8s} | {'Top-1':>5s} | {'Top-5':>5s} | Generated text"
    )
    print("-" * 120)

    for name, cconfig in configs:
        pipeline = build_pipeline(model, cconfig)

        with torch.no_grad():
            timing = TimingReport()
            cry_logits, timing = pipeline.forward_one_token(
                prompt, pos=prompt.shape[1] - 1, timing=timing
            )

        cry_last = cry_logits[:, -1, :] if cry_logits.dim() == 3 else cry_logits

        p = F.softmax(ref_logits, dim=-1)
        log_p = F.log_softmax(ref_logits, dim=-1)
        log_q = F.log_softmax(cry_last, dim=-1)
        kl = (p * (log_p - log_q)).sum(dim=-1).mean().item()

        cos = F.cosine_similarity(
            ref_logits.flatten().unsqueeze(0), cry_last.flatten().unsqueeze(0)
        ).item()

        ref_top1 = ref_probs.argmax().item()
        cry_top1 = F.softmax(cry_last, dim=-1).argmax().item()
        top1_match = "Y" if ref_top1 == cry_top1 else "N"

        ref_top5 = set(torch.topk(ref_probs, 5).indices[0].tolist())
        cry_top5 = set(torch.topk(F.softmax(cry_last, dim=-1), 5).indices[0].tolist())
        top5_overlap = len(ref_top5 & cry_top5)

        with torch.no_grad():
            cry_tokens, timings = pipeline.generate(
                prompt.clone(), max_new=100, temperature=0.8
            )
        cry_text = decode(cry_tokens[0, prompt.shape[1] :].tolist())
        cry_preview = cry_text[:40].replace("\n", "\\n")

        print(
            f"{name:<25s} | {kl:>10.6f} | {cos:>8.5f} | {top1_match:>5s} | {top5_overlap:>5d}/5 | {cry_preview}"
        )

    print()

    best_config = configs[0][1]
    pipeline = build_pipeline(model, best_config)
    with torch.no_grad():
        cry_tokens, timings = pipeline.generate(
            prompt.clone(), max_new=200, temperature=0.8
        )
    cry_text = decode(cry_tokens[0].tolist())
    avg_ns = sum(t.total_ns for t in timings) / len(timings)

    print("--- Crystal output (10-bit, 1e5 photons, 200 tokens) ---")
    print(cry_text)
    print(f"\nAvg latency: {avg_ns:.1f} ns/token = {1e9 / avg_ns:,.0f} tokens/sec")

    last = timings[-1]
    total = last.total_ns
    print("\nLatency breakdown (last token):")
    print(
        f"  Optical matmuls:     {last.optical_matmul_ns:>8.2f} ns ({last.optical_matmul_ns / total * 100:>5.1f}%)"
    )
    print(
        f"  O-E-O conversions:   {last.oeo_conversion_ns:>8.2f} ns ({last.oeo_conversion_ns / total * 100:>5.1f}%)"
    )
    print(
        f"  RMSNorm:             {last.rmsnorm_ns:>8.2f} ns ({last.rmsnorm_ns / total * 100:>5.1f}%)"
    )
    print(
        f"  Activations:         {last.activation_ns:>8.2f} ns ({last.activation_ns / total * 100:>5.1f}%)"
    )
    print(
        f"  Attention (elec):    {last.attention_electronic_ns:>8.2f} ns ({last.attention_electronic_ns / total * 100:>5.1f}%)"
    )
    print(
        f"  Sampling:            {last.sampling_ns:>8.2f} ns ({last.sampling_ns / total * 100:>5.1f}%)"
    )
    print(
        f"  Feedback:            {last.feedback_routing_ns:>8.2f} ns ({last.feedback_routing_ns / total * 100:>5.1f}%)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--d_model", type=int, default=320)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--d_ff", type=int, default=1280)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--ckpt", type=str, default="checkpoint.pt")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--linear_attention", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    print(f"Device: {device}")

    mconfig = TransformerConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        vocab_size=256,
        max_seq_len=args.seq_len,
        use_linear_attention=args.linear_attention,
    )
    model = Transformer(mconfig)
    param_count = model.count_params()
    print(
        f"Model: {mconfig.num_layers}L, d={mconfig.d_model}, {mconfig.num_heads}H, d_ff={mconfig.d_ff}"
    )
    print(f"Parameters: {param_count:,} ({param_count / 1e6:.1f}M)")
    print(
        f"Attention: {'Flash Linear (ELU)' if mconfig.use_linear_attention else 'Standard Softmax'}"
    )

    text = download_data()
    data = encode(text)

    if args.eval_only:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.ckpt}")
    else:
        model = train(model, data, mconfig, device, args)
        model.load_state_dict(
            torch.load(args.ckpt, map_location="cpu", weights_only=True)
        )

    compare_crystal(model, device, args)


if __name__ == "__main__":
    main()
