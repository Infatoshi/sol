"""
Train or evaluate the tiny 64-dim transformer falsification branch.
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F

from tiny_transformer64_branch import (
    TinyBranchConfig,
    TinyBranchTransformer,
    checkpoint_payload,
    evaluate_next_token_loss,
    get_batch,
    greedy_generate,
    load_checkpoint,
    load_encoded_data,
    split_train_val,
)


def auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = args.device if args.device != "auto" else auto_device()
    config = TinyBranchConfig(
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=64,
        max_seq_len=args.seq_len,
    )
    model = TinyBranchTransformer(config).to(device)
    data = load_encoded_data()
    train_data, val_data = split_train_val(data)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    best_val = float("inf")
    start = time.time()
    os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)

    print(
        f"Training tiny branch on {device} | params={model.count_params():,} | seq={args.seq_len}"
    )
    for step in range(args.steps):
        model.train()
        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.log_every == 0:
            elapsed = time.time() - start
            tok_s = (
                (step + 1) * args.batch_size * args.seq_len / elapsed
                if elapsed > 0
                else 0.0
            )
            print(
                f"step {step:>5d} | train loss {loss.item():.4f} | {tok_s:,.0f} tok/s"
            )

        if step % args.eval_every == 0 and step > 0:
            val_loss = evaluate_next_token_loss(
                model,
                val_data,
                args.seq_len,
                args.batch_size,
                args.eval_steps,
                device,
            )
            print(f"          val loss {val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    checkpoint_payload(
                        model,
                        extra={
                            "best_val_loss": best_val,
                            "train_steps": step + 1,
                        },
                    ),
                    args.ckpt,
                )
                print("          saved checkpoint")

    if best_val == float("inf"):
        best_val = evaluate_next_token_loss(
            model, val_data, args.seq_len, args.batch_size, args.eval_steps, device
        )
    torch.save(
        checkpoint_payload(
            model,
            extra={
                "best_val_loss": best_val,
                "train_steps": args.steps,
            },
        ),
        args.ckpt,
    )
    print(
        f"Training complete in {time.time() - start:.1f}s | best val loss {best_val:.4f}"
    )
    print("\nSample:")
    print(greedy_generate(model, "ROMEO:\n", max_new_tokens=128, device=device))


def evaluate(args: argparse.Namespace) -> None:
    device = args.device if args.device != "auto" else auto_device()
    model = load_checkpoint(args.ckpt).to(device)
    data = load_encoded_data()
    _, val_data = split_train_val(data)
    val_loss = evaluate_next_token_loss(
        model, val_data, args.seq_len, args.batch_size, args.eval_steps, device
    )
    print(f"Validation loss: {val_loss:.4f}")
    print("\nSample:")
    print(greedy_generate(model, "JULIET:\n", max_new_tokens=128, device=device))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tiny transformer 64 branch")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument(
        "--ckpt", type=str, default="checkpoints/tiny_transformer64_branch.pt"
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.eval_only:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
