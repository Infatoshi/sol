"""
Summarize the 64x64 substrate branch into a single go/no-go report.
"""

from __future__ import annotations

import argparse
import json
import os


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def verdict(layer_summary: dict, block_summary: dict) -> str:
    layer_cos = layer_summary["heldout_layer_metrics"]["mean_cosine"]
    layer_p05 = layer_summary["heldout_layer_metrics"]["p05_cosine"]
    layer_loss_delta = layer_summary["model_replacement_metrics"]["loss_delta"]
    block_cos = block_summary["block_metrics"]["mean_cosine"]
    block_p05 = block_summary["block_metrics"]["p05_cosine"]
    block_loss_delta = block_summary["model_replacement_metrics"]["loss_delta"]

    if layer_cos < 0.999 or layer_p05 < 0.995 or layer_loss_delta > 0.01:
        return "NO-GO: single-layer gate failed"
    if block_cos < 0.995 or block_p05 < 0.99 or block_loss_delta > 0.05:
        return "NO-GO: two-layer composition failed"
    return "GO: substrate branch survives 64x64 gates"


def main() -> None:
    parser = argparse.ArgumentParser(description="Report branch64 go/no-go")
    parser.add_argument(
        "--layer-summary",
        type=str,
        default="artifacts/branch64/layer_fit/layer_summary.json",
    )
    parser.add_argument(
        "--block-summary",
        type=str,
        default="artifacts/branch64/block_eval/block_summary.json",
    )
    parser.add_argument(
        "--out", type=str, default="artifacts/branch64/branch_report.json"
    )
    args = parser.parse_args()

    layer_summary = load_json(args.layer_summary)
    block_summary = load_json(args.block_summary)
    report = {
        "layer_summary": layer_summary,
        "block_summary": block_summary,
        "verdict": verdict(layer_summary, block_summary),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
