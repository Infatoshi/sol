#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"

if [[ -z "${MODE}" ]]; then
  echo "Usage: ./run_hf64_gate.sh extract|fit100|fit500"
  exit 1
fi

case "${MODE}" in
  extract)
    uv run python "extract_hf_layer64_dataset.py" \
      --model-id "calum/tinystories-gpt2-3M" \
      --layer "transformer.h.0.attn.c_proj" \
      --text-path "data/tinyshakespeare.txt" \
      --seq-len 128 \
      --max-samples 20000 \
      --device cpu \
      --out-dir "artifacts/hf64"
    ;;

  fit100)
    uv run python "fit_real_layer64.py" \
      --dataset "artifacts/hf64/hf_layer64_dataset.npz" \
      --hf-model-id "calum/tinystories-gpt2-3M" \
      --layer-name "transformer.h.0.attn.c_proj" \
      --steps 100 \
      --batch-size 64 \
      --log-every 5 \
      --snapshot-every 10 \
      --delta-n-max 1e-3 \
      --eval-seq-len 128 \
      --out-dir "artifacts/hf64_100step/layer_fit" \
      --device cuda
    ;;

  fit500)
    uv run python "fit_real_layer64.py" \
      --dataset "artifacts/hf64/hf_layer64_dataset.npz" \
      --hf-model-id "calum/tinystories-gpt2-3M" \
      --layer-name "transformer.h.0.attn.c_proj" \
      --steps 500 \
      --batch-size 64 \
      --log-every 10 \
      --snapshot-every 25 \
      --delta-n-max 1e-3 \
      --eval-seq-len 128 \
      --out-dir "artifacts/hf64_500step/layer_fit" \
      --device cuda
    ;;

  *)
    echo "Unknown mode: ${MODE}"
    echo "Usage: ./run_hf64_gate.sh extract|fit100|fit500"
    exit 1
    ;;
esac
