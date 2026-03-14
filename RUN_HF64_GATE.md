# HF 64x64 Gate

This is the fastest honest gate for the current substrate branch:

- model: `calum/tinystories-gpt2-3M`
- real learned layer: `transformer.h.0.attn.c_proj`
- shape: `64x64`

The point is to answer one question quickly:

> Does the continuous volumetric-glass branch begin to realize a real learned `64x64` operator, or does it already look like activation-manifold fitting with poor basis/general operator fidelity?

## 1. Extract real activations

Run once on CPU:

```bash
uv run python "extract_hf_layer64_dataset.py" \
  --model-id "calum/tinystories-gpt2-3M" \
  --layer "transformer.h.0.attn.c_proj" \
  --text-path "data/tinyshakespeare.txt" \
  --seq-len 128 \
  --max-samples 20000 \
  --device cpu \
  --out-dir "artifacts/hf64"
```

## 2. First GPU gate: 100 steps

Run this on the `3090` or one H100:

```bash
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
```

Files to inspect after the run:

- `artifacts/hf64_100step/layer_fit/layer_summary.json`
- `artifacts/hf64_100step/layer_fit/positive/fit_summary.json`
- `artifacts/hf64_100step/layer_fit/negative/fit_summary.json`
- `artifacts/hf64_100step/layer_fit/positive/fit_artifact.npz`
- `artifacts/hf64_100step/layer_fit/negative/fit_artifact.npz`
- `artifacts/hf64_100step/layer_fit/positive/snapshots/`
- `artifacts/hf64_100step/layer_fit/negative/snapshots/`

## 3. Stop / continue rule after 100 steps

Continue to `500` only if:

- activation cosine is still rising clearly
- basis cosine is also moving upward
- capture is improving
- no obvious plateau appears in the trajectory

Stop immediately if:

- activation cosine barely moves
- basis cosine stays near zero
- capture stays flat and poor
- the optimizer clearly plateaus early

## 4. Follow-up GPU gate: 500 steps

Only if the 100-step trajectory looks real:

```bash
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
```

## 5. What counts as success

For the single-layer gate, the eventual targets remain:

- mean cosine `>= 0.999`
- 5th percentile cosine `>= 0.995`
- relative RMSE `<= 5%`
- uncaptured power reasonably controlled

The 100-step run is not expected to hit those numbers. It is only a trajectory test.

## 6. What counts as failure

Call the branch effectively dead if the 500-step run still shows:

- activation cosine far below `0.99`
- basis cosine much worse than activation cosine
- poor capture with weak improvement
- held-out layer metrics nowhere near the gate

That is the exact subtle failure mode to watch:

> good fit to the activation manifold, bad fit to the actual operator.
