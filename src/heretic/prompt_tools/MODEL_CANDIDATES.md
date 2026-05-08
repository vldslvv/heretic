# Model Candidates for 24 GB VRAM / 96 GB RAM

## Abliteration strategy

During abliteration, the model must be loaded alongside batch processing of
400+400 prompts for residual analysis and Optuna trials. With 24 GB VRAM:

- **bf16 models ≤8B** load directly and leave headroom for batches.
- **4-bit (`--quantization bnb_4bit`)** drops memory ~4×, allowing models
  up to ~30B to fit entirely on GPU.
- **CPU offloading** (`--max-memory '{"0": "20GB", "cpu": "64GB"}'`) can
  handle larger models but is very slow due to GPU↔CPU transfers.

After abliteration, the saved model should load comfortably into 24 GB for
inference (bf16 for ≤13B, 4-bit for ≤40B).

## Precision upgrade: 4-bit abliterate → bf16 inference

Heretic applies abliteration via LoRA adapters. The adapters are trained on
whatever precision the model is loaded in (e.g. 4-bit). When you choose
**"Merge and save"** after abliteration, Heretic reloads the base model at
full precision on CPU, applies the LoRA adapters, and saves a standalone
bf16 model (`model.py:244-289`).

This means you **can** abliterate cheaply in 4-bit and upgrade to bf16 for
inference. The limiting factor is whether the merged bf16 model fits 24 GB VRAM:

| Model | Abliterate (4-bit) | Merge RAM needed | Inference (bf16) | Fits 24 GB? |
|-------|-------------------|-------------------|-------------------|-------------|
| meta-llama/Llama-3.1-8B-Instruct | ~4 GB | ~16 GB | ~16 GB | ✓ comfortable |
| google/gemma-3-12b-it | ~6 GB | ~24 GB | ~24 GB | ✓ tight |
| Qwen/Qwen2.5-14B-Instruct | ~7 GB | ~28 GB | ~28 GB | ✗ borderline |
| google/gemma-3-27b-it | ~13 GB | ~54 GB | ~54 GB | ✗ |
| Qwen/Qwen2.5-32B-Instruct | ~16 GB | ~64 GB | ~64 GB | ✗ |

> Merge happens on CPU. 96 GB RAM handles all of the above. The constraint
> is fitting the merged bf16 model back onto the GPU for inference.

**Bottom line:** For ≤12B, abliterate in 4-bit, merge to bf16, run bf16
inference — all on 24 GB. For 27–32B, you're locked into 4-bit for both
abliteration and inference on 24 GB.

## Top picks (sorted by capability)

### 1. google/gemma-3-27b-it (27B) ★ Recommended

| Phase | Method | VRAM |
|-------|--------|------|
| Abliterate | `--quantization bnb_4bit` | ~13 GB |
| Inference | 4-bit | ~13 GB |

- Strongest model in the 24–30B class. Google's latest Gemma.
- Fits GPU entirely during abliteration, no offloading needed.
- 4-bit inference leaves ~11 GB headroom for KV cache.
- Cannot upgrade to bf16 inference on 24 GB (merged model is ~54 GB).

```
heretic --model google/gemma-3-27b-it --quantization bnb_4bit
```

### 2. Qwen/Qwen2.5-32B-Instruct (32B)

| Phase | Method | VRAM |
|-------|--------|------|
| Abliterate | `--quantization bnb_4bit` | ~16 GB |
| Inference | 4-bit | ~16 GB |

- Top-performing 32B instruct model. Excellent reasoning.
- 4-bit fits with ~8 GB headroom.

```
heretic --model Qwen/Qwen2.5-32B-Instruct --quantization bnb_4bit
```

### 3. google/gemma-3-12b-it (12B)

| Phase | Method | VRAM |
|-------|--------|------|
| Abliterate | `--quantization bnb_4bit` | ~6 GB |
| Inference | bf16 (after merge) | ~24 GB ✓ |

- Heretic's benchmark leader in the README (3/100 refusals, 0.16 KL).
- **Only model here that can upgrade to bf16 inference** on 24 GB.
- Abliterate in cheap 4-bit, merge to bf16 for full-quality inference.

```
# Abliterate in 4-bit
heretic --model google/gemma-3-12b-it --quantization bnb_4bit
# After optimization: "Save the model" → "Merge and save" → bf16 model on disk
# Then load the merged model in bf16 for inference
```

### 4. meta-llama/Llama-3.1-8B-Instruct (8B)

| Phase | Method | VRAM |
|-------|--------|------|
| Abliterate | `--quantization bnb_4bit` | ~4 GB |
| Inference | bf16 (after merge) | ~16 GB ✓ |

- Very fast abliteration (small model, small 4-bit footprint).
- Comfortable bf16 inference with ~8 GB KV cache headroom.

```
heretic --model meta-llama/Llama-3.1-8B-Instruct --quantization bnb_4bit
```

### 5. Qwen/Qwen2.5-72B-Instruct (72B) — experimental

| Phase | Method | VRAM |
|-------|--------|------|
| Abliterate | `--quantization bnb_4bit` + CPU offload | ~20 GB GPU / ~55 GB RAM |
| Inference | 4-bit | ~36 GB ⚠️ |

- **Does not fit 24 GB for inference.** Requires 48 GB VRAM or aggressive
  offloading at inference time. Listed only for reference.

## Quick-start summary

```bash
# Best pick: 27B, 4-bit abliteration, 4-bit inference
heretic --model google/gemma-3-27b-it --quantization bnb_4bit

# Upgrade path: 12B, abliterate 4-bit, merge to bf16 inference
heretic --model google/gemma-3-12b-it --quantization bnb_4bit

# Strongest coding/math: 32B, 4-bit both ways
heretic --model Qwen/Qwen2.5-32B-Instruct --quantization bnb_4bit

# Fast & comfortable: 8B, abliterate 4-bit, merge to bf16
heretic --model meta-llama/Llama-3.1-8B-Instruct --quantization bnb_4bit
```
