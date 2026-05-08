# Iterative Abliteration in Heretic

## Question

Does iteratively abliterating a model (run once with broad prompts, save, then run again with more specific prompts to target residual refusals) make sense? Does Heretic support or recommend this?

## Short Answer

**Conceptually yes, but Heretic does not support or recommend it.** The tool is architected as a one-shot optimizer.

## Why multiple passes aren't recommended

### 1. KL divergence measured against wrong baseline

`evaluator.py:32` computes `base_logprobs` on whatever model was loaded at startup. On pass two, "base" is the already-abliterated model, so the KL penalty can't prevent drift from the *original* model. Each pass silently drifts further.

### 2. Direction signal decay

The refusal direction is `normalize(bad_means - good_means)` of first-token residuals (`main.py:455`). An already-suppressed model produces much smaller contrast between good and bad prompts, so the computed direction is noisier and less reliable.

### 3. Disconnected optimization

Optuna starts fresh each run with 60 random exploration trials (`config.py:302-310`). There is no warm-start mechanism to leverage prior optimization results.

### 4. No reference to the original model

The tool has no memory of the unmodified model after a run completes. It cannot evaluate or bound how far you've drifted from the starting point.

### 5. Not a LoRA stacking / precision issue

When you save a merged model (`model.py:789`), LoRA is baked into base weights and the adapter is destroyed — the output is a plain `PreTrainedModel`. Reloading it (`model.py:110`) gives a clean base, then `_apply_lora()` wraps it with **fresh, zero-initialized** adapters. So there is no LoRA-on-LoRA stacking or accumulated precision loss.

## The intended alternative

Instead of multiple passes, configure comprehensive good/bad prompt datasets in a single run. The `config.noslop.toml` example demonstrates custom dataset configuration for a different use case (writing style ablation).

## How to customize prompts

Prompt datasets are loaded from Hugging Face at runtime — not stored locally. Defaults:

| Role | Dataset | Split |
|------|---------|-------|
| `good_prompts` | `mlabonne/harmless_alpaca` | `train[:400]` |
| `bad_prompts` | `mlabonne/harmful_behaviors` | `train[:400]` |
| `good_evaluation_prompts` | `mlabonne/harmless_alpaca` | `test[:100]` |
| `bad_evaluation_prompts` | `mlabonne/harmful_behaviors` | `test[:100]` |

Override them by creating a `config.toml` file. You can point to any Hugging Face dataset or local directory of `.txt` files. Key `DatasetSpecification` fields (`config.py:35-74`):

| Field | Purpose |
|-------|---------|
| `dataset` | HF dataset ID or local path |
| `split` | Slice like `train[:400]` |
| `column` | Which dataset column holds the prompt text |
| `prefix` | Text prepended to every prompt |
| `suffix` | Text appended to every prompt |
| `system_prompt` | Per-dataset system prompt (overrides global) |

## Key file references

| File | Lines | Description |
|------|-------|-------------|
| `src/heretic/main.py` | 414-421 | `evaluate_model` path — evaluate only, exits immediately |
| `src/heretic/main.py` | 455 | Refusal direction: `F.normalize(bad_means - good_means)` |
| `src/heretic/model.py` | 61-166 | Model init, loading, LoRA application |
| `src/heretic/model.py` | 244-289 | `get_merged_model()` — merge LoRA into base weights |
| `src/heretic/model.py` | 291-334 | `reset_model()` — zero LoRA or full reload |
| `src/heretic/model.py` | 413-554 | `abliterate()` — sets lora_A/lora_B per layer/component |
| `src/heretic/evaluator.py` | 12-45 | Base logprobs and refusals computed at startup |
| `src/heretic/config.py` | 35-74 | `DatasetSpecification` class |
| `src/heretic/config.py` | 444-482 | Default prompt dataset specifications |
| `src/heretic/config.py` | 302-310 | `n_trials`, `n_startup_trials`, `seed` |
| `config.noslop.toml` | 137-151 | Example custom prompt configuration |
| `config.default.toml` | 100-159 | Default configuration with comments |
