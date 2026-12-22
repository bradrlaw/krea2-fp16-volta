# Technical notes

Background, measurements and rejected alternatives for `patch_ai_toolkit_krea2_fp16.py`.

Test system: Tesla V100-PCIE-32GB (sm_70), Python 3.12, torch 2.6.0+cu124, cuDNN 9.1, accelerate
1.14.0, diffusers 0.39.0.dev0, optimum-quanto 0.2.4, transformers 5.5.3, ai-toolkit `012d09f68`.

## Why bf16 is slow on Volta

- No bf16 tensor cores: a large bf16 GEMM measured ~9 TFLOPS against ~78 TFLOPS in fp16, so a bf16
  Krea 2 job is GEMM-bound (~15–18 s/step at 512/768).
- Attention is slow too. Krea 2 uses grouped-query attention (48 query / 12 KV heads,
  `enable_gqa=True`). PyTorch's SDPA does GQA only on the flash, cuDNN and math kernels, and
  flash/cuDNN need sm_80+. The memory-efficient kernel supports fp16 (not bf16) on sm_70 but not
  `enable_gqa`. So every Krea 2 attention call on a V100 runs on the math kernel.
  - The degenerate attention mask in ostris/ai-toolkit#1120 is not the cause on Volta: dropping it
    saved ~6% of attention time (<1% per step).
- At 1024 px (~4096 image tokens) the math kernel also needs much more memory: stock bf16 ran out of
  memory on a 32 GB card after 7 steps, while the patched fp16 job peaked at ~25.7 GB.

## Why stock fp16 is broken

1. **Residual overflow.** A forward hook traced the NaN steps (6 of 40) to the residual stream of
   the single-stream blocks: a block input reached |x| ≈ 53,696; fp16's max is 65,504.
2. **Gradient underflow.** ai-toolkit trains the LoRA parameters in fp32, but the activation
   gradients that reach them flow back through the fp16 model and mostly underflow, because
   ai-toolkit has no loss scaling (its GradScaler code is commented out in `SDTrainer.py`). A full
   fp16 run with only the overflow and attention fixes had no NaN steps and a normal-looking loss
   curve, but:
   - median LoRA `|B|` was 0.018 at step 500 (bf16: 0.65 at step 750);
   - block 0 absorbed the learning instead and blew up (`mlp.up` `|B·A|` 28 vs 0.8 in bf16);
   - from step 750 its samples were the same noise for every prompt.

## What the patch changes

`extensions_built_in/diffusion_models/krea2/src/mmdit.py`:

1. **fp32 residual stream.** When a `SingleStreamBlock` runs in fp16 (its modulation `vec` is
   fp16), the residual `x` and the gated adds stay in fp32. The pre/post RMSNorm outputs are cast
   back to fp16, so every matmul still runs in fp16. `LastLayer` casts its normed input to the
   modulation dtype, which ends the fp32 stream.
2. **Expanded K/V heads.** In fp16 on CUDA cards below sm_80, `attention()` repeats the K/V heads
   (`repeat_interleave`) and calls SDPA without `enable_gqa`, so it can use the memory-efficient
   kernel.

`extensions_built_in/sd_trainer/SDTrainer.py`:

3. **Dynamic loss scaling** for `train.dtype: fp16` (any model): a
   `torch.amp.GradScaler("cuda", init_scale=2**16, growth_interval=500)` scales the loss for every
   `accelerator.backward`, unscales the fp32 grads before gradient clipping, skips a step whose
   grads overflow (`scaler.step`) and then updates the scale. Scale changes are logged as
   `[krea2-fp16-volta] loss scale ...`. If no LoRA param has a gradient at all (ai-toolkit swaps
   a NaN loss for a graph-less zero), the step is skipped and logged as `[krea2-fp16-volta] no
   gradients this step (nan loss?): optimizer step skipped`. Without this, `GradScaler.step()`
   asserts ("No inf checks were recorded for this optimizer") and the job crashes.

bf16 and fp32 jobs, and fp16 on sm_80+ cards (for 1–2), keep the stock code paths. A unit test
found the patched block and `LastLayer` bit-identical to stock in bf16 (forward and gradient).

## Measurements

### Step time, Krea 2 Turbo + ostris training adapter, 512/768 buckets

Rank 32, lr 1e-4, qfloat8, `low_vram`, adamw8bit, gradient checkpointing, batch 1.

| Variant | train_loop avg | NaN steps |
|---|---|---|
| bf16 (stock) | 14.8 s | 0 / 20 |
| fp16 (stock) | 4.48 s | 6 / 40 |
| fp16 + fp32 residual | 4.95 s | 0 / 30 |
| fp16 + fp32 residual + expanded K/V | **3.9–4.0 s** | 0 / 40 |

Peak VRAM with the full patch: ~24.8 GB.

### LoRA growth (median `|B|` over the 256 LoRA modules; largest `|B·A|` block in brackets)

| Run | Step 250 | Step 500 | Step 750 |
|---|---|---|---|
| bf16 (stock) | — | — | 0.65 (block 9) |
| fp16, fixes 1–2 only | 0.017 (block 0) | 0.018 (block 0, 9.5) | 0.036 (block 0, 28): noise samples |
| fp16, fixes 1–3 | **0.37** (block 21) | | |

Full 3000-step runs, same config (median `|B|` / median `|B·A|` / max `|B·A|`, top block):

| Run | Step 1500 | Step 3000 | Time in training steps |
|---|---|---|---|
| bf16 (stock) | 0.92 / 0.68 / 7.1 (block 11) | 1.37 / 1.14 / 13.1 (block 11) | 15.1 h (mean 18.3 s/step) |
| fp16, fixes 1–3 | 0.96 / 0.70 / 7.1 (block 11) | 1.33 / 1.15 / 13.7 (block 11) | **3 h 16 min** (mean 3.9 s/step) |

The fp16 run had 0 NaN steps. The loss scale grew from 2^16 to 2^20 and settled around 2^18–2^19,
with a few overflow back-offs.

Step times come from each run's per-step timestamps (`loss_log.db`) and exclude sample rounds
(bf16 1.3 h, fp16 0.27 h) and one pause. They are bimodal: bf16 median 12.4 s (p10/p90 12.2/25.3),
fp16 median 2.8 s (p10/p90 2.7/5.3), because 768 px steps cost about twice as much as 512 px
steps. That's why the full-run ratio (4.6×) is larger than the short benchmark's (3.7×).

### Krea 2 Raw at 1024

Single `[1024]` bucket, rank 32, lr 2e-4, EMA 0.99, adamw8bit, gradient checkpointing, qfloat8
transformer and text encoder, `low_vram`, loss masks, batch 1. 30-step benchmark with sampling off:

| Variant | s/step | Notes |
|---|---|---|
| bf16 (stock) | ~24.5 | out of memory after 7 steps (3 retries), job aborted |
| fp16 + patch | **9.0–9.4** | ~25.7 GB peak |

A full 2000-step fp16 run took 5 h 10 min with 0 NaN steps. Note that ai-toolkit's progress bar
shows a smoothed instantaneous rate (e.g. 7.1 s/it); the 25-step averages were 9.0–9.8 s/step.

Krea's technical report says Raw was pretrained at 256, 512 and 1024 px, so 1024 is a natural
training resolution for Raw.

## Alternatives considered

- **Only fix the #1120 attention mask.** <1% per step on a V100: with bf16 + GQA the math kernel is
  used with or without the mask.
- **Clamp with `nan_to_num`**, as ComfyUI does for some models in fp16. Clamping distorts the
  residual stream exactly where it's largest. fp32 residuals are exact and cost ~10% of the fp16
  step.
- **Upgrade torch.** CUDA 13 dropped sm_70, and even the latest SDPA has no GQA on the
  memory-efficient kernel.
- **fp32 attention** (the approach in bloodycrownD/krea2-2080ti-lora). Avoids attention overflow but
  gives up the fp16 tensor-core speed; with the fp32 residual stream, fp16 attention had no NaN
  steps here.
