# krea2-fp16-volta

Train **Krea 2** LoRAs with [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) in **fp16** on
GPUs without fast bf16 — tested on the **Tesla V100 32 GB** (Volta, sm_70) — about **2.7–4.6× faster
than bf16**, with LoRAs that learn as well as bf16 ones.

One script patches two files in an ai-toolkit checkout. It's idempotent and changes nothing for bf16
jobs.

## Why

A V100 has no bf16 tensor cores: a large bf16 GEMM runs at ~9 TFLOPS against ~78 TFLOPS in fp16. So
a stock Krea 2 job (`train.dtype: bf16`) is very slow on Volta. Switching to `train.dtype: fp16` is
fast but quietly broken in three ways:

| Problem with stock fp16 | Symptom | Fix in this patch |
|---|---|---|
| The single-stream blocks' residual stream grows to ~54k, near fp16's 65504 max | ~15% of steps `loss is nan` and get skipped | Keep the residual stream (and the gated adds) in **fp32**; every matmul still runs in fp16 |
| Krea 2 uses grouped-query attention (48 Q / 12 KV heads); PyTorch SDPA does `enable_gqa` only on flash/cuDNN kernels (sm_80+) | Attention falls back to the slow math kernel | On pre-sm_80 cards in fp16, **expand the K/V heads** so SDPA uses the memory-efficient kernel (~3× faster attention) |
| ai-toolkit has no loss scaling (its GradScaler code is commented out) | Gradients reaching the LoRA underflow to zero: **no NaN, normal-looking loss, but the LoRA barely learns**, and one block blows up into noise samples | **Dynamic loss scaling** with `torch.amp.GradScaler` for any `train.dtype: fp16` job |

The third one is the trap: an fp16 run with only the first two fixes looks healthy and produces a
useless LoRA. See [How to check that it's learning](#how-to-check-that-its-learning).

## Results

Tesla V100-PCIE-32GB, torch 2.6.0+cu124, ai-toolkit `012d09f68`. Rank-32 LoRA, qfloat8 transformer
and text encoder, `low_vram`, adamw8bit, gradient checkpointing, batch 1.

| Job | bf16 (stock) | fp16 (stock) | fp16 + this patch |
|---|---|---|---|
| Krea 2 Turbo + ostris training adapter, 512/768 buckets (20–40-step benchmark) | 14.8 s/step | 4.48 s/step, 6/40 steps NaN | **3.9–4.0 s/step**, 0 NaN |
| — same, full 3000-step run (mean step / total step time) | 18.3 s/step / 15.1 h | — | **3.9 s/step / 3 h 16 min** (4.6×) |
| Krea 2 Raw, 1024 bucket, EMA, loss masks | ~24.5 s/step, then **out of memory** after 7 steps | — | **9.0–9.4 s/step**, ~25.7 GB peak |
| — same, full 2000-step run | doesn't fit in 32 GB | — | **5 h 10 min**, 0 NaN |

Step times are bimodal with a 512/768 bucket mix (bf16: ~12 s at 512, ~25 s at 768), so short
benchmarks understate the full-run gap. Totals exclude sample generation.

Over full 3000-step runs, the fp16 LoRA grew like the bf16 one, in the same blocks (median `|B|`
1.33 vs 1.37, max `|B·A|` 13.7 vs 13.1, both peaking in block 11). Identity LoRAs trained with the
patch at 1024 on Raw give good likeness with few artifacts. Details and the full tables are in
[docs/technical.md](docs/technical.md).

## Install

```bash
git clone https://github.com/ostris/ai-toolkit
# ... set up ai-toolkit as usual (venv, requirements) ...
git clone https://github.com/bradrlaw/krea2-fp16-volta
python3 krea2-fp16-volta/patch_ai_toolkit_krea2_fp16.py ai-toolkit
```

- `--check` exits 0 if the patch is applied, 1 if not.
- Re-running is safe ("already patched").
- If an ai-toolkit update moves the code the patch anchors on, the script changes nothing and exits 2.
  Re-run it after every `git pull` of ai-toolkit.
- Undo: `git -C ai-toolkit checkout -- extensions_built_in/diffusion_models/krea2/src/mmdit.py extensions_built_in/sd_trainer/SDTrainer.py`
- Updating to a newer version of this patch: run the undo command, then the patch again (an
  already-patched file is left as it is). 2026-12-22: a step whose loss is NaN no longer crashes
  the job; it is skipped.

Requires torch ≥ 2.3 (`torch.amp.GradScaler("cuda")`). Restart the ai-toolkit UI/worker after
patching so jobs load the new code.

## Use

Set **`train.dtype: fp16`** in the job config. In the ai-toolkit UI, do this in the **Advanced**
config editor: the simple form's "Data Type" field is the dtype the LoRA is *saved* in, not the
training dtype. A full example (Raw, 1024, rank 32) is in
[examples/krea2_raw_fp16_1024.yaml](examples/krea2_raw_fp16_1024.yaml).

The log shows loss-scale changes as `[krea2-fp16-volta] loss scale ...`. The scale typically
climbs from 2^16 to 2^18–2^20 and backs off now and then on an overflow; that's normal.

## How to check that it's learning

"No NaN steps" is not proof that fp16 training works. Compare LoRA weight growth per checkpoint with
[tools/lora_stats.py](tools/lora_stats.py):

```bash
python tools/lora_stats.py output/my_lora/my_lora_000000500.safetensors output/my_lora/my_lora.safetensors
```

On the 512/768 job above, median `|B|` was ~0.37 at step 250 with the patch and ~0.65 at step 750
for bf16, but only **0.018 at step 500** with stock fp16 (no loss scaling). If your numbers stay near
zero, loss scaling isn't active: check that the patch is applied and `train.dtype` is `fp16`.

## Scope and caveats

- Tested on V100 (sm_70) with torch 2.6.0+cu124, ai-toolkit `012d09f68`; the patch also applies
  cleanly to ai-toolkit `8aec173` (2026-12-20). Turing (sm_75, e.g. RTX 2080 Ti, T4) should benefit
  the same way but is untested.
- On sm_80+ cards (Ampere and newer) just use bf16. The mmdit changes only activate in fp16, and the
  K/V expansion only below sm_80. In bf16 the patched code paths are bit-identical to stock.
- The loss scaling applies to **any** fp16 job in ai-toolkit, not just Krea 2.
- The fp32 residual stream costs a little VRAM (checkpointed block inputs are fp32) and ~10% of the
  fp16 step time; it's exact, unlike clamping with `nan_to_num`.

## Reporting results

So far these numbers come from one machine. Reports from other cards, especially Turing (RTX 20xx,
T4, Quadro RTX) and other V100 setups, are very welcome, whether the patch helped or not. Please
[open a "Results report" issue](https://github.com/bradrlaw/krea2-fp16-volta/issues/new?template=results.yml) with:

- **Hardware and software:** GPU model and VRAM, driver, torch + CUDA version, ai-toolkit commit
  (`git -C ai-toolkit rev-parse --short HEAD`), and this repo's commit.
- **Job settings:** base model (Raw or Turbo + adapter), resolution buckets, rank, batch size,
  quantization, optimizer, `low_vram` / gradient checkpointing. Attaching the job config is easiest
  (remove dataset paths and trigger words you'd rather not share).
- **Speed:** real step times for fp16 + patch, and if you can, the same job in bf16 and/or stock
  fp16. Use [tools/step_times.py](tools/step_times.py) on the run's output folder rather than tqdm's
  `s/it`, which is a smoothed rate:

  ```bash
  python tools/step_times.py ai-toolkit/output/my_lora
  ```

  Short runs (50–100 steps) are fine on a single bucket size. With mixed buckets, step times
  depend on which sizes came up, so compare full runs (or at least the same steps of both).
- **Learning:** [tools/lora_stats.py](tools/lora_stats.py) output for a mid-run checkpoint and the
  final one (and the bf16 run's, if you have it).
- **Problems:** NaN/inf steps, out-of-memory errors, how often the log shows the loss scale backing
  off, and whether `--check` reports the patch as applied.
- **Quality (optional):** whether samples look like a bf16 run's. Describe them; only attach images
  you're happy to make public.

## Credits

- [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) (MIT), which this patches.
- [bloodycrownD/krea2-2080ti-lora](https://github.com/bloodycrownD/krea2-2080ti-lora) independently
  found the same gradient underflow and residual overflow in its own Krea 2 training harness for the
  RTX 2080 Ti (it runs attention in fp32 instead). This repo is a drop-in ai-toolkit patch and adds
  the memory-efficient-attention fix and 1024 px training.

## License

MIT — see [LICENSE](LICENSE).
