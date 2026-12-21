#!/usr/bin/env python3
"""Print how much a LoRA has grown, to check that an fp16 run is actually learning.

"No NaN steps" is not proof that fp16 training works: without loss scaling the run looks
healthy (normal loss curve) while the LoRA barely changes. Compare these numbers against a
bf16 run (or the README table) at the same step.

Usage: lora_stats.py LORA.safetensors [...]
Prints median |B|, median |B·A| and max |B·A| over all LoRA modules, plus the 3 blocks with
the largest |B·A|. Needs torch + safetensors (the ai-toolkit venv has both).
"""
import statistics
import sys

from safetensors.torch import load_file


def block_of(key):
    parts = key.split(".")
    for i, p in enumerate(parts[:-1]):
        if p.endswith("blocks") and parts[i + 1].isdigit():
            return f"{p}.{parts[i + 1]}"
    return parts[1] if len(parts) > 1 else parts[0]


def main(paths):
    for path in paths:
        sd = load_file(path)
        b_norms, ba_norms, per_block = [], [], {}
        for key in sd:
            if "lora_A" not in key and "lora_down" not in key:
                continue
            b_key = key.replace("lora_A", "lora_B").replace("lora_down", "lora_up")
            a, b = sd[key].float(), sd[b_key].float()
            if a.dim() > 2:  # conv LoRA: flatten
                a, b = a.flatten(1), b.flatten(1)
            ba = (b @ a).norm().item()
            b_norms.append(b.norm().item())
            ba_norms.append(ba)
            blk = block_of(key)
            per_block[blk] = max(per_block.get(blk, 0.0), ba)
        if not b_norms:
            print(f"{path}: no LoRA A/B pairs found")
            continue
        top = sorted(per_block.items(), key=lambda kv: -kv[1])[:3]
        print(f"{path}: modules {len(b_norms)}  median|B| {statistics.median(b_norms):.4f}  "
              f"median|B·A| {statistics.median(ba_norms):.4f}  max|B·A| {max(ba_norms):.3f}  "
              f"top {[(k, round(v, 2)) for k, v in top]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: lora_stats.py LORA.safetensors [...]")
    main(sys.argv[1:])
