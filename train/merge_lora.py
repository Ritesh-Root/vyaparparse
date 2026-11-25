"""Merge an Adaption/PEFT LoRA adapter into the Qwen3.5 base weights -> a standalone HF-format model dir.

Usage: uv run python train/merge_lora.py <adapter_dir> <out_dir> [--base Qwen/Qwen3.5-2B]
W' = W + (alpha / r) * B @ A   for every adapted linear layer.
"""

import argparse
import glob
import json
import shutil
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
    a = ap.parse_args()

    cfg = json.load(open(Path(a.adapter_dir) / "adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = mx.load(str(Path(a.adapter_dir) / "adapter_model.safetensors"))
    pairs = {}
    for k, v in lora.items():
        base_key = k.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight").replace(".lora_B.weight", ".weight")
        pairs.setdefault(base_key, {})["A" if ".lora_A." in k else "B"] = v

    snap = Path(snapshot_download(a.base))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged = 0
    for f in sorted(glob.glob(str(snap / "*.safetensors"))):
        w = mx.load(f)
        for key, ab in pairs.items():
            if key in w:
                W = w[key]
                delta = (ab["B"].astype(mx.float32) @ ab["A"].astype(mx.float32)) * scale
                w[key] = (W.astype(mx.float32) + delta).astype(W.dtype)
                merged += 1
        mx.save_safetensors(str(out / Path(f).name), w, metadata={"format": "pt"})
    for f in snap.iterdir():
        if not f.name.endswith(".safetensors"):
            shutil.copy(f, out / f.name)
    print(f"merged {merged}/{len(pairs)} layers (scale {scale}) -> {out}")
    assert merged == len(pairs), "some adapter layers did not match base weights"


if __name__ == "__main__":
    main()
