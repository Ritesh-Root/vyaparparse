"""Kaggle release kernel: merge VyaparParse LoRA adapters into Qwen3.5 base weights, sanity-check on GPU,
then publish to Kaggle Models (kagglehub, in-notebook auth) and Hugging Face (HF_TOKEN Kaggle secret). Repos start private.
"""

import glob
import json
import os
import shutil
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate", "huggingface_hub", "kagglehub"], check=False)

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: E402

EVAL = glob.glob("/kaggle/input/**/jobs.json", recursive=True)[0].rsplit("/", 1)[0]
ASSETS = glob.glob("/kaggle/input/**/release_assets.json", recursive=True)[0].rsplit("/", 1)[0]
cfg = json.load(open(os.path.join(ASSETS, "release_assets.json")))
HF_USER, KG_USER = cfg["hf_user"], cfg["kaggle_user"]

hf_token = None
try:
    from kaggle_secrets import UserSecretsClient
    hf_token = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN secret: found")
except Exception as e:  # noqa: BLE001
    print("HF_TOKEN secret not available:", str(e)[:200])


@torch.no_grad()
def merge(model, adapter_dir):
    acfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = acfg["lora_alpha"] / acfg["r"]
    lora = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    params = dict(model.named_parameters())
    pairs = {}
    for k, v in lora.items():
        key = k.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight").replace(".lora_B.weight", ".weight")
        pairs.setdefault(key, {})["A" if ".lora_A." in k else "B"] = v
    n = 0
    for key, ab in pairs.items():
        p = next((params[c] for c in [key, key.removeprefix("model."), "model." + key] if c in params), None)
        if p is None:
            continue
        p.data = (p.data.float() + (ab["B"].float() @ ab["A"].float()) * scale).to(p.dtype)
        n += 1
    assert n == len(pairs), f"merged {n}/{len(pairs)}"
    print(f"merged {n} layers, scale {scale}")


def main():
    sys.path.insert(0, EVAL)
    from vyapar.spec import build_prompt
    results = {}
    for size in cfg["sizes"]:
        base = f"Qwen/Qwen3.5-{size}"
        out = f"/tmp/VyaparParse-{size}"
        shutil.rmtree(out, ignore_errors=True)
        tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForImageTextToText.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cpu")
        merge(model, os.path.join(EVAL, f"adapters/v2_{size.lower()}"))
        model.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
        tok.save_pretrained(out)
        for f in ["README.md", "vyaparparse_prompt.py"]:
            shutil.copy(os.path.join(ASSETS, f"model_{size.lower()}", f), out)
        del model
        torch.cuda.empty_cache()

        # sanity check: reload the saved merged model on GPU and run the card's example + one blind test case
        m = AutoModelForImageTextToText.from_pretrained(out, torch_dtype=torch.float16, device_map="auto")
        checks = {}
        for msg in cfg["sanity_messages"]:
            inputs = tok.apply_chat_template([{"role": "user", "content": build_prompt(msg)}], add_generation_prompt=True,
                                             enable_thinking=False, return_dict=True, return_tensors="pt").to(m.device)
            g = m.generate(**inputs, max_new_tokens=300, do_sample=False)
            checks[msg] = tok.decode(g[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            print(size, "|", msg, "->", checks[msg], flush=True)
        del m
        torch.cuda.empty_cache()
        results[size] = {"sanity": checks}

        # publish (private at first)
        if cfg.get("kaggle_upload", True):
          try:
            import kagglehub
            kagglehub.model_upload(f"{KG_USER}/vyaparparse-{size.lower()}/transformers/default", out,
                                   license_name="Apache 2.0", version_notes="VyaparParse v2 (merged LoRA)")
            results[size]["kaggle"] = "ok"
          except Exception as e:  # noqa: BLE001
            results[size]["kaggle"] = f"error: {str(e)[:300]}"
        if not hf_token:
            results[size]["hf"] = "skipped: no HF_TOKEN secret (start this run from the Kaggle website, not the API)"
        if hf_token:
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=hf_token)
                repo = f"{HF_USER}/VyaparParse-{size}"
                api.create_repo(repo, private=True, exist_ok=True)
                api.upload_folder(repo_id=repo, folder_path=out, commit_message="VyaparParse v2 (merged LoRA)")
                results[size]["hf"] = "ok"
            except Exception as e:  # noqa: BLE001
                results[size]["hf"] = f"error: {str(e)[:300]}"
        print(size, {k: v for k, v in results[size].items() if k != "sanity"}, flush=True)
        shutil.rmtree(out, ignore_errors=True)
    os.makedirs("/kaggle/working", exist_ok=True)
    json.dump(results, open("/kaggle/working/release_results.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


main()
