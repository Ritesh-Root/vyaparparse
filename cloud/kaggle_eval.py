"""Kaggle GPU evaluation kernel for VyaparParse.

Reads jobs from the attached dataset's jobs.json:
  [{"name": "v1_2b", "base": "Qwen/Qwen3.5-2B", "adapter": "adapters/v1_2b" | null}, ...]
Runs every job on every test set with greedy decoding and the frozen prompt, scores with eval/score.py,
and writes outputs + scores to /kaggle/working/runs/.
"""

import glob
import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate", "jsonschema"], check=False)

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

DATA = glob.glob("/kaggle/input/**/jobs.json", recursive=True)[0].rsplit("/", 1)[0]
sys.path.insert(0, DATA)
sys.path.insert(0, os.path.join(DATA, "eval"))
from vyapar.spec import build_prompt  # noqa: E402
import score  # noqa: E402

OUT = "/kaggle/working/runs"
os.makedirs(OUT, exist_ok=True)
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
print("GPUs:", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])


def load_model(base):
    import transformers
    for cls in ["AutoModelForImageTextToText", "AutoModelForCausalLM"]:
        try:
            m = getattr(transformers, cls).from_pretrained(base, torch_dtype=DTYPE, device_map="auto")
            print("loaded", base, "as", type(m).__name__)
            return m
        except Exception as e:  # noqa: BLE001
            print(cls, "failed:", str(e)[:200])
    raise RuntimeError("could not load " + base)


@torch.no_grad()
def merge_adapter(model, adapter_dir):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    params = dict(model.named_parameters())
    pairs = {}
    for k, v in lora.items():
        key = k.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight").replace(".lora_B.weight", ".weight")
        pairs.setdefault(key, {})["A" if ".lora_A." in k else "B"] = v
    merged = 0
    for key, ab in pairs.items():
        cands = [key, key.removeprefix("model."), "model." + key, key.replace("model.language_model.", "model.")]
        p = next((params[c] for c in cands if c in params), None)
        if p is None:
            continue
        delta = (ab["B"].float().to(p.device) @ ab["A"].float().to(p.device)) * scale
        p.data = (p.data.float() + delta).to(p.dtype)
        merged += 1
    print(f"merged {merged}/{len(pairs)} adapter layers (scale {scale})")
    assert merged == len(pairs), "adapter layers did not all match"


@torch.no_grad()
def run(model, tok, rows, bs=16):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        prompts = [tok.apply_chat_template([{"role": "user", "content": build_prompt(r["text"])}], add_generation_prompt=True,
                                           tokenize=False, enable_thinking=False) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, g in zip(batch, gen):
            outs.append({**r, "raw": tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)})
    return outs


def run_job(job):
    testsets = {"t1": os.path.join(DATA, "eval/testset.jsonl"), "t2": os.path.join(DATA, "eval/testset_v2.jsonl")}
    if os.path.exists(os.path.join(DATA, "eval/testset_silver.jsonl")):
        testsets["t3"] = os.path.join(DATA, "eval/testset_silver.jsonl")  # multilingual silver (machine-translated, verified)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(job["base"])
    model = load_model(job["base"])
    if job.get("adapter"):
        merge_adapter(model, os.path.join(DATA, job["adapter"]))
    model.eval()
    for ts, path in testsets.items():
        if ts not in job.get("sets", ["t1", "t2", "t3"]):
            continue
        rows = [json.loads(l) for l in open(path)]
        outs = run(model, tok, rows, bs=job.get("bs", 8))
        fp = os.path.join(OUT, f"{job['name']}_{ts}.jsonl")
        with open(fp, "w") as f:
            for o in outs:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        overall, per_bucket, _ = score.report(fp)
        json.dump({"overall": overall, "per_bucket": per_bucket}, open(fp.replace(".jsonl", ".score.json"), "w"), indent=2)
        print(job["name"], ts, {k: overall[k] for k in ["exact_match", "item_f1", "null_accuracy", "schema_valid"]}, f"{time.time() - t0:.0f}s", flush=True)


def main():
    jobs = json.load(open(os.path.join(DATA, "jobs.json")))
    if len(sys.argv) > 1:  # worker: one job per process, so GPU memory is fully released between jobs
        run_job(jobs[int(sys.argv[1])])
        return
    me = globals().get("__file__") or sys.argv[0]
    for i, job in enumerate(jobs):
        if me and me.endswith(".py") and os.path.exists(me):
            rc = subprocess.run([sys.executable, os.path.abspath(me), str(i)]).returncode
            print(f"job {job['name']} exit {rc}", flush=True)
        else:  # shortcut: in-process fallback if Kaggle runs this without a file path; may OOM after a 4B merge
            run_job(job)
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    summary = {}
    for fp in sorted(glob.glob(os.path.join(OUT, "*.score.json"))):
        o = json.load(open(fp))["overall"]
        summary[os.path.basename(fp).removesuffix(".score.json")] = {k: o[k] for k in ["exact_match", "item_f1", "null_accuracy", "schema_valid"]}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


main()
