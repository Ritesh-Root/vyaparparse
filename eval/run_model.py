"""Run a model over the test set with the frozen prompt, greedy decoding.

Usage: uv run python eval/run_model.py <hf_repo_or_local_path> <run_name> [--limit N]
Writes eval/runs/<run_name>.jsonl, then scores it.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vyapar.spec import SYSTEM_PROMPT, user_message  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("run_name")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--adapter")
    ap.add_argument("--testset", default=str(ROOT / "eval/testset.jsonl"))
    a = ap.parse_args()

    model, tok = load(a.model, adapter_path=a.adapter)
    sampler = make_sampler(temp=0.0)
    rows = [json.loads(l) for l in open(a.testset)][: a.limit]
    out_path = ROOT / "eval/runs" / f"{a.run_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with out_path.open("w") as f:
        for i, r in enumerate(rows):
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(r["text"])}]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            raw = generate(model, tok, prompt=prompt, max_tokens=400, sampler=sampler, verbose=False)
            f.write(json.dumps({**r, "raw": raw}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(rows)}] {time.time() - t0:.0f}s", end="\r", flush=True)
    print(f"\nwrote {out_path} in {time.time() - t0:.0f}s")

    sys.argv = ["score", str(out_path)]
    sys.path.insert(0, str(ROOT / "eval"))
    import score

    score.main()


if __name__ == "__main__":
    main()
