"""Wait for an Adaption dataset, download it, and audit the completions against the spec.

Usage: uv run --env-file .env python data/fetch_and_audit.py <dataset_id> <name>
Writes data/raw/<name>.jsonl and prints an audit summary.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from adaption import Adaption

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from score import VALIDATOR, parse  # noqa: E402

TEST_TEXTS = {json.loads(l)["text"].lower().strip() for l in open(ROOT / "eval/testset.jsonl")}


def main():
    ds_id, name = sys.argv[1], sys.argv[2]
    c = Adaption()
    st = c.datasets.wait_for_completion(ds_id, timeout=3600)
    print("status:", st.status, "rows:", st.row_count)
    out = ROOT / "data/raw" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    c.datasets.download(ds_id, file_format="jsonl").write_to_file(out)
    rows = [json.loads(l) for l in open(out) if l.strip()]
    print("downloaded", len(rows), "rows ->", out)
    print("columns:", list(rows[0].keys()))

    cols = list(rows[0].keys())
    pcol = next(k for k in ["prompt", "original_prompt", "enhanced_prompt"] + cols if k in cols and "prompt" in k)
    ccol = next(k for k in ["completion", "original_completion", "enhanced_completion"] + cols if k in cols and ("completion" in k or "response" in k))
    print("using", pcol, "->", ccol)
    stats = Counter()
    actions = Counter()
    leaks = 0
    for r in rows:
        strict, obj = parse(str(r.get(ccol, "")))
        stats["strict_json"] += strict is not None
        stats["json"] += obj is not None
        if isinstance(obj, dict) and VALIDATOR.is_valid(obj):
            stats["schema_valid"] += 1
            actions[obj["action"]] += 1
        if str(r.get(pcol, "")).lower().strip() in TEST_TEXTS:
            leaks += 1
    n = len(rows)
    print({k: f"{v}/{n}" for k, v in stats.items()}, "test-set leaks:", leaks)
    print("actions:", dict(actions))
    for r in rows[:4]:
        print("---\nPROMPT:", r.get(pcol))
        print("COMPLETION:", str(r.get(ccol))[:400])


if __name__ == "__main__":
    main()
