"""Wait for AutoScientist runs, then download + extract their best LoRA adapters (no local inference).

Usage: uv run --env-file .env python train/fetch_adapter.py <run_id>:<name> [<run_id>:<name> ...]
Writes checkpoints/<name>/ and appends run metadata to train/runs.jsonl.
"""

import json
import sys
import tarfile
import time

import zstandard
from adaption import Adaption


def main():
    c = Adaption()
    todo = dict(a.split(":") for a in sys.argv[1:])
    while todo:
        for rid, name in list(todo.items()):
            r = c.autoscientist.get(rid)
            if r.status not in ("succeeded", "failed", "cancelled"):
                continue
            del todo[rid]
            meta = {"name": name, "run_id": rid, "model": r.model, "status": r.status, "iterations": r.iterations_completed,
                    "best_win_rate": r.best_win_rate, "best_hyperparams": r.best_hyperparams.model_dump() if r.best_hyperparams else None,
                    "error": r.error}
            print(json.dumps(meta), flush=True)
            with open("train/runs.jsonl", "a") as f:
                f.write(json.dumps(meta) + "\n")
            if r.status != "succeeded" or not r.download_available:
                continue
            for attempt in range(6):
                try:
                    with c.autoscientist.with_streaming_response.download(rid, timeout=1800) as resp:
                        resp.stream_to_file(f"checkpoints/{name}.tgz")
                    break
                except Exception as ex:  # noqa: BLE001
                    print("download retry", attempt + 1, str(ex)[:120], flush=True)
                    time.sleep(15)
            with open(f"checkpoints/{name}.tgz", "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as z, \
                    tarfile.open(fileobj=z, mode="r|") as t:
                t.extractall(f"checkpoints/{name}", filter="data")
            print("extracted", name, flush=True)
        if todo:
            time.sleep(90)


if __name__ == "__main__":
    main()
