#!/usr/bin/env bash
# Fallback publisher: download the merged models from Kaggle Models and push them to Hugging Face (private).
# Network transfer only, no local compute. Deletes each local copy after a verified upload.
set -euo pipefail
cd "$(dirname "$0")/.."
for SIZE in ${SIZES:-2B 4B}; do
  s=$(echo $SIZE | tr A-Z a-z)
  D=build/hf_release/VyaparParse-$SIZE
  if [ ! -f "$D/model.safetensors.index.json" ]; then
    mkdir -p "$D"   # keep any .kaggle-partial so the download resumes
    echo "== $SIZE: downloading from Kaggle Models (resumable)"
    for attempt in 1 2 3 4 5 6 7 8; do
      if uv run --env-file .env kaggle models instances versions download "ritesh2006/vyaparparse-$s/transformers/default/1" -p "$D" --untar -q; then break; fi
      echo "   download interrupted (attempt $attempt), resuming in 30s"; sleep 30
    done
    find "$D" -name '*.tar.gz' -exec tar xzf {} -C "$D" \; -delete 2>/dev/null || true
  else
    echo "== $SIZE: reusing downloaded files"
  fi
  cp "release/model_$s/README.md" "release/model_$s/vyaparparse_prompt.py" "$D/"
  ls -la "$D"
  echo "== $SIZE: uploading to Hugging Face"
  uv run --env-file .env python - "$SIZE" "$D" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import HfApi
size, d = sys.argv[1], sys.argv[2]
api = HfApi(); repo = f"Ritesist/VyaparParse-{size}"
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(repo_id=repo, repo_type="model", folder_path=d, ignore_patterns=[".cache/**"], commit_message="VyaparParse v2 (merged LoRA)")
local = {p.name: p.stat().st_size for p in Path(d).iterdir() if p.is_file()}
info = api.model_info(repo, files_metadata=True)
remote = {s.rfilename: s.size for s in info.siblings}
missing = [f for f, sz in local.items() if remote.get(f) != sz]
print(repo, "files:", len(remote), "missing/mismatched:", missing)
assert not missing
EOF
  rm -rf "$D"
  echo "== $SIZE: done"
done
