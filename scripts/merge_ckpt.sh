#!/bin/bash
set -euo pipefail

CKPT=${1:?usage: merge_ckpt.sh <checkpoints/global_step_N>}
BASE=${BASE:?path to the student base model (side files are copied from it)}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TARGET="${CKPT%/}_hf"
export PYTHONPATH="$REPO/verl${PYTHONPATH:+:$PYTHONPATH}"

SHARDS="$CKPT"
[ -d "$CKPT/actor/huggingface" ] && SHARDS="$CKPT/actor"
[ -f "$SHARDS/huggingface/config.json" ] || { echo "no huggingface/config.json under $SHARDS" >&2; exit 1; }

python3 -m verl.model_merger merge --backend fsdp --trust-remote-code --local_dir "$SHARDS" --target_dir "$TARGET"

for f in preprocessor_config.json video_preprocessor_config.json vocab.json merges.txt \
         tokenizer.json tokenizer_config.json chat_template.jinja; do
  [ -f "$TARGET/$f" ] || [ ! -f "$BASE/$f" ] || cp "$BASE/$f" "$TARGET/"
done

python3 - "$TARGET" <<'PY'
import json, os, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file

SRC, DST = "model.language_model.visual.", "model.visual."
target = sys.argv[1]
files = sorted(f for f in os.listdir(target) if f.endswith(".safetensors"))
renamed = 0
for name in files:
    path = os.path.join(target, name)
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        if not any(k.startswith(SRC) for k in keys):
            continue
        tensors = {(DST + k[len(SRC):] if k.startswith(SRC) else k): f.get_tensor(k) for k in keys}
    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata={"format": "pt"})
    shutil.move(tmp, path)
    renamed += sum(k.startswith(SRC) for k in keys)
index = os.path.join(target, "model.safetensors.index.json")
if os.path.exists(index):
    with open(index) as fh:
        idx = json.load(fh)
    idx["weight_map"] = {(DST + k[len(SRC):] if k.startswith(SRC) else k): v for k, v in idx["weight_map"].items()}
    with open(index, "w") as fh:
        json.dump(idx, fh, indent=2)
print(f"renamed {renamed} vision-tower tensors in {target}")
PY
echo "merged: $TARGET"
