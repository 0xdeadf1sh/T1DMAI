#!/usr/bin/env bash
# Export a checkpoint to ExecuTorch XNNPACK and adb push it into polyphemus-android's models dir.
set -euo pipefail

[[ $# -ge 1 && $# -le 2 ]] || { echo "usage: $0 <checkpoint.pt> [model-id]" >&2; exit 2; }

ckpt=$(realpath "$1")
[[ -f $ckpt ]] || { echo "no checkpoint: $1" >&2; exit 1; }
# a push overwrites its id on the phone, so only models/<capacity>/checkpoints/ implies an id
if [[ -n ${2:-} ]]; then
    id=$2
elif [[ $ckpt =~ /models/([^/]+)/checkpoints/[^/]+$ ]]; then
    id=${BASH_REMATCH[1]}
else
    echo "$1 is outside models/<capacity>/checkpoints/; pass a model-id" >&2
    exit 2
fi

root=$(cd "$(dirname "$0")" && pwd)
out=$root/exported/$id
remote=/sdcard/Android/data/com.t1dm.app/files/models

cd "$root"
py=$root/.venv-export/bin/python
[[ -x $py ]] || { echo "no .venv-export: python3.11 -m venv .venv-export && .venv-export/bin/pip install -r requirements-export.txt" >&2; exit 1; }
# config binds the input layout at import, so it must come from the checkpoint before python starts
layout=$("$py" -c 'import sys, torch
print(torch.load(sys.argv[1], map_location="cpu", weights_only=False).get("input_layout", "curves"))' "$ckpt")
POLYPHEMUS_INPUT_LAYOUT=$layout "$py" -m exporters.executorch_xnnpack --checkpoint "$ckpt" --model-id "$id" --out-dir "$out"

[[ $(adb get-state 2>/dev/null) == device ]] || { echo "no device; push skipped, export in $out" >&2; exit 1; }

adb shell mkdir -p "$remote"
# descriptor last: it is what ModelStore discovers
for f in "$id.xnnpack.pte" "$id.head.bin" "$id.xnnpack.descriptor.json"; do
    adb push "$out/$f" "$remote/$f"
    local_size=$(stat -c %s "$out/$f")
    remote_size=$(adb shell stat -c %s "$remote/$f" | tr -d '\r')
    [[ $local_size == "$remote_size" ]] || { echo "$f: $remote_size/$local_size bytes on device" >&2; exit 1; }
done

echo "pushed $id; loads on next app start"
