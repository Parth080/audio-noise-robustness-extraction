#!/usr/bin/env bash
# Push a Kaggle notebook: kaggle/common.py + kaggle/<name>/<name>.py as one private script.
# Usage: [TIMEOUT=seconds] kaggle/push_kernel.sh <name> [gpu]   e.g. kaggle/push_kernel.sh prep_data
# GPU runs are pinned to the T4 and bounded by TIMEOUT (default 3 h) so a stuck run cannot burn quota.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
name="$1"; gpu="${2:-}"
KAGGLE_USER="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
dataset="${KAGGLE_CODE_DATASET:-anr-code}"
[[ "$dataset" =~ ^[a-z0-9-]+$ ]] || { echo "invalid Kaggle code dataset slug" >&2; exit 1; }
slug="anr-${name//_/-}"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
# The notebook refuses to run unless the attached code bundle is exactly this commit.
{ echo "EXPECTED_COMMIT = \"$(git rev-parse HEAD)\""; cat kaggle/common.py "kaggle/$name/$name.py"; } > "$dir/$name.py"
if grep -qE 'hf_[A-Za-z0-9]{20,}|KGAT_' "$dir/$name.py"; then echo "refusing: token-like string in script" >&2; exit 1; fi
cat > "$dir/kernel-metadata.json" <<META
{
  "id": "$KAGGLE_USER/$slug",
  "title": "$slug",
  "code_file": "$name.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": $([ "$gpu" = "gpu" ] && echo true || echo false),
  "enable_internet": true,
  "dataset_sources": ["$KAGGLE_USER/hf-token", "$KAGGLE_USER/$dataset"],
  "competition_sources": [],
  "kernel_sources": []
}
META
args=(-p "$dir")
if [ "$gpu" = "gpu" ]; then args+=(--accelerator NvidiaTeslaT4 --timeout "${TIMEOUT:-10800}"); fi
kaggle kernels push "${args[@]}"
