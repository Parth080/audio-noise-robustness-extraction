#!/usr/bin/env bash
# Push a Kaggle notebook: kaggle/common.py + kaggle/<name>/<name>.py as one private script.
# Usage: kaggle/push_kernel.sh <name> [gpu]   e.g. kaggle/push_kernel.sh prep_data
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
name="$1"; gpu="${2:-}"
KAGGLE_USER="${KAGGLE_USER:-parthabhang}"
slug="anr-${name//_/-}"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cat kaggle/common.py "kaggle/$name/$name.py" > "$dir/$name.py"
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
  "dataset_sources": ["$KAGGLE_USER/hf-token", "$KAGGLE_USER/anr-code"],
  "competition_sources": [],
  "kernel_sources": []
}
META
kaggle kernels push -p "$dir"
