#!/usr/bin/env bash
# Push a Kaggle notebook as one private script kernel `<KAGGLE_USER>/anr-<name>`, built from
# EXPECTED_COMMIT (git HEAD) + kaggle/common.py + kaggle/<name>/<name>.py.
# The kernel attaches the private datasets <KAGGLE_USER>/hf-token and <KAGGLE_USER>/anr-code
# (upload the code first with kaggle/push_code.sh) and refuses to run on any other commit.
# GPU runs are pinned to the T4 and bounded by TIMEOUT so a stuck run cannot burn quota.
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: KAGGLE_USER=<user> [TIMEOUT=seconds] [ANR_HF_REPO=owner/repo] kaggle/push_kernel.sh <name> [gpu]
  name         notebook folder under kaggle/, e.g. prep_data, train_asr, eval_pipeline
  gpu          run on a T4 GPU (default: CPU)
  TIMEOUT      GPU run time limit in seconds (default 10800 = 3 h)
  ANR_HF_REPO  Hugging Face repo the notebook reads and writes (default: the project repo)
  KAGGLE_CODE_DATASET  code dataset slug (default anr-code)
USAGE
  exit 2
}

[[ $# -ge 1 && $# -le 2 && "$1" != "-h" && "$1" != "--help" ]] || usage
name="$1"
gpu="${2:-}"
[[ -z "$gpu" || "$gpu" == "gpu" ]] || usage
cd "$(git rev-parse --show-toplevel)"
[[ "$name" =~ ^[a-z0-9_]+$ && -f "kaggle/$name/$name.py" ]] || { echo "no notebook kaggle/$name/$name.py" >&2; exit 1; }
KAGGLE_USER="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
[[ "$KAGGLE_USER" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid KAGGLE_USER" >&2; exit 1; }
dataset="${KAGGLE_CODE_DATASET:-anr-code}"
[[ "$dataset" =~ ^[a-z0-9-]+$ ]] || { echo "invalid Kaggle code dataset slug" >&2; exit 1; }
timeout="${TIMEOUT:-10800}"
[[ "$timeout" =~ ^[0-9]+$ ]] || { echo "TIMEOUT must be a whole number of seconds" >&2; exit 1; }
hf_repo="${ANR_HF_REPO:-}"
[[ -z "$hf_repo" || "$hf_repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || { echo "invalid ANR_HF_REPO" >&2; exit 1; }
slug="anr-${name//_/-}"
if [[ "$gpu" == "gpu" ]]; then enable_gpu=true; else enable_gpu=false; fi

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
{
  echo "EXPECTED_COMMIT = \"$(git rev-parse HEAD)\""
  # Kernels do not inherit the local environment, so an HF repo override is baked in (read by common.py).
  if [[ -n "$hf_repo" ]]; then echo "ANR_HF_REPO = \"$hf_repo\""; fi
  cat kaggle/common.py "kaggle/$name/$name.py"
} > "$dir/$name.py"
if grep -qE 'hf_[A-Za-z0-9]{20,}|KGAT_' "$dir/$name.py"; then
  echo "refusing: token-like string in script" >&2; exit 1
fi
cat > "$dir/kernel-metadata.json" <<META
{
  "id": "$KAGGLE_USER/$slug",
  "title": "$slug",
  "code_file": "$name.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": $enable_gpu,
  "enable_internet": true,
  "dataset_sources": ["$KAGGLE_USER/hf-token", "$KAGGLE_USER/$dataset"],
  "competition_sources": [],
  "kernel_sources": []
}
META
args=(-p "$dir")
if [[ "$gpu" == "gpu" ]]; then args+=(--accelerator NvidiaTeslaT4 --timeout "$timeout"); fi
kaggle kernels push "${args[@]}"
