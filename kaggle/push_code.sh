#!/usr/bin/env bash
# Upload the committed code (git HEAD) to the private Kaggle dataset `<KAGGLE_USER>/anr-code`.
# The dataset holds code.tar.gz (`git archive HEAD`) and a COMMIT file with the sha. Notebooks attach it and
# check COMMIT against the sha baked in by push_kernel.sh, so they always run an exact, known commit.
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: KAGGLE_USER=<user> [KAGGLE_CODE_DATASET=anr-code] kaggle/push_code.sh
  Uploads git HEAD (commit first) and waits until Kaggle serves the new dataset version.
  Needs the kaggle CLI with credentials, and python3 with the kaggle package.
USAGE
  exit 2
}

[[ $# -eq 0 ]] || usage
cd "$(git rev-parse --show-toplevel)"
KAGGLE_USER="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
[[ "$KAGGLE_USER" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid KAGGLE_USER" >&2; exit 1; }
dataset="${KAGGLE_CODE_DATASET:-anr-code}"
[[ "$dataset" =~ ^[a-z0-9-]+$ ]] || { echo "invalid Kaggle code dataset slug" >&2; exit 1; }
git diff --quiet HEAD -- || { echo "uncommitted changes: commit first" >&2; exit 1; }
sha=$(git rev-parse HEAD)
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
git archive --format=tar.gz -o "$dir/code.tar.gz" HEAD
echo "$sha" > "$dir/COMMIT"

# Refuse to publish anything that looks like a credential: secret-like file names in the bundle, or
# token-like strings (Hugging Face hf_..., Kaggle KGAT_...) in the committed files.
if tar tzf "$dir/code.tar.gz" | grep -iE '(^|/)[^/]*\.env$|token|secret'; then
  echo "refusing: bundle contains a secret-like file" >&2; exit 1
fi
if git grep -lE 'hf_[A-Za-z0-9]{30,}|KGAT_[A-Za-z0-9]{16,}' HEAD --; then
  echo "refusing: token-like string in the files listed above" >&2; exit 1
fi
cat > "$dir/dataset-metadata.json" <<META
{"title": "$dataset", "id": "$KAGGLE_USER/$dataset", "licenses": [{"name": "other"}]}
META
before=$(python3 -c "import time; print(time.time())")
if kaggle datasets status "$KAGGLE_USER/$dataset" >/dev/null 2>&1; then
  kaggle datasets version -p "$dir" -m "code $sha" -q
else
  kaggle datasets create -p "$dir" -q   # private by default
fi
# Wait until Kaggle reports the dataset as updated after this upload (a "ready" status alone
# can still refer to the previous version). Polls every 10 s for up to 10 minutes.
for _ in $(seq 1 60); do
  if python3 - "$KAGGLE_USER/$dataset" "$before" <<'PY'
import sys
from datetime import timezone

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
ref, before = sys.argv[1], float(sys.argv[2])
d = next((d for d in api.dataset_list(mine=True, search=ref.split("/")[1]) if d.ref == ref), None)
if d is None:  # not listed yet
    sys.exit(1)
updated = d.last_updated if d.last_updated.tzinfo else d.last_updated.replace(tzinfo=timezone.utc)
sys.exit(0 if updated.timestamp() > before else 1)
PY
  then echo "pushed code $sha (dataset updated)"; exit 0; fi
  sleep 10
done
echo "timed out waiting for Kaggle to update $dataset" >&2; exit 1
