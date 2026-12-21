#!/usr/bin/env bash
# Upload the committed code (git HEAD) to the private Kaggle dataset `<user>/anr-code`.
# Notebooks attach that dataset, so they always run an exact, known commit.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
KAGGLE_USER="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
dataset="${KAGGLE_CODE_DATASET:-anr-code}"
[[ "$dataset" =~ ^[a-z0-9-]+$ ]] || { echo "invalid Kaggle code dataset slug" >&2; exit 1; }
git diff --quiet HEAD -- || { echo "uncommitted changes: commit first" >&2; exit 1; }
sha=$(git rev-parse HEAD)
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
git archive --format=tar.gz -o "$dir/code.tar.gz" HEAD
echo "$sha" > "$dir/COMMIT"
if tar tzf "$dir/code.tar.gz" | grep -iE '(^|/)[^/]*\.env$|token|secret'; then
  echo "refusing: bundle contains a secret-like file" >&2; exit 1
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
# can still refer to the previous version).
for _ in $(seq 1 60); do
  if python3 - "$KAGGLE_USER/$dataset" "$before" <<'PY'
import sys
from datetime import timezone
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
ref, before = sys.argv[1], float(sys.argv[2])
d = next(d for d in api.dataset_list(mine=True, search=ref.split("/")[1]) if d.ref == ref)
updated = d.last_updated if d.last_updated.tzinfo else d.last_updated.replace(tzinfo=timezone.utc)
sys.exit(0 if updated.timestamp() > before else 1)
PY
  then echo "pushed code $sha (dataset updated)"; exit 0; fi
  sleep 10
done
echo "timed out waiting for Kaggle to update $dataset" >&2; exit 1
