#!/usr/bin/env bash
# Upload the committed code (git HEAD) to the private Kaggle dataset `<user>/anr-code`.
# Notebooks attach that dataset, so they always run an exact, known commit.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
KAGGLE_USER="${KAGGLE_USER:-parthabhang}"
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
{"title": "anr-code", "id": "$KAGGLE_USER/anr-code", "licenses": [{"name": "other"}]}
META
if kaggle datasets status "$KAGGLE_USER/anr-code" >/dev/null 2>&1; then
  kaggle datasets version -p "$dir" -m "code $sha" -q
else
  kaggle datasets create -p "$dir" -q   # private by default
fi
echo "pushed code $sha"
