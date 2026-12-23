"""Download the project's frozen data files from its Hugging Face repository.

Code lives on GitHub; data, results and models live on Hugging Face. Run this once after
cloning, from the repository root. It fetches into `<dest>/data/`:
  data/manifests/   frozen utterance, noise and SNR-grid manifests (~45 MB together with
  data/slu/         the noise-only ASR transcripts used for the extractor, and
  data/dpo/         the DPO preference pairs)
  data/audio/       with --audio: packed audio shards for every manifest clip (~5 GB)

Access: the repository is access-controlled. You need read access on Hugging Face and a
token, supplied through the HF_TOKEN environment variable or a saved `hf auth login`;
never hard-code it.

Set ANR_HF_REPO to fetch from a different repository (e.g. your own mirror built with
`scripts/download_data.py`, `scripts/build_manifests.py` and `scripts/pack_audio.py`).

Usage:
  export HF_TOKEN=hf_...                    # or: hf auth login
  python scripts/fetch_data.py              # manifests + slu + dpo into ./data
  python scripts/fetch_data.py --audio      # also the packed audio shards
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError

HF_REPO = os.environ.get("ANR_HF_REPO", "Parth0124/audio-noise-robustness-extraction")
GROUPS = ("data/manifests/*", "data/slu/*", "data/dpo/*")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=".", help="directory that will receive data/ (default: repo root)")
    ap.add_argument("--revision", default="main", help="HF repo revision (branch, tag or commit) to pin")
    ap.add_argument("--audio", action="store_true", help="also download data/audio (packed shards, ~5 GB)")
    args = ap.parse_args()

    # Check access first: when the repo cannot be reached, snapshot_download only warns and
    # returns whatever is already in local_dir, which could hide stale or missing data.
    try:
        HfApi().repo_info(HF_REPO, revision=args.revision)
    except (GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError) as e:
        raise SystemExit(
            f"cannot access {HF_REPO}@{args.revision} ({type(e).__name__}). Check that your account has "
            "read access, that HF_TOKEN is set (or `hf auth login` was run), and that ANR_HF_REPO and "
            "--revision, if given, are correct."
        ) from e

    patterns = list(GROUPS) + (["data/audio/**"] if args.audio else [])
    root = Path(
        snapshot_download(HF_REPO, revision=args.revision, allow_patterns=patterns, local_dir=args.dest)
    )
    files = sorted(p for p in (root / "data").rglob("*") if p.is_file() and ".cache" not in p.parts)
    if not any(p.parent.name == "manifests" for p in files):
        raise SystemExit(f"no manifests downloaded from {HF_REPO}@{args.revision}")
    print(f"{len(files)} data files in {root / 'data'} (from {HF_REPO}@{args.revision})")


if __name__ == "__main__":
    main()
